#!/usr/bin/env python3
"""Spanish podcast (.mp3/.m4a) -> transcript -> movies mentioned -> IMDb/Letterboxd lists.

Pipeline:
  1. Transcribe with faster-whisper (local, language forced to Spanish), tell the voices
     apart with sherpa-onnx (local too) and let the LLM (Claude, Gemini, GPT or DeepSeek) work out each voice's name.
  2. Ask it to extract every film mentioned (Spanish or English titles).
  3. Resolve each one on TMDB (gives the IMDb id) and write:
       movies.md   nicely formatted list with IMDb + Letterboxd links
       movies.csv  Letterboxd import file (letterboxd.com/list/new -> Import)
       movies.json raw data, including titles that could not be matched

Env vars: ANTHROPIC_API_KEY, GEMINI_API_KEY, OPENAI_API_KEY or DEEPSEEK_API_KEY (depending on the model), TMDB_API_KEY (v3 key or v4 read token).
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import http.client
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from difflib import SequenceMatcher
from itertools import groupby
from pathlib import Path



def _load_dotenv() -> None:
    """Load KEY=value lines from a .env file next to this script (real env vars win)."""
    path = Path(__file__).with_name(".env")
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


_load_dotenv()
EXTRACT_MODEL = os.environ.get("EXTRACT_MODEL", "claude-haiku-5-5")
CHUNK_CHARS = 30_000  # the cost estimate in static/index.html assumes this too
# The platforms and models offered in the form, with their prices in USD per million tokens.
PROVIDERS = {p["id"]: p for p in json.loads(Path(__file__).with_name("static").joinpath("llms.json").read_text(encoding="utf-8"))}
LLMS = {m["id"]: m | {"provider": p["id"]} for p in PROVIDERS.values() for m in p["models"]}


def no_progress(message: str, stage: str | None = None, done: float | None = None, **facts) -> None:
    """What the slow steps report to; see job_progress.py for the one behind the page."""


def provider_of(model: str) -> str:
    """Also for models that aren't in the catalogue (EXTRACT_MODEL can be any)."""
    if model in LLMS:
        return LLMS[model]["provider"]
    prefixes = {"gemini": "google", "gpt": "openai", "deepseek": "deepseek"}
    return next((p for prefix, p in prefixes.items() if model.startswith(prefix)), "anthropic")


EXTRACT_PROMPT = """Este es un fragmento de la transcripción automática de un podcast en español.
Extrae TODAS las películas que se mencionan (no series, a menos que se hable de una miniserie
estrenada como película). Los títulos pueden estar en español o en inglés, y la transcripción
puede tener errores fonéticos: corrígelos si estás razonablemente seguro de la película.

Para cada película:
- title_original: título original (normalmente inglés) o null si no lo sabes. Hablan mucho de estrenos que quizá no
  conoces: NUNCA cambies el título que dicen por el de otra película parecida que sí conozcas; ante la duda, null.
- title_mentioned: como se dijo en el podcast, copiado LITERALMENTE de la transcripción aunque tenga errores;
  si no se dice el título, las palabras con que se refieren a ella.
- year: año de estreno, solo si lo dicen o estás seguro; si no, null.
- context: de dos a cuatro frases (<=600 caracteres): de qué venían hablando, a cuento de qué se nombra, qué datos
  dan de ella (director, actores, argumento, año) y quién dice qué («Fio la recomienda porque…; Calo dice que…»).
- quotes: de 1 a 3 pasajes de 10 a 40 palabras. El primero es SIEMPRE donde se dice el título; los demás, donde se
  opina de ella. Cópialos LITERALMENTE de la transcripción, con sus errores y sin las marcas de tiempo [h:mm:ss].
- opinions: una entrada por cada persona que opina de la película; vacía si solo se nombra. No deduzcas
  la opinión de la fama de la película ni de que su argumento sea triste u oscuro.
  - speaker: quién opina, copiado tal cual de la etiqueta de sus líneas, o null si las líneas no tienen etiqueta.
  - sentiment: de -1 (la detesta) a 1 (le encanta); 0 si su opinión es mixta o tibia.
  - says: qué dice, empezando por quién («Fio dice que lloró con el final», <=160 caracteres).

Quién dijo algo importa mucho. Cada línea empieza con la etiqueta de quien habla («Fio: …» o «Voz 2: …»);
atribuye cada cosa a esa etiqueta, nunca a otra persona. Si alguien cuenta lo que opina un tercero, no es
su propia opinión. Si las líneas no tienen etiquetas, no nombres a nadie: escribe «dicen que…».

Si no hay películas, devuelve la lista vacía."""

RELATE_PROMPT = """Abajo tienes la transcripción de un podcast y la lista numerada de las películas que se nombran.
Arma el mapa conceptual que las conecta.

- themes: temas o ideas que comparten dos o más películas de la lista (por ejemplo «duelo y memoria»,
  «robots con conciencia»). Nombre concreto de 1 a 4 palabras, en minúsculas; no uses géneros («drama»)
  ni vaguedades («cine de autor»). «why» explica en una frase (<=160 caracteres) cómo lo trata el grupo.
  Como máximo 8 temas, los más reveladores.
- tags: subgrupos para filtrar la lista según el papel de cada película en ESTE episodio: rankings («top de Fio»),
  «menciones de honor», «no la vieron», «decepciones», «mejor fanservice», «clásicos que recuerdan»… Nombre de 1 a 4
  palabras, en minúsculas salvo los nombres propios. De 3 a 8 tags, con dos o más películas cada uno; una película puede
  tener varios, y casi todas deberían tener alguno. No uses géneros, directores ni los mismos nombres de «themes».
- links: relaciones directas entre dos películas. «kind» es:
  «podcast» si en el podcast las comparan o las conectan explícitamente;
  «influence» si una influyó en la otra, es su remake o le hace homenaje;
  «saga» si son de la misma saga o universo.
  «why» lo explica en una frase (<=160 caracteres).

Si la relación sale del podcast, di en «why» quién la hace, según la etiqueta de su línea («Calo las compara…»).
Incluye solo relaciones de las que estés seguro. No menciones director, guionista o actores en común:
eso ya se calcula aparte. Si no hay relaciones, devuelve listas vacías."""


GROUP_PROMPT = """Abajo tienes una lista numerada de películas nombradas en un podcast, con lo que se dijo de ellas, y el pedido de
quien usa la lista, que quiere ver las películas en grupos. Arma los grupos que pide.

- Haz solo lo que pide. Si pide un grupo (un ranking, un top, «las que no le gustaron a Calo»), devuelve ese; si pide
  separar por un criterio (década, tono, quién la recomienda…), un grupo por cada valor. Una película puede estar en varios.
- name: de 1 a 4 palabras (<=40 caracteres), en minúsculas salvo los nombres propios: «ranking de Fio», «años 80». Si uno de
  los tags que ya existen es ese mismo grupo, usa su nombre tal cual.
- movies: cada película con su número («movie») y su puesto («position»): 1 es el primero, el mejor. Vale el número que
  dicen, aunque cuenten del 10 al 1. Si el grupo no tiene orden o no se sabe el puesto de una película, 0.
- Quien pide puede escribir los nombres a su manera: «Fiorella», «Fiorela» y «Fio» son la misma persona si solo hay una parecida.
- Básate en lo que se dice y en los datos de cada película. No completes un ranking con películas que esa persona no puso
  en él: es mejor que falte una a que sobre.
- note: una o dos frases para quien lo pidió: qué falta o qué no quedó claro. Si está todo, qué criterio usaste.
- Si no se puede hacer o el pedido no es sobre estas películas, devuelve «groups» vacía y explica por qué en «note»."""


NAMES_PROMPT = """Abajo tienes la transcripción de un podcast. Cada línea lleva la etiqueta de la voz que habla
(«Voz 1», «Voz 2»…), separada automáticamente por el sonido. Averigua cómo se llama cada voz.

Lo más fiable es el principio del programa: casi siempre se presentan ahí, cada uno por su cuenta («yo soy X») o
uno presenta a los demás («hoy me acompaña X»). Parte de esa presentación y usa el resto para confirmarla o para
quien se suma después. Los presentados son quienes conducen: las voces que más hablan son las suyas. En los cambios de
voz rápidos, como suelen ser las presentaciones, la etiqueta puede cambiar una o dos palabras tarde o temprano, a mitad
de la frase: fíjate en qué voz dice el nombre y en cuál sigue. La transcripción puede deformar un nombre: si aparece
escrito de varias maneras, usa la más repetida.

Otras pistas: quien dice «soy X» es X; si una voz llama a otra por su nombre («¿y vos, X?», «gracias, X»), X es la
OTRA voz, normalmente la que responde. Una persona nombrada puede no estar presente. Da a cada voz el nombre o
apodo con que la llaman en el programa, o null si no hay pistas claras: es mejor null que un nombre equivocado.
Si dos voces son claramente la misma persona, repite el nombre."""


def _schema(**props) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def _array(items: dict) -> dict:
    return {"type": "array", "items": items}


STR, INT, NUM = {"type": "string"}, {"type": "integer"}, {"type": "number"}


def _nullable(t: dict) -> dict:
    return {"anyOf": [t, {"type": "null"}]}


EXTRACT_SCHEMA = _schema(movies=_array(_schema(
    title_original=_nullable(STR), title_mentioned=STR, year=_nullable(INT), context=STR,
    quotes=_array(STR), opinions=_array(_schema(speaker=_nullable(STR), sentiment=NUM, says=STR)))))
NAMES_SCHEMA = _schema(voices=_array(_schema(voice=INT, name=_nullable(STR))))
# Changes whenever a prompt does, so saved analyses can tell which wording produced them.
LINK_KINDS = ("podcast", "influence", "saga")
RELATE_SCHEMA = _schema(
    themes=_array(_schema(name=STR, movies=_array(INT), why=STR)),
    tags=_array(_schema(name=STR, movies=_array(INT))),
    links=_array(_schema(a=INT, b=INT, kind={"type": "string", "enum": list(LINK_KINDS)}, why=STR)))


GROUP_SCHEMA = _schema(groups=_array(_schema(name=STR, movies=_array(_schema(movie=INT, position=INT)))), note=STR)


# ----------------------------------------------------------------- language models
class ApiError(RuntimeError):
    def __init__(self, provider: str, status: int, message: str):
        super().__init__(message)
        self.provider, self.status = provider, status


BASES = {"google": "https://generativelanguage.googleapis.com/v1beta", "openai": "https://api.openai.com/v1",
         "deepseek": "https://api.deepseek.com"}


PAUSES = (5, 15, 30, 60)  # seconds between tries: services are often overloaded for a minute, and by then the audio took several


def _call(provider: str, path: str, key: str, body: dict | None = None, tries: int = len(PAUSES) + 1) -> dict:
    """One REST call; busy answers (429/5xx) and lost connections are retried. Anthropic goes through its own SDK."""
    auth = {"x-goog-api-key": key} if provider == "google" else {"Authorization": f"Bearer {key}"}
    req = urllib.request.Request(f"{BASES[provider]}/{path}", method="POST" if body else "GET",
                                 data=json.dumps(body).encode() if body else None,
                                 headers=auth | {"Content-Type": "application/json"})
    for left in reversed(range(tries)):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if left and (e.code == 429 or e.code >= 500):
                time.sleep(PAUSES[tries - 1 - left])
                continue
            try:
                message = json.load(e)["error"]["message"]
            except (ValueError, KeyError, TypeError):
                message = e.reason
            raise ApiError(provider, e.code, message) from None
        except (OSError, http.client.HTTPException) as e:  # the connection died; silently (a timeout), only one more try
            if not left or isinstance(e, TimeoutError) and left < tries - 1:
                raise
            time.sleep(PAUSES[tries - 1 - left])


def _type_lists(node):
    """Gemini and OpenAI document nullable fields as "type": [t, "null"], not as anyOf."""
    if isinstance(node, list):
        return [_type_lists(n) for n in node]
    if not isinstance(node, dict):
        return node
    if "anyOf" in node:
        return {"type": [t["type"] for t in node["anyOf"]]}
    return {k: _type_lists(v) for k, v in node.items()}


def _follows(value, schema: dict) -> bool:
    """Whether `value` has the shape of one of our schemas (only the keywords they use)."""
    if "anyOf" in schema:
        return any(_follows(value, s) for s in schema["anyOf"])
    kind = schema["type"]
    if kind == "object":
        return isinstance(value, dict) and all(k in value and _follows(value[k], s) for k, s in schema["properties"].items())
    if kind == "array":
        return isinstance(value, list) and all(_follows(v, schema["items"]) for v in value)
    if kind == "null":
        return value is None
    python = {"string": str, "integer": int, "number": (int, float)}[kind]
    return isinstance(value, python) and not isinstance(value, bool) and value in schema.get("enum", [value])


def off_peak(now: datetime) -> bool:
    """DeepSeek charges half outside these UTC hours (Chinese holidays are off-peak too, but we ignore them)."""
    return now.weekday() >= 5 or not (1 <= now.hour < 4 or 6 <= now.hour < 10)


class CutShort(RuntimeError):
    """The answer didn't fit in the most that a model may write at once."""


class Llm:
    """The chosen model with its key. Adds up what its calls cost."""

    def __init__(self, model: str | None = None, key: str | None = None):
        self.model = model or EXTRACT_MODEL
        self.info = LLMS.get(self.model) or {"name": self.model, "provider": provider_of(self.model), "prices": []}
        self.provider = self.info["provider"]
        self.key_env = PROVIDERS[self.provider]["key_env"]
        self.key = key or os.environ.get(self.key_env)
        self.lock = threading.Lock()  # several parts are asked for at once
        self.cost: float | None = 0.0 if self.info["prices"] else None  # USD; None = price unknown

    def _spend(self, tokens_in: int, tokens_out: int) -> None:
        if self.cost is None:
            return
        now = datetime.now(timezone.utc)
        price = [p for p in self.info["prices"] if p.get("from", "") <= now.date().isoformat()][-1]
        half = price.get("half_off_peak") and off_peak(now)
        if "over" in price and tokens_in > price["over"]["tokens"]:
            price = price["over"]
        with self.lock:
            self.cost += (tokens_in * price["in"] + tokens_out * price["out"]) / 1e6 / (2 if half else 1)

    def check(self) -> None:
        """Free request that fails fast if the key is wrong or can't use the model."""
        if self.provider == "anthropic":
            import anthropic
            anthropic.Anthropic(api_key=self.key, max_retries=0, timeout=15).models.retrieve(self.model)
        elif self.provider == "deepseek":
            if not _call("deepseek", "user/balance", self.key, tries=1).get("is_available", True):
                raise ApiError("deepseek", 402, "Insufficient Balance")
        else:
            _call(self.provider, f"models/{self.model}", self.key, tries=1)

    def ask_json(self, prompt: str, schema: dict, what: str) -> dict:
        """Asks for an answer that follows `schema`. A bad one (empty, out of format) gets a second try: usually
        the next one is good, and giving up would throw away the whole analysis. Not one that is too long (CutShort)."""
        ask = {"anthropic": self._ask_claude, "google": self._ask_gemini, "openai": self._ask_openai,
               "deepseek": self._ask_deepseek}[self.provider]
        for last in (False, True):
            text, stop = ask(prompt, schema)
            if last or stop in ("refusal", "max_tokens"):
                self._check_stop(stop, what)
            try:
                data = json.loads(text) if stop == "end_turn" else None
            except ValueError:
                data = None
            if _follows(data, schema):
                return data
            print(f"bad answer ({what}): {stop}, {len(text)} characters", file=sys.stderr)
        raise RuntimeError(f"El modelo no respondió en el formato pedido ({what})")

    @staticmethod
    def _check_stop(stop: str, what: str) -> None:
        if stop == "max_tokens":
            raise CutShort(f"La respuesta del modelo se cortó ({what})")
        if stop == "refusal":
            raise RuntimeError(f"El modelo rechazó la petición ({what})")
        if stop != "end_turn":
            raise RuntimeError(f"El modelo no dio una respuesta válida: {stop} ({what})")

    def _ask_claude(self, prompt: str, schema: dict) -> tuple[str, str]:
        import anthropic
        client = anthropic.Anthropic(api_key=self.key, max_retries=6)
        for pause in (*PAUSES[:2], None):  # the SDK only retries what fails before the answer begins
            try:
                # Thinking is on by default and shares max_tokens with the answer, so leave plenty of room.
                with client.messages.stream(model=self.model, max_tokens=64000, messages=[{"role": "user", "content": prompt}],
                                            output_config={"format": {"type": "json_schema", "schema": schema}}) as answer:
                    msg = answer.get_final_message()
                break
            except (anthropic.APIConnectionError, anthropic.APIStatusError) as e:
                if pause is None or 400 <= getattr(e, "status_code", 0) < 500:
                    raise
            time.sleep(pause)
        self._spend(msg.usage.input_tokens, msg.usage.output_tokens)
        return "".join(b.text for b in msg.content if b.type == "text"), msg.stop_reason

    def _ask_gemini(self, prompt: str, schema: dict) -> tuple[str, str]:
        r = _call("google", f"models/{self.model}:generateContent", self.key, {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": 32000, "responseMimeType": "application/json",
                                 "responseJsonSchema": _type_lists(schema)}})
        used = r.get("usageMetadata", {})  # thoughts are billed as output
        self._spend(used.get("promptTokenCount", 0),
                    used.get("candidatesTokenCount", 0) + used.get("thoughtsTokenCount", 0))
        if not r.get("candidates"):
            return "", "refusal"
        answer = r["candidates"][0]
        reason = answer.get("finishReason", "")
        stop = {"STOP": "end_turn", "MAX_TOKENS": "max_tokens", "SAFETY": "refusal", "PROHIBITED_CONTENT": "refusal",
                "BLOCKLIST": "refusal"}.get(reason, reason)
        parts = answer.get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts if not p.get("thought")), stop

    def _ask_openai(self, prompt: str, schema: dict) -> tuple[str, str]:
        r = _call("openai", "responses", self.key, {
            "model": self.model, "input": prompt, "max_output_tokens": 32000, "store": False,
            "text": {"format": {"type": "json_schema", "name": "respuesta", "strict": True, "schema": _type_lists(schema)}}})
        used = r.get("usage") or {}  # output_tokens includes the reasoning
        self._spend(used.get("input_tokens", 0), used.get("output_tokens", 0))
        parts = [c for item in r.get("output", []) if item.get("type") == "message" for c in item.get("content", [])]
        if any(c.get("type") == "refusal" for c in parts):
            return "", "refusal"
        stop = "end_turn" if r.get("status") == "completed" else (r.get("incomplete_details") or {}).get("reason") or str(r.get("status"))
        stop = {"max_output_tokens": "max_tokens", "content_filter": "refusal"}.get(stop, stop)
        return "".join(c.get("text", "") for c in parts if c.get("type") == "output_text"), stop

    def _ask_deepseek(self, prompt: str, schema: dict) -> tuple[str, str]:
        # It has no JSON Schema mode, only "some valid JSON": the schema goes in the prompt.
        r = _call("deepseek", "chat/completions", self.key, {
            "model": self.model, "max_tokens": 32000, "thinking": {"type": "disabled"},
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": f"{prompt}\n\nResponde solo con un objeto JSON que cumpla este JSON Schema, "
                                                     f"con todos sus campos:\n{json.dumps(schema)}"}]})
        used = r.get("usage") or {}
        self._spend(used.get("prompt_tokens", 0), used.get("completion_tokens", 0))
        answer = r["choices"][0]
        stop = {"stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}.get(answer["finish_reason"], answer["finish_reason"])
        return answer["message"].get("content") or "", stop


# ----------------------------------------------------------------- transcription
_models: dict = {}


def timestamp(seconds: float) -> str:
    m, sec = divmod(int(seconds), 60)
    return f"{m // 60}:{m % 60:02}:{sec:02}"


def transcribe(audio, model_size: str, progress=no_progress, threads: int = 0) -> list[list]:
    """Phrases, each a list of [start, end, word]. `audio`: 16 kHz mono samples. `threads`: 0 = all the cores."""
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    threads = threads or os.cpu_count() or 1  # the library would stop at 4
    if (model_size, threads) not in _models:
        progress(f"Cargando modelo {model_size}…", "transcribe")
        _models.clear()  # one at a time: they take gigabytes
        _models[model_size, threads] = WhisperModel(model_size, compute_type="auto", cpu_threads=threads)
    # Several stretches of audio at once: half the time of one after another, with the same words.
    model = BatchedInferencePipeline(_models[model_size, threads])
    segments, info = model.transcribe(audio, language="es", word_timestamps=True, batch_size=8)
    total = info.duration or 1
    out, words = [], 0
    for seg in segments:
        out += phrases([[round(float(w.start), 2), round(float(w.end), 2), w.word.strip()] for w in seg.words or []])
        words += len(seg.words or [])
        done = min(seg.end / total, 1)
        progress(f"Transcribiendo… {done:.0%}", "transcribe", done, words=words, heard=seg.text.strip()[-120:])
    return out


CLOUD = "cloudflare"  # Whisper large-v3-turbo on Workers AI, reached through the Worker (see Speech in worker/index.ts)
CLOUD_URL = os.environ.get("TRANSCRIBE_URL")
LOCAL_MODEL = os.environ.get("WHISPER_MODEL", "large-v3-turbo")  # what is used without the cloud, or if it fails
RATE = 16000
HOLE = 8  # seconds without a word that are worth a second look


def pieces(audio, seconds: int = 120, look: int = 20) -> list[tuple[int, int]]:
    """Where to cut the audio: at the quietest moment of the last `look` seconds, so that no word is split."""
    import numpy as np

    out, start, step = [], 0, RATE // 10
    while len(audio) - start > (seconds + look) * RATE:
        end = start + seconds * RATE
        volume = np.abs(audio[end - look * RATE:end]).reshape(-1, step).mean(axis=1)
        calm = np.convolve(volume, np.ones(5), "valid")  # half a second
        cut = end - look * RATE + int(calm.argmin()) * step + 5 * step // 2
        out.append((start, cut))
        start = cut
    return [*out, (start, len(audio))]


def to_mp3(audio) -> bytes:
    import io

    import av
    import numpy as np

    data = io.BytesIO()
    with av.open(data, "w", format="mp3") as f:
        stream = f.add_stream("libmp3lame", rate=RATE, layout="mono", bit_rate=64000)
        frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(audio, dtype="float32")[None], format="fltp", layout="mono")
        frame.sample_rate = RATE
        for x in (frame, None):
            f.mux(stream.encode(x))
    return data.getvalue()


def transcribe_in_cloud(audio, progress=no_progress) -> list[list]:
    """Like `transcribe`, with several pieces of the audio at once on Cloudflare's GPUs."""
    parts, ready = pieces(audio), []

    def hear(part: tuple[int, int]) -> list[list]:
        body, offset, length = base64.b64encode(to_mp3(audio[slice(*part)])), part[0] / RATE, (part[1] - part[0]) / RATE
        for attempt in range(3):
            try:
                with urllib.request.urlopen(urllib.request.Request(CLOUD_URL, body), timeout=180) as r:
                    segments = json.load(r)["segments"]
                break
            except (OSError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(2 * 4 ** attempt)
        words = [[round(offset + min(w[k], length), 2) for k in ("start", "end")] + [w["word"].strip()]
                 for s in segments for w in s.get("words") or [] if w["word"].strip()]
        if not words and any(s.get("text", "").strip() for s in segments):
            raise ValueError("the words came without times")
        return words

    def ask(part: tuple[int, int]) -> list[list]:
        words = hear(part)
        # The service sometimes jumps over half a minute, above all with music behind (like the introductions at the
        # start). Asked for on its own, that stretch is heard.
        edges = [part[0] / RATE, *(t for w in words for t in w[:2]), part[1] / RATE]
        for start, end in [h for h in zip(edges[::2], edges[1::2]) if words and h[1] - h[0] >= HOLE]:
            try:
                words = sorted(words + hear((int(start * RATE), int(end * RATE))))
            except (OSError, ValueError) as e:  # what we have is still good
                print(f"hole at {start:.0f}s: {type(e).__name__}: {e}", file=sys.stderr)
        ready.append(len(words))
        done = len(ready) / len(parts)
        progress(f"Transcribiendo en la nube… {done:.0%}", "transcribe", done, words=sum(ready), heard=" ".join(w[2] for w in words)[-120:])
        return words

    progress("Transcribiendo en la nube…", "transcribe")
    pool = ThreadPoolExecutor(8)
    try:
        words = [w for part in pool.map(ask, parts) for w in part]
    finally:
        pool.shutdown(cancel_futures=True)
    if not words:
        raise ValueError("nothing was heard")
    return phrases(words)


def phrases(words: list[list]) -> list[list]:
    """Cuts a stretch of up to 30 seconds where a sentence ends or somebody pauses, so every line has its own time."""
    out: list[list] = []
    for w in words:
        last = out[-1][-1] if out else None
        if not last or last[2].endswith((".", "?", "!", "…")) or w[0] - last[1] > .7 or len(out[-1]) >= 14:
            out.append([])
        out[-1].append(w)
    return out


# Both are downloaded once from Hugging Face (~35 MB). The Dockerfile bakes the same files in.
SEGMENTATION = ("csukuangfj/sherpa-onnx-pyannote-segmentation-3-0", "model.onnx")
VOICE_PRINT = ("csukuangfj/speaker-embedding-models", "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx")


SAME_VOICE = .6  # likeness of two voiceprints: one person's are above .7 and two people's below .4


def same_people(prints: dict[int, tuple[float, list[float]]]) -> dict[int, int]:
    """Which voices are one person: {voice: the voice that stands for it}. `prints`: {voice: (seconds, voiceprint)}."""
    import numpy as np

    unit = lambda x: x / (np.linalg.norm(x) or 1)
    groups = [([v], seconds * unit(np.asarray(p, float))) for v, (seconds, p) in prints.items()]
    while len(groups) > 1:
        like, i, j = max((float(unit(groups[i][1]) @ unit(groups[j][1])), i, j) for j in range(len(groups)) for i in range(j))
        if like < SAME_VOICE:
            break
        b = groups.pop(j)
        groups[i] = groups[i][0] + b[0], groups[i][1] + b[1]
    return {v: g[0][0] for g in groups for v in g[0]}


def join_voices(audio, turns: list[list], extractor) -> list[list]:
    """The first separation splits a person in several voices (laughing, shouting, with music behind). Joins them.
    Asking it for a fixed number of voices is no good: a jingle takes one place and two people share the other."""
    import numpy as np

    seconds: dict[int, float] = {}
    for start, end, v in turns:
        seconds[v] = seconds.get(v, 0) + end - start
    prints = {}
    for v, total in seconds.items():
        sound, left = [], 40.0  # seconds of its longest turns: enough to know a voice
        for start, end, _ in sorted((t for t in turns if t[2] == v), key=lambda t: t[0] - t[1]):
            if left > 0:
                sound.append(audio[int(start * RATE):int(min(end, start + min(left, 10)) * RATE)])
                left -= min(end - start, 10)
        stream = extractor.create_stream()
        stream.accept_waveform(RATE, np.concatenate(sound))
        stream.input_finished()
        if total >= 2 and extractor.is_ready(stream):
            prints[v] = total, extractor.compute(stream)
    person = same_people(prints)
    # Without the crumbs, their words go to whoever is speaking around them.
    return [[start, end, person[v]] for start, end, v in turns if v in person] or turns


def diarize(audio, progress=no_progress, threads: int = 0) -> list[list]:
    """Who speaks when: [start, end, voice number]. `threads`: 0 = all the cores."""
    import sherpa_onnx as so
    from huggingface_hub import hf_hub_download

    progress("Distinguiendo las voces…", "voices")
    threads = threads or os.cpu_count() or 1
    voice_print = so.SpeakerEmbeddingExtractorConfig(model=hf_hub_download(*VOICE_PRINT), num_threads=threads)
    engine = so.OfflineSpeakerDiarization(so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=hf_hub_download(*SEGMENTATION)),
            num_threads=threads),
        embedding=voice_print,
        clustering=so.FastClusteringConfig(num_clusters=-1, threshold=0.7),
        min_duration_on=0.3, min_duration_off=0.5))

    def on_chunk(done: int, total: int) -> int:
        progress(f"Distinguiendo las voces… {done / max(total, 1):.0%}", "voices", done / max(total, 1))
        return 0

    turns = engine.process(audio, callback=on_chunk).sort_by_start_time()
    return join_voices(audio, [[round(t.start, 2), round(t.end, 2), t.speaker] for t in turns], so.SpeakerEmbeddingExtractor(voice_print))


class Diarizer:
    """`diarize` in a process of its own, while this one transcribes (in a thread it would hold everything up)."""

    CHILD = """import json, sys, numpy, podcast_movies as pm
say = lambda x: print("@" + json.dumps(x), flush=True)
say(pm.diarize(numpy.load(sys.argv[1]), lambda message, stage, done=None, **_: done and say(done), int(sys.argv[2])))"""

    def __init__(self, audio, threads: int):
        import numpy
        self.folder = tempfile.TemporaryDirectory()
        numpy.save(f"{self.folder.name}/audio.npy", audio)
        self.done, self.turns = 0.0, None
        self.process = subprocess.Popen([sys.executable, "-c", self.CHILD, f"{self.folder.name}/audio.npy", str(threads)],
                                        cwd=Path(__file__).parent, stdout=subprocess.PIPE, text=True)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self) -> None:
        for line in self.process.stdout:
            if line.startswith("@"):  # the rest is chatter of the libraries
                value = json.loads(line[1:])
                if isinstance(value, list):
                    self.turns = value
                else:
                    self.done = value

    def result(self, progress=no_progress) -> list[list]:
        while self.reader.is_alive():
            progress(f"Distinguiendo las voces… {self.done:.0%}", "voices", self.done)
            self.reader.join(.5)
        if self.process.wait() or self.turns is None:
            raise RuntimeError(f"voices: exit code {self.process.returncode}")
        return self.turns

    def close(self) -> None:
        self.process.kill()
        self.process.wait()
        self.folder.cleanup()


def label_words(segments: list[list], turns: list[list]) -> str:
    """Transcript with one line per turn: "[h:mm:ss] Voz 1: text" (no voice without `turns`)."""
    def voice(start, end):
        # Largest overlap; a word that falls in a gap goes to the closest turn.
        return max(turns, key=lambda t: min(end, t[1]) - max(start, t[0]))[2]

    number: dict[int, int] = {}  # voices are numbered in order of appearance
    lines = []
    for seg in segments:
        who = [voice(w[0], w[1]) if turns else None for w in seg]
        for i in range(1, len(who) - 1):  # a lone word inside somebody's sentence is noise
            if who[i - 1] == who[i + 1]:
                who[i] = who[i - 1]
        start = 0
        for i in range(1, len(seg) + 1):
            if i == len(seg) or who[i] != who[start]:
                label = f"Voz {number.setdefault(who[start], len(number) + 1)}: " if turns else ""
                lines.append(f"[{timestamp(seg[start][0])}] {label}{' '.join(w[2] for w in seg[start:i])}")
                start = i
    return "\n".join(lines)


def _cached(path: Path, compute):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    data = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


PARALLEL_CORES = 4  # with fewer, transcribing and telling voices apart at once gains nothing


def listen(source: Path, model: str, cache: Path, progress, warn) -> str:
    """audio -> transcript with voices. Each slow step is cached on its own, so retrying
    doesn't transcribe again."""
    from faster_whisper.audio import decode_audio

    samples = []

    def audio():
        if not samples:
            progress("Abriendo el audio…", "transcribe")
            samples.append(decode_audio(str(source)))
            progress("Audio listo", audio_seconds=len(samples[0]) / 16000)
        return samples[0]

    words, voices = cache / f"words-{model}.json", cache / "voices.json"
    cores, apart = os.cpu_count() or 1, None
    if cores >= PARALLEL_CORES and not words.exists() and not voices.exists():
        # Both at once, with the cores shared out so that they end at about the same time.
        share = cores if model == CLOUD else round(cores * 3 / 8)
        apart = Diarizer(audio(), share)
        cores = cores - share or cores
    try:
        if model == CLOUD:
            try:
                _cached(words, lambda: transcribe_in_cloud(audio(), progress))
            except Exception as e:  # out of quota, overloaded…: slower is better than nothing
                print(f"transcribe_in_cloud: {type(e).__name__}: {e}", file=sys.stderr)
                warn("La transcripción en la nube falló, así que se hizo en el servidor, que tarda más.")
                model = LOCAL_MODEL
                words = cache / f"words-{model}.json"
                progress("Transcribiendo en el servidor…", whisper=model)
        segments = _cached(words, lambda: transcribe(audio(), model, progress, threads=cores))
        progress("Transcripción lista", words=sum(map(len, segments)), audio_seconds=segments[-1][-1][1] if segments and not samples else 0)
        try:
            turns = _cached(voices, lambda: apart.result(progress) if apart else diarize(audio(), progress))
        except Exception as e:  # an unlabelled transcript is still useful
            print(f"diarize: {type(e).__name__}: {e}", file=sys.stderr)
            warn("No se pudieron distinguir las voces, así que no se indica quién dijo cada cosa.")
            turns = []
    finally:
        if apart:
            apart.close()
    progress("Voces listas", voices=len({t[2] for t in turns}))
    return label_words(segments, turns)


def clean_names(names: list[str]) -> list[str]:
    return list(dict.fromkeys(n for n in (re.sub(r"[\s:\[\]]+", " ", x).strip()[:40] for x in names) if n))[:10]


def name_voices(transcript: str, llm: Llm | None = None) -> str:
    """Replaces "Voz N" labels with names, where the conversation (above all, the introductions) makes clear who is who."""
    label = re.compile(r"^(\[[\d:]+\] )Voz (\d+): (.*)$", re.M)
    spoken: dict[int, int] = {}
    for _, n, text in label.findall(transcript):
        spoken[int(n)] = spoken.get(int(n), 0) + len(text.split())
    if not spoken:
        return transcript
    shares = ", ".join(f"Voz {v}: {n / (sum(spoken.values()) or 1):.0%}" for v, n in sorted(spoken.items()))
    data = (llm or Llm()).ask_json(f"{NAMES_PROMPT}\n\nCuánto habla cada una: {shares}\n\n<transcripcion>\n{transcript}\n</transcripcion>",
                                   NAMES_SCHEMA, "voces")
    who = {v["voice"]: name[0] for v in data["voices"] if v["voice"] in spoken and (name := clean_names([v["name"] or ""]))}
    return label.sub(lambda m: f"{m[1]}{who.get(int(m[2]), f'Voz {m[2]}')}: {m[3]}", transcript)


# ----------------------------------------------------------------- extraction
def chunks(text: str, size: int = CHUNK_CHARS):
    buf, n = [], 0
    for line in text.splitlines():
        if n + len(line) > size and buf:
            yield "\n".join(buf)
            buf, n = [], 0
        buf.append(line)
        n += len(line) + 1
    if buf:
        yield "\n".join(buf)


STAMP = re.compile(r"^\[(\d+:\d\d:\d\d)\]\s*")
LABEL = re.compile(r"^([^\W\d_][\w .'’-]{0,39}):\s+")


def split_line(line: str) -> tuple[str, str, str]:
    """"[0:01:02] Fio: hola" -> ("0:01:02", "Fio", "hola"); missing parts are ""."""
    m = STAMP.match(line)
    rest = line[m.end():] if m else line
    who = LABEL.match(rest)
    return m.group(1) if m else "", who.group(1) if who else "", rest[who.end():] if who else rest


def speakers_in(transcript: str) -> set[str]:
    """Labels used by the lines. In a hand-made .txt, a colon after a word isn't a speaker unless it recurs."""
    count: dict[str, int] = {}
    for line in transcript.splitlines():
        time, who, _ = split_line(line)
        if who:
            count[who] = count.get(who, 0) + (3 if time else 1)
    return {who for who, n in count.items() if n >= 3}


def plain(text: str) -> str:
    """Only its letters and digits, without case or accents."""
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFD", text.casefold()))


class QuoteFinder:
    """Finds the model's quotes in the transcript, so what we show is what was really said
    (and when), never a paraphrase."""

    ANCHOR = 5  # consecutive words that must match
    BEFORE, AFTER = 45, 60  # words of conversation kept around a quote

    def __init__(self, transcript: str, speakers: set[str] = frozenset()):
        self.words: list[str] = []
        self.source: list[tuple[str, str]] = []  # (time, speaker) of each word
        for line in transcript.splitlines():
            time, who, text = split_line(line)
            if who not in speakers:
                who, text = "", f"{who}: {text}" if who else text
            for w in text.split():
                self.words.append(w)
                self.source.append((time, who))
        self.keys = [self.key(w) for w in self.words]
        self.plain = [plain(w) for w in self.words]
        self.index: dict[tuple, int] = {}
        for i in range(len(self.keys) - self.ANCHOR + 1):
            self.index.setdefault(tuple(self.keys[i:i + self.ANCHOR]), i)

    @staticmethod
    def key(word: str) -> str:
        return re.sub(r"\W", "", word.casefold())

    def _range(self, quote: str, anchor: int = ANCHOR) -> tuple[int, int] | None:
        """Where the quote is, as word positions. It has one author: the longest stretch by the same person."""
        q = [self.key(w) for w in quote.split()]
        for i in range(len(q) - anchor + 1):
            words = tuple(q[i:i + anchor])
            if anchor == self.ANCHOR:
                pos = self.index.get(words)
            else:  # so few words only prove something if they were said once
                hits = [k for k in range(len(self.keys) - anchor + 1) if tuple(self.keys[k:k + anchor]) == words]
                pos = hits[0] if len(hits) == 1 else None
            if pos is not None:
                start, end = max(pos - i, 0), min(pos - i + len(q), len(self.words))
                runs = [list(g) for _, g in groupby(range(start, end), key=lambda k: self.source[k][1])]
                best = max(runs, key=len)
                return best[0], best[-1] + 1
        return None

    def _text(self, start: int, end: int) -> str:
        return " ".join(self.words[start:end])

    def find(self, quote: str) -> dict | None:
        if not (at := self._range(quote)):
            return None
        time, who = self.source[at[0]]
        return {"time": time, "speaker": who, "quote": self._text(*at)}

    def said(self, title: str) -> list[tuple[int, int]]:
        """Where a title is pronounced: the same letters however they were split ("Prime Time", "Primetime"),
        or nearly the same if it never appears like that."""
        target = plain(title)
        if len(target) < 2:
            return []
        exact, close = [], []
        match = SequenceMatcher(b=target, autojunk=False)
        for i in range(len(self.plain)):
            if not self.plain[i]:
                continue
            letters = ""
            for j in range(i, len(self.plain)):
                letters += self.plain[j]
                if letters == target:
                    exact.append((i, j + 1))
                    break
                if len(letters) > len(target) + 2:
                    break
                if not exact and len(target) >= 6 and len(letters) >= len(target) - 2:
                    match.set_seq1(letters)
                    if match.real_quick_ratio() >= .8 and match.quick_ratio() >= .8 and (r := match.ratio()) >= .8:
                        close.append((r, i, j + 1))
        if exact or not close:
            return [h for h in exact if self.words[h[0]].lstrip("¡¿«\"'(")[:1].isupper()] or exact
        best = max(r for r, *_ in close)
        return [(i, j) for r, i, j in close if r == best]

    def _around(self, start: int, end: int) -> list[dict]:
        """What was said between two positions, one entry per turn."""
        turns = [list(g) for _, g in groupby(range(start, end), key=lambda k: self.source[k][1])]
        return [{"speaker": self.source[t[0]][1], "text": self._text(t[0], t[-1] + 1)} for t in turns]

    def mentions(self, titles: list[str], quotes: list[str]) -> list[dict]:
        """The passages about a movie, in order, with the conversation around them. One of them is always where the
        title is said, whatever the model quoted: without it nobody can tell if the movie is right."""
        ranges = [r for r in map(self._range, quotes) if r]
        hits = next((h for h in map(self.said, titles) if h), [])
        if not hits and not ranges:
            ranges = [r for r in (self._range(q, 3) for q in quotes) if r]
        if hits and not any(a <= i < b for i, _ in hits for a, b in ranges):
            i, j = min(hits, key=lambda h: min((abs(h[0] - a) for a, _ in ranges), default=0))
            a, b = i, i + 1
            while a > max(0, i - 12) and self.source[a - 1][1] == self.source[i][1]:
                a -= 1
            while b < min(len(self.words), j + 25) and self.source[b][1] == self.source[i][1]:
                b += 1
            ranges.append((a, b))
        joined: list[tuple[int, int]] = []
        for a, b in sorted(ranges):
            if joined and a < joined[-1][1] and self.source[a][1] == self.source[joined[-1][0]][1]:
                joined[-1] = (joined[-1][0], max(b, joined[-1][1]))
            else:
                joined.append((a, b))
        out = []
        for a, b in joined:
            time, who = self.source[a]
            title = next((self._text(i, min(j, b)) for i, j in hits if a <= i < b), "")
            out.append({"time": time, "speaker": who, "quote": self._text(a, b), "said": title,
                        "before": self._around(max(0, a - self.BEFORE), a),
                        "after": self._around(b, min(len(self.words), b + self.AFTER))})
        return out


MAX_MENTIONS = 6


def merge_mentions(a: dict, b: dict) -> None:
    """Fold a second appearance of the same movie into the first one."""
    seen = {m["quote"] for m in a["mentions"]}
    a["mentions"] = (a["mentions"] + [m for m in b["mentions"] if m["quote"] not in seen])[:MAX_MENTIONS]
    a["opinions"] = merge_opinions(a.get("opinions", []) + b.get("opinions", []))


def merge_opinions(opinions: list[dict]) -> list[dict]:
    """One opinion per person: scores are averaged and what they said is kept."""
    by: dict[str, list[dict]] = {}
    for o in opinions:
        by.setdefault(o["speaker"], []).append(o)
    return [{"speaker": who, "sentiment": round(sum(o["sentiment"] for o in os_) / len(os_), 2),
             "says": " ".join(dict.fromkeys(o["says"] for o in os_ if o["says"]))} for who, os_ in by.items()]


def overall(opinions: list[dict]) -> float | None:
    """The movie's score: everybody counts the same. None = named without an opinion."""
    return round(sum(o["sentiment"] for o in opinions) / len(opinions), 2) if opinions else None


def extract_movies(transcript: str, progress=no_progress, llm: Llm | None = None, day: str = "") -> list[dict]:
    llm = llm or Llm()
    found: dict[str, dict] = {}
    parts = list(chunks(transcript))
    speakers = speakers_in(transcript)
    when, ready = f"\n\nEl episodio es del {day}." if day else "", []

    def read(text: str, name: str, halvings: int = 3) -> list[dict]:
        try:
            return llm.ask_json(f"{EXTRACT_PROMPT}{when}\n\n<transcripcion>\n{text}\n</transcripcion>", EXTRACT_SCHEMA, name)["movies"]
        except CutShort:  # so many movies that the answer doesn't fit: half at a time
            lines = text.splitlines()
            if not halvings or len(lines) < 2:
                raise
            middle = len(lines) // 2
            return [m for half in (lines[:middle], lines[middle:]) for m in read("\n".join(half), name, halvings - 1)]

    def ask(i: int) -> dict:
        data = {"movies": read(parts[i], f"fragmento {i + 1}/{len(parts)}")}
        ready.append(len(data["movies"]))
        report()
        return data

    def report():
        progress(f"Buscando películas en el texto… {len(ready)}/{len(parts)}", "extract", len(ready) / len(parts),
                 parts=len(parts), movies=sum(ready))

    report()
    with ThreadPoolExecutor(4) as pool:  # the answers come back in the order of the parts
        answers = list(pool.map(ask, range(len(parts))))
    for part, data in zip(parts, answers):
        finder = QuoteFinder(part, speakers)
        for item in data["movies"]:
            name = item.get("title_original") or item.get("title_mentioned")
            if not name:
                continue
            item["mentions"] = finder.mentions([item.get("title_mentioned") or "", item.get("title_original") or ""],
                                               item.pop("quotes", []))
            item["opinions"] = merge_opinions([
                {"speaker": o["speaker"] if o["speaker"] in speakers else "",
                 "sentiment": max(-1, min(1, o["sentiment"])), "says": o["says"]} for o in item["opinions"]])
            key = name.casefold().strip()
            if key in found:
                merge_mentions(found[key], item)
            else:
                found[key] = item
    return list(found.values())


def relate_movies(movies: list["Movie"], transcript: str, llm: Llm | None = None) -> None:
    """Fills `themes`, `tags` and `relations` of the matched movies. Shared people are not stored:
    the page derives them from the credits, so they also work on old and merged lists."""
    ok = [m for m in movies if m.matched]
    if len(ok) < 2:
        return
    listing = "\n".join(f"{i}. {m.title} ({m.original_title}, {m.year}) — {', '.join(m.directors)}. {m.context}"
                        for i, m in enumerate(ok, 1))
    data = (llm or Llm()).ask_json(f"{RELATE_PROMPT}\n\n<peliculas>\n{listing}\n</peliculas>\n\n"
                                   f"<transcripcion>\n{transcript}\n</transcripcion>", RELATE_SCHEMA, "relaciones")
    valid = range(1, len(ok) + 1)
    for t in data["themes"]:
        members = sorted({n for n in t["movies"] if n in valid})
        if len(members) > 1 and t["name"].strip():
            for n in members:
                ok[n - 1].themes.append({"name": t["name"].strip(), "why": t["why"]})
    for t in data["tags"]:
        name, members = " ".join(t["name"].split())[:40], sorted({n for n in t["movies"] if n in valid})
        if name and len(members) > 1:
            for n in members:
                if name.casefold() not in map(str.casefold, ok[n - 1].tags):
                    ok[n - 1].tags.append(name)
    seen = set()
    for link in data["links"]:
        pair = frozenset((link["a"], link["b"]))
        if len(pair) == 2 and all(n in valid for n in pair) and (pair, link["kind"]) not in seen:
            seen.add((pair, link["kind"]))
            ok[link["a"] - 1].relations.append(
                {"to": ok[link["b"] - 1].tmdb_id, "kind": link["kind"], "why": link["why"]})


def add_groups(movies: list["Movie"], groups: list[dict]) -> None:
    for g in groups:
        for x in g["movies"]:
            m = movies[x["index"]]
            name = next((t for t in m.tags if t.casefold() == g["name"].casefold()), None)
            if not name:
                name = g["name"]
                m.tags.append(name)
            if x["position"]:
                m.ranks[name] = x["position"]


MAX_REQUEST = 500  # characters


def group_movies(movies: list[dict], request: str, transcript: str = "", llm: Llm | None = None) -> dict:
    """The groups somebody asks for in their own words: {"groups": [{name, movies: [{index, position or 0}]}], "note"}.
    `movies`: as in a saved list. Without the transcript it goes by the quotes that each movie keeps."""
    def joined(m, key):
        return ", ".join(str(x) for x in m.get(key) or [])

    def describe(m: dict) -> str:
        facts = [f"{m.get('title') or m.get('mentioned_as')} ({m.get('original_title') or '?'}, {m.get('year') or '?'})",
                 f"De: {joined(m, 'directors')}", f"Con: {joined(m, 'cast')}", f"Géneros: {joined(m, 'genres')}",
                 f"Países: {joined(m, 'countries')}", f"Minutos: {m.get('runtime') or ''}", f"Nota en TMDB: {m.get('rating') or ''}",
                 f"Tags: {joined(m, 'tags')}", f"En el podcast la llaman: {m.get('mentioned_as') or ''}", f"Resumen: {m.get('context') or ''}"]
        facts += [f"Opinión de {o.get('speaker') or 'alguien'} ({o.get('sentiment')}, de -1 a 1): {o.get('says')}" for o in m.get("opinions") or []]
        if not transcript:
            facts.append("Conversación:" + "".join(
                f"\n  [{q.get('time') or '-'}] " + " / ".join(f"{t.get('speaker') or '-'}: {t.get('text')}" for t in [
                    *q.get("before", []), {"speaker": q.get("speaker"), "text": q.get("quote")}, *q.get("after", [])])
                for q in m.get("mentions") or []))
        return "\n".join(f for f in facts if not f.endswith(": "))

    listing = "\n\n".join(f"{i}. {describe(m)}" for i, m in enumerate(movies, 1))
    known = {t.casefold(): t for m in movies for t in m.get("tags") or []}
    data = (llm or Llm()).ask_json(
        f"{GROUP_PROMPT}\n\n<pedido>\n{request}\n</pedido>\n\n<tags_que_ya_existen>\n{', '.join(known.values())}\n</tags_que_ya_existen>\n\n"
        f"<peliculas>\n{listing}\n</peliculas>" + (f"\n\n<transcripcion>\n{transcript}\n</transcripcion>" if transcript else ""),
        GROUP_SCHEMA, "grupos")
    groups: dict[str, dict] = {}
    for g in data["groups"]:
        name = " ".join(g["name"].split())[:40].strip()
        inside = groups.setdefault(name.casefold(), {"name": known.get(name.casefold(), name), "movies": {}})["movies"]
        for x in g["movies"]:
            if 1 <= x["movie"] <= len(movies):
                inside.setdefault(x["movie"] - 1, max(0, x["position"]))
    return {"groups": [{"name": g["name"], "movies": [{"index": i, "position": p} for i, p in
                                                      sorted(g["movies"].items(), key=lambda x: x[1] or math.inf)]}
                       for g in groups.values() if g["name"] and g["movies"]], "note": data["note"].strip()}


def check_tmdb_key(key: str) -> None:
    """Raises urllib.error.HTTPError(401) for an invalid TMDB key or token."""
    Tmdb(key).get("/authentication")


# ----------------------------------------------------------------- TMDB
class Tmdb:
    BASE = "https://api.themoviedb.org/3"

    def __init__(self, key: str):
        self.key = key

    def get(self, path: str, **params):
        headers = {}
        if len(self.key) > 40:  # v4 read access token
            headers["Authorization"] = f"Bearer {self.key}"
        else:
            params["api_key"] = self.key
        url = f"{self.BASE}{path}?{urllib.parse.urlencode(params)}"
        for pause in (1, 4, 10, None):  # hundreds of requests per episode: one that fails can't spoil the rest
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=20) as r:
                    return json.load(r)
            except (OSError, http.client.HTTPException) as e:
                if pause is None or isinstance(e, urllib.error.HTTPError) and e.code != 429 and e.code < 500:
                    raise
            time.sleep(pause)

    def search(self, title: str, year: int | None = None) -> list[dict]:
        params = {"query": title, "language": "es-ES", "include_adult": "false"} | ({"year": year} if year else {})
        return self.get("/search/movie", **params).get("results", [])

    def releases(self, day: date) -> list[dict]:
        """The best known movies from around a day: about what podcasts talk most, and what language models know least."""
        params = {"language": "es-ES", "include_adult": "false", "sort_by": "popularity.desc",
                  "primary_release_date.gte": (day - timedelta(days=500)).isoformat(),
                  "primary_release_date.lte": (day + timedelta(days=150)).isoformat()}
        with ThreadPoolExecutor(6) as pool:
            pages = pool.map(lambda n: self.get("/discover/movie", page=n, **params).get("results", []), range(1, 16))
            return [m for page in pages for m in page]

    def lookup(self, query: str) -> list[dict]:
        """Candidates for a person to choose from. `query`: a title, optionally followed by its year,
        or an IMDb / TMDB link or id."""
        query = query.strip()
        if m := re.search(r"themoviedb\.org/(?:[a-z-]+/)?movie/(\d+)", query):
            try:
                results = [self.get(f"/movie/{m[1]}", language="es-ES")]
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    raise
                results = []
        elif m := re.search(r"\btt\d{6,}\b", query):
            results = self.get(f"/find/{m[0]}", external_source="imdb_id", language="es-ES").get("movie_results", [])
        else:
            params = {"language": "es-ES", "include_adult": "false"}
            results = []
            # "Dune 1984" is a title and a year, but "Blade Runner 2049" is only a title: try both.
            if m := re.fullmatch(r"(.+?)[\s,(]+((?:18|19|20)\d\d)\)?", query):
                results = self.get("/search/movie", query=m[1], year=m[2], **params).get("results", [])[:8]
            results = results + self.get("/search/movie", query=query, **params).get("results", [])
        return [{"tmdb_id": r["id"], "title": r.get("title") or r.get("original_title") or "",
                 "original_title": r.get("original_title") or "", "year": (r.get("release_date") or "")[:4],
                 "overview": r.get("overview") or "",
                 "poster_url": f"{IMG}/w92{r['poster_path']}" if r.get("poster_path") else ""}
                for r in {r["id"]: r for r in results}.values()][:20]

    def details(self, tmdb_id: int) -> dict:
        """Full movie record (Spanish where available) with credits, IMDb id and trailers."""
        return self.get(f"/movie/{tmdb_id}", language="es-ES", include_video_language="es,en,null",
                        append_to_response="credits,external_ids,videos")


IMG = "https://image.tmdb.org/t/p"


def _trailer(videos: list[dict]) -> str:
    yt = [v for v in videos if v.get("site") == "YouTube" and v.get("type") in ("Trailer", "Teaser")]
    yt.sort(key=lambda v: (v.get("type") != "Trailer", not v.get("official"), v.get("iso_639_1") != "es"))
    return f"https://www.youtube.com/watch?v={yt[0]['key']}" if yt else ""


def movie_from_tmdb(d: dict, mentioned: str = "", context: str = "") -> "Movie":
    crew = d.get("credits", {}).get("crew", [])
    cast = d.get("credits", {}).get("cast", [])
    date = d.get("release_date") or ""
    return Movie(
        title=d.get("title") or d.get("original_title") or mentioned,
        original_title=d.get("original_title", ""),
        year=int(date[:4]) if date[:4].isdigit() else None,
        tmdb_id=d.get("id"),
        imdb_id=(d.get("external_ids") or {}).get("imdb_id") or d.get("imdb_id") or None,
        mentioned_as=mentioned,
        context=context,
        release_date=date,
        runtime=d.get("runtime") or None,
        genres=[g["name"] for g in d.get("genres", [])],
        overview=d.get("overview") or "",
        tagline=d.get("tagline") or "",
        directors=[c["name"] for c in crew if c.get("job") == "Director"],
        writers=list(dict.fromkeys(c["name"] for c in crew if c.get("department") == "Writing"))[:4],
        cast=[c["name"] for c in cast[:8]],
        countries=[c["name"] for c in d.get("production_countries", [])],
        original_language=d.get("original_language") or "",
        rating=round(d["vote_average"], 1) if d.get("vote_average") else None,
        vote_count=d.get("vote_count") or 0,
        poster_url=f"{IMG}/w342{d['poster_path']}" if d.get("poster_path") else "",
        backdrop_url=f"{IMG}/w780{d['backdrop_path']}" if d.get("backdrop_path") else "",
        trailer_url=_trailer((d.get("videos") or {}).get("results", [])),
    )


@dataclass
class Movie:
    title: str
    year: int | None = None
    imdb_id: str | None = None
    tmdb_id: int | None = None
    mentioned_as: str = ""
    context: str = ""
    matched: bool = True
    unsure: bool = False  # it may be another movie: a person should check
    original_title: str = ""
    release_date: str = ""
    runtime: int | None = None
    genres: list[str] = field(default_factory=list)
    overview: str = ""
    tagline: str = ""
    directors: list[str] = field(default_factory=list)
    writers: list[str] = field(default_factory=list)
    cast: list[str] = field(default_factory=list)
    countries: list[str] = field(default_factory=list)
    original_language: str = ""
    rating: float | None = None
    vote_count: int = 0
    poster_url: str = ""
    backdrop_url: str = ""
    trailer_url: str = ""
    # {time: "h:mm:ss" or "", speaker or "", quote, said: the title as heard in the quote or "", before and after: [{speaker, text}]}
    mentions: list[dict] = field(default_factory=list)
    opinions: list[dict] = field(default_factory=list)  # {speaker or "", sentiment: -1..1, says}
    sentiment: float | None = None  # average of the opinions; None = named without an opinion
    themes: list[dict] = field(default_factory=list)  # {name, why}
    tags: list[str] = field(default_factory=list)  # subgroups of the list; people edit them by hand
    ranks: dict[str, int] = field(default_factory=dict)  # tag -> place in it, for the tags that are a ranking
    relations: list[dict] = field(default_factory=list)  # {to: tmdb_id, kind: LINK_KINDS, why}
    order: int = 0  # position in which it was first named, for mentions without a time

    @property
    def imdb_url(self):
        return f"https://www.imdb.com/title/{self.imdb_id}/" if self.imdb_id else ""

    @property
    def letterboxd_url(self):
        # letterboxd.com/imdb/<id> redirects to the film page
        return f"https://letterboxd.com/imdb/{self.imdb_id}/" if self.imdb_id else ""

    @property
    def tmdb_url(self):
        return f"https://www.themoviedb.org/movie/{self.tmdb_id}" if self.tmdb_id else ""

    def to_dict(self) -> dict:
        return asdict(self) | {"imdb_url": self.imdb_url, "letterboxd_url": self.letterboxd_url,
                               "tmdb_url": self.tmdb_url}


def likeness(heard: str, title: str) -> float:
    """0..1. A title said in part ("Doomsday" for "Avengers: Doomsday") is nearly as good as the whole one."""
    a, b = plain(heard), plain(title)
    if not a or not b:
        return 0
    if a == b:
        return 1
    ratio = SequenceMatcher(None, a, b, autojunk=False).ratio()
    return max(ratio, .8) if min(len(a), len(b)) >= 5 and (b.startswith(a) or b.endswith(a) or a.startswith(b)) else ratio


def released(film: dict) -> date | None:
    try:
        return date.fromisoformat(film.get("release_date") or "")
    except ValueError:
        return None


def candidates(item: dict, search, releases: list[dict], day: date) -> list[tuple[float, dict]]:
    """TMDB movies that could be the one named, best first, with a score."""
    heard, guess = item.get("title_mentioned") or "", item.get("title_original") or ""
    year = item.get("year") if isinstance(item.get("year"), int) else None
    found: dict[int, dict] = {}
    like: dict[int, float] = {}

    def add(films, first):
        for n, film in enumerate(films):
            names = film.get("title") or "", film.get("original_title") or ""
            # The model's guess counts less than what was said: it swaps titles it doesn't know for others it does.
            score = max([likeness(heard, t) for t in names] + [.85 * likeness(guess, t) for t in names] + [0 if n else first])
            found.setdefault(film["id"], film)
            like[film["id"]] = max(like.get(film["id"], 0), score)

    if heard:
        add(search(heard, None), .7)
        add(search(heard, day.year), 0)
    if guess and plain(guess) != plain(heard):
        add(search(guess, None), .75)  # its first result may be listed under a title we can't compare
        if year:
            add(search(guess, year), .75)
    add([f for f in releases if max(likeness(t, n) for t in (heard, guess) for n in (f.get("title") or "", f.get("original_title") or "")) >= .72], 0)

    words = heard.split()
    if len(words) > 2 and max(like.values(), default=0) < .9:  # one misheard word is enough for TMDB to find nothing
        for k in range(min(len(words), 8)):
            add(search(" ".join(words[:k] + words[k + 1:]), None), 0)

    def score(film):
        out, total = released(film), like[film["id"]] + min(.2, math.log10((film.get("vote_count") or 0) + 1) * .05)
        if out and -150 <= (day - out).days <= 500:
            total += .25
        elif not out or (out - day).days > 400:
            total -= .3
        return total + (.1 if out and year and abs(out.year - year) <= 1 else 0)
    ranked = sorted(((score(f), f) for f in found.values()), key=lambda c: -c[0])
    return [c for c in ranked if like[c[1]["id"]] >= .5][:MAX_CANDIDATES]


MAX_CANDIDATES = 8
CHOOSE_PROMPT = """Abajo tienes películas nombradas en un podcast y, para cada una, las candidatas que encontramos en TMDB.
Elige cuál es de verdad, como lo haría alguien que escucha el episodio.

- Lo que más pesa es la conversación: director, actores, argumento, género, si es un estreno o un clásico, si comparan
  películas del mismo año.
- La fecha del episodio importa: los podcasts hablan sobre todo de estrenos. Si varias candidatas se llaman igual o
  parecido y nada indica que hablen de una antigua, es la más cercana a la fecha del episodio. Muchos estrenos serán
  posteriores a lo que conoces: fíate de las candidatas, no de tu memoria.
- El título viene de una transcripción automática: puede estar mal escrito, incompleto o partido.
- El «título supuesto» lo adivinó un paso anterior y a menudo se equivoca.

Para cada película:
- choice: el número de la candidata, o 0 si ninguna encaja. Es mejor 0 que una película equivocada.
- sure: «si» solo si la conversación o el título no dejan dudas; si no, «no».
- search: si choice es 0 y deduces de qué película hablan, el título con que buscarla; si no, null."""
PROMPTS_VERSION = hashlib.sha256((NAMES_PROMPT + EXTRACT_PROMPT + CHOOSE_PROMPT + RELATE_PROMPT).encode()).hexdigest()[:6]
CHOOSE_SCHEMA = _schema(picks=_array(_schema(movie=INT, choice=INT, sure={"type": "string", "enum": ["si", "no"]},
                                             search=_nullable(STR))))


def heard_as(item: dict) -> str:
    """The conversation where a movie is named, for the model to recognise it."""
    quotes = item.get("mentions") or []
    main = next((q for q in quotes if q.get("said")), quotes[0] if quotes else None)
    if not main:
        return ""
    turns = [*main.get("before", []), {"speaker": main["speaker"], "text": main["quote"]}, *main.get("after", [])]
    return "\n".join(f"  {t['speaker'] or '-'}: {t['text']}" for t in turns)


def choose(items: list[dict], options: list[list[tuple[float, dict]]], llm: Llm, when: str) -> dict[int, tuple[dict | None, bool, str]]:
    """Asks the model which candidate each movie is: {position: (film or None, sure, title to search instead)}."""
    picks, size = {}, 20
    for start in range(0, len(items), size):
        blocks = []
        for n in range(start, min(start + size, len(items))):
            it = items[n]
            blocks.append(f"## Película {n + 1}: «{it.get('title_mentioned') or ''}» (título supuesto: {it.get('title_original') or 'ninguno'})\n"
                          f"Resumen: {it.get('context') or ''}\nConversación:\n{heard_as(it)}\nCandidatas:\n" + ("\n".join(
                              f"  {k}. {f.get('title')} / {f.get('original_title')} — estreno {f.get('release_date') or 'sin fecha'}, "
                              f"{f.get('vote_count') or 0} votos. {(f.get('overview') or '')[:160]}"
                              for k, (_, f) in enumerate(options[n], 1)) or "  (ninguna)"))
        data = llm.ask_json(f"{CHOOSE_PROMPT}\n\n{when}\n\n" + "\n\n".join(blocks), CHOOSE_SCHEMA, "elegir películas")
        for p in data["picks"]:
            n = p["movie"] - 1
            if start <= n < min(start + size, len(items)) and 0 <= p["choice"] <= len(options[n]):
                picks[n] = (options[n][p["choice"] - 1][1] if p["choice"] else None, p["sure"] == "si", p["search"] or "")
    return picks


def clear(item: dict, options: list[tuple[float, dict]]) -> bool:
    """Whether the best candidate has the title that was said and no other comes close."""
    (score, film), heard = options[0], item.get("title_mentioned") or ""
    same = max(likeness(heard, film.get(k) or "") for k in ("title", "original_title"))
    return same >= .9 and (len(options) < 2 or score - options[1][0] >= .1)


def match(items: list[dict], tmdb: Tmdb, progress=no_progress, llm: Llm | None = None, day: str = "") -> list[tuple[dict | None, bool]]:
    """The TMDB movie of each item (None if there isn't one that fits) and whether we are sure."""
    known = date.fromisoformat(day) if day else None
    today = known or date.today()
    try:
        releases = tmdb.releases(today)
    except (OSError, ValueError) as e:  # they only help with misheard titles
        print(f"releases: {type(e).__name__}: {e}", file=sys.stderr)
        releases = []
    cache: dict[tuple, list] = {}

    def search(title, year):
        key = (title.casefold(), year)
        if key not in cache:
            cache[key] = tmdb.search(title, year)
        return cache[key]

    options = []
    with ThreadPoolExecutor(6) as pool:
        for found in pool.map(lambda it: candidates(it, search, releases, today), items):
            options.append(found)
            progress(f"Buscando en TMDB/IMDb… {len(options)}/{len(items)}", "tmdb", len(options) / len(items) / 3, movies=len(items))
    best = [(o[0][1], clear(it, o)) if o and o[0][0] >= .7 else (None, False) for it, o in zip(items, options)]
    if not llm or not items:
        return best
    when = f"Fecha del episodio: {day}" if day else f"No sabemos la fecha del episodio; hoy es {today}"
    progress("Eligiendo la película correcta…", "tmdb", 1 / 3, movies=len(items))
    try:
        picks = choose(items, options, llm, when)
        # A second chance for those without a good candidate, searching for what the model thinks they are.
        again = [n for n, (film, _, title) in picks.items() if not film and title]
        if again:
            retry = [items[n] | {"title_original": picks[n][2], "year": None} for n in again]
            more = [candidates(it, search, releases, today) for it in retry]
            for k, pick in choose(retry, more, llm, when).items():
                if pick[0]:
                    picks[again[k]] = pick
    except Exception as e:  # the best scored ones are still a good answer
        print(f"choose: {type(e).__name__}: {e}", file=sys.stderr)
        return best
    return [picks[n][:2] if n in picks else best[n] for n in range(len(items))]


def resolve(items: list[dict], tmdb: Tmdb, progress=no_progress, llm: Llm | None = None, day: str = "") -> list[Movie]:
    movies: list[Movie] = []
    seen: dict[int, dict] = {}  # tmdb id -> item, so two names for one movie end up together
    by_id: dict[int, Movie] = {}

    def add_opinion(movie: Movie, it: dict):
        movie.order = movie.order or n
        movie.mentions = it.get("mentions") or []
        movie.opinions = it.get("opinions") or []
        movie.sentiment = overall(movie.opinions)

    for n, (it, (hit, sure)) in enumerate(zip(items, match(items, tmdb, progress, llm, day)), 1):
        progress(f"Completando las fichas… {n}/{len(items)}", "tmdb", (1 + 2 * (n - 1) / len(items)) / 3, movies=len(items))
        mentioned = it.get("title_mentioned") or ""
        if not hit:
            # What was said, not the model's guess: that one has just been ruled out.
            movies.append(Movie(title=mentioned or it.get("title_original") or "", mentioned_as=mentioned,
                                context=it.get("context") or "", matched=False))
            add_opinion(movies[-1], it)
            continue
        if hit["id"] in seen:
            merge_mentions(seen[hit["id"]], it)
            add_opinion(by_id[hit["id"]], seen[hit["id"]])
            by_id[hit["id"]].unsure &= not sure
            continue
        it.setdefault("mentions", [])
        seen[hit["id"]] = it
        movies.append(movie_from_tmdb(tmdb.details(hit["id"]), mentioned, it.get("context") or ""))
        movies[-1].unsure = not sure
        by_id[hit["id"]] = movies[-1]
        add_opinion(movies[-1], it)
    return sorted(movies, key=lambda m: (not m.matched, m.title.casefold()))


# ----------------------------------------------------------------- output
def write_outputs(movies: list[Movie], out: Path, name: str):
    ok = [m for m in movies if m.matched]
    bad = [m for m in movies if not m.matched]

    md = [f"# Películas de «{name}»", "", f"{len(ok)} películas encontradas.", "",
          "| # | Película | Año | Dirección | Géneros | IMDb | Letterboxd | Mencionada como |",
          "|---|---|---|---|---|---|---|---|"]
    for i, m in enumerate(ok, 1):
        title = m.title if m.title == m.original_title or not m.original_title else f"{m.title} ({m.original_title})"
        imdb = f"[{m.imdb_id}]({m.imdb_url})" if m.imdb_id else "—"
        lb = f"[ver]({m.letterboxd_url})" if m.imdb_id else "—"
        md.append(f"| {i} | **{title}** | {m.year or ''} | {', '.join(m.directors)} | {', '.join(m.genres)} "
                  f"| {imdb} | {lb} | {m.mentioned_as} |")
    if bad:
        md += ["", "## Sin identificar (revisar a mano)", ""]
        md += [f"- {m.mentioned_as or m.title} — _{m.context}_" for m in bad]
    (out / "movies.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Letterboxd importer reads imdbID / tmdbID / Title / Year columns.
    with (out / "movies.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Title", "Year", "imdbID", "tmdbID"])
        for m in ok:
            w.writerow([m.title, m.year or "", m.imdb_id or "", m.tmdb_id or ""])

    (out / "movies.json").write_text(json.dumps([m.to_dict() for m in movies], ensure_ascii=False, indent=2),
                                     encoding="utf-8")


def run_pipeline(source: Path, out: Path, model: str = "large-v3-turbo", progress=no_progress,
                 cache: Path | None = None,
                 llm: Llm | None = None, tmdb_key: str | None = None,
                 warn=lambda msg: print(msg, file=sys.stderr), day: str = "", grouping: str = "") -> list[Movie]:
    """audio (.mp3/.m4a/...) or transcript (.txt) -> files in `out`. Returns the movies.
    `cache`: where the slow audio steps are kept (default: `out`).
    `llm` and the TMDB key default to the environment. `day`: when the episode came out, yyyy-mm-dd: it tells new
    movies from old ones with the same name. `grouping`: how to group the movies, in the user's words."""
    llm = llm or Llm()
    out.mkdir(parents=True, exist_ok=True)
    if source.suffix == ".txt":
        transcript = source.read_text(encoding="utf-8")
    else:
        transcript = listen(source, model, cache or out, progress, warn)
        progress("Averiguando quién es cada voz…", "names")
        try:
            transcript = name_voices(transcript, llm)
        except Exception as e:  # "Voz 1" is still right, and can be renamed in the page
            print(f"name_voices: {type(e).__name__}: {e}", file=sys.stderr)
            warn("No se pudo averiguar el nombre de cada voz.")
    (out / "transcript.txt").write_text(transcript, encoding="utf-8")
    items = extract_movies(transcript, progress, llm, day)
    movies = resolve(items, Tmdb(tmdb_key or os.environ["TMDB_API_KEY"]), progress, llm, day)
    progress("Buscando relaciones entre las películas…", "relate", movies=len(movies))
    with ThreadPoolExecutor(1) as pool:
        asked = pool.submit(group_movies, [m.to_dict() for m in movies], grouping, transcript, llm) if grouping and movies else None
        try:
            relate_movies(movies, transcript, llm)
        except Exception as e:  # the movies are the paid-for result: don't lose them over the map
            print(f"relate_movies: {type(e).__name__}: {e}", file=sys.stderr)
            warn("No se pudieron analizar los temas en común; el mapa solo muestra las personas que comparten.")
        if asked:
            try:
                answer = asked.result()
                add_groups(movies, answer["groups"])
                if not answer["groups"]:
                    warn(f"No se armaron los grupos que pediste. {answer['note']}".strip())
            except Exception as e:
                print(f"group_movies: {type(e).__name__}: {e}", file=sys.stderr)
                warn("No se pudieron armar los grupos que pediste. Puedes volver a pedirlos con «Agrupar con IA».")
    write_outputs(movies, out, source.stem)
    return movies


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", type=Path, help="audio file: .mp3, .m4a, .wav… (or a .txt transcript to skip transcription)")
    ap.add_argument("-o", "--out", type=Path, help="output dir (default: ./out/<file name>)")
    ap.add_argument("--model", default="large-v3-turbo", help="faster-whisper model: small, medium, large-v3-turbo, large-v3 (default large-v3-turbo)")
    ap.add_argument("--date", default="", help="when the episode came out, yyyy-mm-dd: helps to pick the right movie")
    ap.add_argument("--llm", default=EXTRACT_MODEL, help=f"{', '.join(LLMS)} (default {EXTRACT_MODEL})")
    args = ap.parse_args()

    llm = Llm(args.llm)
    for var in (llm.key_env, "TMDB_API_KEY"):
        if not os.environ.get(var):
            sys.exit(f"Missing env var {var}")

    out = args.out or Path("out") / args.audio.stem
    run_pipeline(args.audio, out, args.model, lambda m, *_, **__: print(f"\r{m:60}", end="", file=sys.stderr),
                 llm=llm, day=args.date)
    print(f"\nDone: {out}/movies.md, movies.csv, movies.json", file=sys.stderr)
    if llm.cost is not None:
        print(f"{llm.info['name']} cost: ${llm.cost:.3f}", file=sys.stderr)


if __name__ == "__main__":
    main()

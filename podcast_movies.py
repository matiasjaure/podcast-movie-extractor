#!/usr/bin/env python3
"""Spanish podcast (.mp3/.m4a) -> transcript -> movies mentioned -> IMDb/Letterboxd lists.

Pipeline:
  1. Transcribe with faster-whisper (local, language forced to Spanish).
  2. Ask Claude to extract every film mentioned (Spanish or English titles).
  3. Resolve each one on TMDB (gives the IMDb id) and write:
       movies.md   nicely formatted list with IMDb + Letterboxd links
       movies.csv  Letterboxd import file (letterboxd.com/list/new -> Import)
       movies.json raw data, including titles that could not be matched

Env vars: ANTHROPIC_API_KEY, TMDB_API_KEY (v3 key or v4 read token).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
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
CHUNK_CHARS = 30_000

EXTRACT_PROMPT = """Este es un fragmento de la transcripción automática de un podcast en español.
Extrae TODAS las películas que se mencionan (no series, a menos que se hable de una miniserie
estrenada como película). Los títulos pueden estar en español o en inglés, y la transcripción
puede tener errores fonéticos: corrígelos si estás razonablemente seguro de la película.

Para cada película:
- title_original: título original (normalmente inglés) o null si no lo sabes.
- title_mentioned: como se dijo en el podcast.
- year: año de estreno o null.
- context: una o dos frases (<=300 caracteres) que expliquen a cuento de qué se nombra y qué se dice de ella.
- quotes: de 1 a 3 pasajes donde se nombra o se opina de ella, de 10 a 60 palabras cada uno. Cópialos
  LITERALMENTE de la transcripción, con sus errores y sin las marcas de tiempo [h:mm:ss].
- sentiment: qué opinan de la película quienes hablan, de -1 (la detestan) a 1 (les encanta); 0 si la
  opinión es mixta o tibia. Usa null si solo se nombra y nadie opina: no deduzcas la opinión de la
  fama de la película ni de que su argumento sea triste u oscuro.
- sentiment_reason: qué se dice que justifica ese valor (<=160 caracteres), o "" si sentiment es null.

Si no hay películas, devuelve la lista vacía."""

RELATE_PROMPT = """Abajo tienes la transcripción de un podcast y la lista numerada de las películas que se nombran.
Arma el mapa conceptual que las conecta.

- themes: temas o ideas que comparten dos o más películas de la lista (por ejemplo «duelo y memoria»,
  «robots con conciencia»). Nombre concreto de 1 a 4 palabras, en minúsculas; no uses géneros («drama»)
  ni vaguedades («cine de autor»). «why» explica en una frase (<=160 caracteres) cómo lo trata el grupo.
  Como máximo 8 temas, los más reveladores.
- links: relaciones directas entre dos películas. «kind» es:
  «podcast» si en el podcast las comparan o las conectan explícitamente;
  «influence» si una influyó en la otra, es su remake o le hace homenaje;
  «saga» si son de la misma saga o universo.
  «why» lo explica en una frase (<=160 caracteres).

Incluye solo relaciones de las que estés seguro. No menciones director, guionista o actores en común:
eso ya se calcula aparte. Si no hay relaciones, devuelve listas vacías."""


def _schema(**props) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def _array(items: dict) -> dict:
    return {"type": "array", "items": items}


STR, INT, NUM = {"type": "string"}, {"type": "integer"}, {"type": "number"}


def _nullable(t: dict) -> dict:
    return {"anyOf": [t, {"type": "null"}]}


EXTRACT_SCHEMA = _schema(movies=_array(_schema(
    title_original=_nullable(STR), title_mentioned=STR, year=_nullable(INT), context=STR,
    quotes=_array(STR), sentiment=_nullable(NUM), sentiment_reason=STR)))
LINK_KINDS = ("podcast", "influence", "saga")
RELATE_SCHEMA = _schema(
    themes=_array(_schema(name=STR, movies=_array(INT), why=STR)),
    links=_array(_schema(a=INT, b=INT, kind={"type": "string", "enum": list(LINK_KINDS)}, why=STR)))


# ----------------------------------------------------------------- transcription
_models: dict = {}


def timestamp(seconds: float) -> str:
    m, sec = divmod(int(seconds), 60)
    return f"{m // 60}:{m % 60:02}:{sec:02}"


def transcribe(audio: Path, model_size: str, progress=lambda msg: None) -> str:
    from faster_whisper import WhisperModel

    if model_size not in _models:
        progress(f"Cargando modelo {model_size}…")
        _models[model_size] = WhisperModel(model_size, compute_type="auto")
    model = _models[model_size]
    segments, info = model.transcribe(str(audio), language="es", vad_filter=True)
    total = info.duration or 1
    lines = []
    for seg in segments:
        lines.append(f"[{timestamp(seg.start)}] {seg.text.strip()}")
        progress(f"Transcribiendo… {min(seg.end / total, 1):.0%}")
    return "\n".join(lines)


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


def ask_json(client, prompt: str, schema: dict, what: str) -> dict:
    """One Claude call whose answer is guaranteed to follow `schema`."""
    # Thinking is on by default and shares max_tokens with the answer, so leave plenty of room.
    msg = client.messages.create(
        model=EXTRACT_MODEL,
        max_tokens=16000,
        output_config={"format": {"type": "json_schema", "schema": schema}},
        messages=[{"role": "user", "content": prompt}],
    )
    if msg.stop_reason == "max_tokens":
        raise RuntimeError(f"La respuesta del modelo se cortó ({what})")
    if msg.stop_reason == "refusal":
        raise RuntimeError(f"El modelo rechazó la petición ({what})")
    if msg.stop_reason != "end_turn":
        raise RuntimeError(f"El modelo no dio una respuesta válida: {msg.stop_reason} ({what})")
    return json.loads("".join(b.text for b in msg.content if b.type == "text"))


STAMP = re.compile(r"^\[(\d+:\d\d:\d\d)\]\s*")


class QuoteFinder:
    """Finds the model's quotes in the transcript, so what we show is what was really said
    (and when), never a paraphrase."""

    ANCHOR = 5  # consecutive words that must match

    def __init__(self, transcript: str):
        self.words: list[str] = []
        self.times: list[str] = []
        for line in transcript.splitlines():
            m = STAMP.match(line)
            for w in (line[m.end():] if m else line).split():
                self.words.append(w)
                self.times.append(m.group(1) if m else "")
        self.keys = [self.key(w) for w in self.words]
        self.index: dict[tuple, int] = {}
        for i in range(len(self.keys) - self.ANCHOR + 1):
            self.index.setdefault(tuple(self.keys[i:i + self.ANCHOR]), i)

    @staticmethod
    def key(word: str) -> str:
        return re.sub(r"\W", "", word.casefold())

    def find(self, quote: str) -> dict | None:
        q = [self.key(w) for w in quote.split()]
        for i in range(len(q) - self.ANCHOR + 1):
            pos = self.index.get(tuple(q[i:i + self.ANCHOR]))
            if pos is not None:
                start, end = max(pos - i, 0), min(pos - i + len(q), len(self.words))
                return {"time": self.times[start], "quote": " ".join(self.words[start:end])}
        return None


MAX_MENTIONS = 6


def merge_mentions(a: dict, b: dict) -> None:
    """Fold a second appearance of the same movie into the first one."""
    seen = {m["quote"] for m in a["mentions"]}
    a["mentions"] = (a["mentions"] + [m for m in b["mentions"] if m["quote"] not in seen])[:MAX_MENTIONS]
    sa, sb = a.get("sentiment"), b.get("sentiment")
    if sb is None:
        return
    if sa is None or abs(sb) > abs(sa):
        a["sentiment_reason"] = b.get("sentiment_reason") or ""
    a["sentiment"] = sb if sa is None else round((sa + sb) / 2, 2)


def extract_movies(transcript: str, progress=lambda msg: None, api_key: str | None = None) -> list[dict]:
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)  # None -> ANTHROPIC_API_KEY
    found: dict[str, dict] = {}
    parts = list(chunks(transcript))
    for i, part in enumerate(parts, 1):
        progress(f"Buscando películas en el texto… {i}/{len(parts)}")
        data = ask_json(client, f"{EXTRACT_PROMPT}\n\n<transcripcion>\n{part}\n</transcripcion>",
                        EXTRACT_SCHEMA, f"fragmento {i}/{len(parts)}")
        finder = QuoteFinder(part)
        for item in data["movies"]:
            name = item.get("title_original") or item.get("title_mentioned")
            if not name:
                continue
            quotes = [q for q in map(finder.find, item.pop("quotes", [])) if q]
            item["mentions"] = list({q["quote"]: q for q in quotes}.values())
            if item.get("sentiment") is not None:
                item["sentiment"] = max(-1, min(1, item["sentiment"]))
            key = name.casefold().strip()
            if key in found:
                merge_mentions(found[key], item)
            else:
                found[key] = item
    return list(found.values())


def relate_movies(movies: list["Movie"], transcript: str, api_key: str | None = None) -> None:
    """Fills `themes` and `relations` of the matched movies. Shared people are not stored:
    the page derives them from the credits, so they also work on old and merged lists."""
    import anthropic

    ok = [m for m in movies if m.matched]
    if len(ok) < 2:
        return
    listing = "\n".join(f"{i}. {m.title} ({m.original_title}, {m.year}) — {', '.join(m.directors)}. {m.context}"
                        for i, m in enumerate(ok, 1))
    data = ask_json(anthropic.Anthropic(api_key=api_key),
                    f"{RELATE_PROMPT}\n\n<peliculas>\n{listing}\n</peliculas>\n\n"
                    f"<transcripcion>\n{transcript}\n</transcripcion>", RELATE_SCHEMA, "relaciones")
    valid = range(1, len(ok) + 1)
    for t in data["themes"]:
        members = sorted({n for n in t["movies"] if n in valid})
        if len(members) > 1 and t["name"].strip():
            for n in members:
                ok[n - 1].themes.append({"name": t["name"].strip(), "why": t["why"]})
    seen = set()
    for link in data["links"]:
        pair = frozenset((link["a"], link["b"]))
        if len(pair) == 2 and all(n in valid for n in pair) and (pair, link["kind"]) not in seen:
            seen.add((pair, link["kind"]))
            ok[link["a"] - 1].relations.append(
                {"to": ok[link["b"] - 1].tmdb_id, "kind": link["kind"], "why": link["why"]})


def check_anthropic_key(api_key: str | None = None) -> None:
    """Free request that fails fast (401/403/404) if the key can't use EXTRACT_MODEL."""
    import anthropic

    anthropic.Anthropic(api_key=api_key, max_retries=0, timeout=15).models.retrieve(EXTRACT_MODEL)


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
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=20) as r:
            return json.load(r)

    def search(self, title: str, year: int | None):
        for lang in ("es-ES", "en-US"):
            params = {"query": title, "language": lang, "include_adult": "false"}
            if year:
                params["year"] = year
            results = self.get("/search/movie", **params).get("results", [])
            if not results and year:  # year guess from the model may be off
                params.pop("year")
                results = self.get("/search/movie", **params).get("results", [])
            if results:
                return results[0]
        return None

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
    mentions: list[dict] = field(default_factory=list)  # {time: "h:mm:ss" or "", quote}
    sentiment: float | None = None  # -1..1; None = named without an opinion
    sentiment_reason: str = ""
    themes: list[dict] = field(default_factory=list)  # {name, why}
    relations: list[dict] = field(default_factory=list)  # {to: tmdb_id, kind: LINK_KINDS, why}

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


def resolve(items: list[dict], tmdb: Tmdb, progress=lambda msg: None) -> list[Movie]:
    movies: list[Movie] = []
    seen: dict[int, dict] = {}  # tmdb id -> item, so two names for one movie end up together
    by_id: dict[int, Movie] = {}

    def add_opinion(movie: Movie, it: dict):
        movie.mentions = it.get("mentions") or []
        movie.sentiment = it.get("sentiment")
        movie.sentiment_reason = it.get("sentiment_reason") or ""

    for n, it in enumerate(items, 1):
        progress(f"Buscando en TMDB/IMDb… {n}/{len(items)}")
        mentioned = it.get("title_mentioned") or ""
        year = it.get("year") if isinstance(it.get("year"), int) else None
        hit = None
        for cand in (it.get("title_original"), mentioned):
            if cand and (hit := tmdb.search(cand, year)):
                break
        if not hit:
            movies.append(Movie(title=it.get("title_original") or mentioned, year=year,
                                mentioned_as=mentioned, context=it.get("context") or "", matched=False))
            add_opinion(movies[-1], it)
            continue
        if hit["id"] in seen:
            merge_mentions(seen[hit["id"]], it)
            add_opinion(by_id[hit["id"]], seen[hit["id"]])
            continue
        it.setdefault("mentions", [])
        seen[hit["id"]] = it
        movies.append(movie_from_tmdb(tmdb.details(hit["id"]), mentioned, it.get("context") or ""))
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


def run_pipeline(source: Path, out: Path, model: str = "medium", progress=lambda msg: None,
                 anthropic_key: str | None = None, tmdb_key: str | None = None,
                 warn=lambda msg: print(msg, file=sys.stderr)) -> list[Movie]:
    """audio (.mp3/.m4a/...) or transcript (.txt) -> files in `out`. Returns the movies.
    Keys default to ANTHROPIC_API_KEY / TMDB_API_KEY from the environment."""
    out.mkdir(parents=True, exist_ok=True)
    tpath = out / "transcript.txt"
    if source.suffix == ".txt":
        transcript = source.read_text(encoding="utf-8")
    elif tpath.exists():
        progress("Reusando transcripción anterior…")
        transcript = tpath.read_text(encoding="utf-8")
    else:
        transcript = transcribe(source, model, progress)
        tpath.write_text(transcript, encoding="utf-8")
    items = extract_movies(transcript, progress, anthropic_key)
    movies = resolve(items, Tmdb(tmdb_key or os.environ["TMDB_API_KEY"]), progress)
    progress("Buscando relaciones entre las películas…")
    try:
        relate_movies(movies, transcript, anthropic_key)
    except Exception as e:  # the movies are the paid-for result: don't lose them over the map
        print(f"relate_movies: {type(e).__name__}: {e}", file=sys.stderr)
        warn("No se pudieron analizar los temas en común; el mapa solo muestra las personas que comparten.")
    write_outputs(movies, out, source.stem)
    return movies


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", type=Path, help="audio file: .mp3, .m4a, .wav… (or a .txt transcript to skip transcription)")
    ap.add_argument("-o", "--out", type=Path, help="output dir (default: ./out/<file name>)")
    ap.add_argument("--model", default="medium", help="faster-whisper model: small, medium, large-v3 (default medium)")
    args = ap.parse_args()

    for var in ("ANTHROPIC_API_KEY", "TMDB_API_KEY"):
        if not os.environ.get(var):
            sys.exit(f"Missing env var {var}")

    out = args.out or Path("out") / args.audio.stem
    run_pipeline(args.audio, out, args.model, lambda m: print(f"\r{m:60}", end="", file=sys.stderr))
    print(f"\nDone: {out}/movies.md, movies.csv, movies.json", file=sys.stderr)


if __name__ == "__main__":
    main()

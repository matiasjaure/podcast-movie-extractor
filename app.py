#!/usr/bin/env python3
"""Web UI for podcast_movies.

Local:      python app.py   -> http://127.0.0.1:5000
Production: gunicorn -w 1 --threads 8 -t 0 -b 0.0.0.0:$PORT app:app   (see Dockerfile)
"""
from __future__ import annotations

import hashlib
import hmac
import html
import json
import shutil
import urllib.error
from contextlib import contextmanager
import os
import re
import secrets
import sqlite3
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.utils import secure_filename

import podcast_import as pi
from job_progress import STAGES, TEXT_ONLY, Progress
import podcast_movies as pm

HERE = Path(__file__).parent
ROOT = HERE / "out"
DATA_DIR = Path(os.environ.get("DATA_DIR", HERE / "data"))
AUDIO_EXT = {".mp3", ".m4a", ".wav", ".ogg", ".opus", ".flac", ".aac", ".webm", ".mp4", ".txt"}
MODELS = {"tiny", "base", "small", "medium", "large-v3-turbo", "large-v3", *([pm.CLOUD] if pm.CLOUD_URL else [])}
DEFAULT_MODEL = pm.CLOUD if pm.CLOUD_URL else pm.LOCAL_MODEL

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_UPLOAD_MB", 300)) * 1024 * 1024
MAX_IMPORT_MB = int(os.environ.get("MAX_IMPORT_MB", 300))  # episodes the server downloads itself
jobs: dict[str, dict] = {}
run_lock = threading.Lock()  # one pipeline at a time: Whisper is CPU/RAM heavy


TRANSCRIPTS = ROOT / "transcripts"  # cache: retrying the same audio skips Whisper
IMPORTS = ROOT / "imports"  # one folder per episode from a link: its audio and cached transcript
KEEP_IMPORTS = 10  # older ones are deleted, so the disk doesn't fill up


def friendly_error(e: Exception) -> str:
    import anthropic

    if isinstance(e, pi.PodcastError):
        return str(e)
    if isinstance(e, anthropic.AuthenticationError):
        return ("Anthropic rechazó la clave (401). Usa una API key de console.anthropic.com → API Keys "
                "(empieza por «sk-ant-api»), sin espacios.")
    if isinstance(e, anthropic.NotFoundError):
        return "La clave de Anthropic no tiene acceso a ese modelo (404)."
    if isinstance(e, anthropic.APIConnectionError):
        return "No se pudo conectar con Anthropic. Inténtalo de nuevo."
    if isinstance(e, anthropic.PermissionDeniedError):
        return "La clave de Anthropic no tiene permiso para usar este modelo (403)."
    if isinstance(e, anthropic.APIStatusError):
        return f"Error de Anthropic ({e.status_code}): {e.message}"
    if isinstance(e, pm.ApiError):
        provider = pm.PROVIDERS[e.provider]
        name = provider["name"]
        if e.status in (401, 403) or (e.status == 400 and "API key" in str(e)):
            return f"{name} rechazó la clave ({e.status}). Consíguela en {provider['key_url']}. {e}"
        if e.status == 402:
            return f"{name}: se acabó el saldo de tu cuenta (402)."
        if e.status == 429:
            return f"{name}: se alcanzó el límite de uso o se acabó el saldo (429). {e}"
        return f"Error de {name} ({e.status}): {e}"
    if isinstance(e, urllib.error.HTTPError) and "themoviedb" in (e.url or ""):
        if e.code == 401:
            return ("TMDB rechazó la clave (401). Usa la «API Key» o el «API Read Access Token» "
                    "de themoviedb.org → Ajustes → API.")
        return f"Error de TMDB ({e.code})."
    return f"{type(e).__name__}: {e}"


def imported_audio(audio_url: str, folder: Path, progress) -> Path:
    """The episode's audio, downloaded once. It is kept next to its cached transcript because hosts
    insert different ads in each download, which would shift the times. Call with run_lock held."""
    audio = folder / "audio"
    if audio.exists():
        os.utime(folder)
        return audio
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    others = sorted((d for d in IMPORTS.iterdir() if d != folder), key=lambda d: d.stat().st_mtime)
    for old in others[:max(0, len(others) - KEEP_IMPORTS + 1)]:
        shutil.rmtree(old, ignore_errors=True)
    partial = folder / "partial"
    try:
        pi.download(audio_url, partial, MAX_IMPORT_MB, progress)
        partial.rename(audio)
    finally:
        partial.unlink(missing_ok=True)
    return audio


def worker(job_id: str, source: Path, model: str, keys: dict, names: list[str], cache: Path,
           about: dict, audio_url: str | None = None, grouping: str = ""):
    job = jobs[job_id]
    out = ROOT / job_id
    llm, tracker = keys["llm"], job["progress"]

    def progress(message, stage=None, done=None, **facts):
        job.update(status=message)
        tracker(message, stage, done, **facts)

    try:
        if run_lock.locked():
            job.update(status="En cola, esperando a que termine otro audio…")
        with run_lock:
            tracker.start()
            if audio_url:
                source.symlink_to(imported_audio(audio_url, cache, progress).resolve())
            started, reused = time.monotonic(), (cache / f"words-{model}.json").exists()
            movies = pm.run_pipeline(source, out, model, progress,
                                     warn=lambda m: job.update(warning=f"{job.get('warning', '')} {m}".strip()),
                                     names=names, cache=cache, day=about["episode_date"], grouping=grouping, **keys)
            seconds = round(time.monotonic() - started)
        movies = [m.to_dict() for m in movies]
        transcript = (out / "transcript.txt").read_text(encoding="utf-8")
        is_text = source.suffix == ".txt"
        config = {"source": "text" if is_text else "link" if audio_url else "file",
                  "whisper_model": "" if is_text else tracker.whisper, "llm": llm.model, "llm_name": llm.info["name"], "cost": llm.cost,
                  "speakers": pm.clean_names(names), "minutes": spoken_minutes(transcript),
                  "seconds": seconds, "reused": reused, "grouping": grouping, "version": pm.PROMPTS_VERSION}
        save_analysis(job_id, about, config, movies, transcript, job.get("warning", ""))
        tracker.finish()
        job.update(state="done", status="Listo", cost=llm.cost, llm=llm.info["name"], movies=movies)
    except Exception as e:  # surface any failure in the UI
        job.update(state="error", status=friendly_error(e), cost=llm.cost, llm=llm.info["name"])


def check_keys(provider: str, llm_key: str | None, tmdb_key: str | None) -> str | None:
    """Catch keys pasted into the wrong field before spending a transcription on them."""
    if provider == "anthropic" and llm_key and not llm_key.startswith("sk-ant-"):
        hint = " Parece un token de TMDB: ¿están las claves cambiadas?" if llm_key.startswith("eyJ") else ""
        return "La clave de Anthropic debe empezar por «sk-ant-»." + hint
    if provider != "anthropic" and llm_key and llm_key.startswith("sk-ant-"):
        return f"Esa clave es de Anthropic, pero elegiste {pm.PROVIDERS[provider]['name']}."
    if tmdb_key and tmdb_key.startswith("sk-"):
        return "En el campo de TMDB hay una clave de IA: ¿están las claves cambiadas?"
    return None


def pick_llm(model: str | None, key: str | None) -> pm.Llm | None:
    model = model or pm.EXTRACT_MODEL
    return pm.Llm(model, key) if model in pm.LLMS or model == pm.EXTRACT_MODEL else None


def form_keys() -> tuple[dict, str | None]:
    """The chosen LLM and the TMDB key, plus a validation error. Keys typed in the form are for
    this request only (never written to os.environ). They are checked against both APIs so a bad
    one fails in seconds instead of after a long transcription."""
    llm_key, tmdb_key = (request.form.get(k, "").strip() or None for k in ("llm_api_key", "tmdb_api_key"))
    llm = pick_llm(request.form.get("llm"), llm_key)
    if not llm:
        return {}, "Ese modelo de IA no está disponible"
    keys = {"llm": llm, "tmdb_key": tmdb_key or os.environ.get("TMDB_API_KEY")}
    if not llm.key:
        return keys, f"Falta la clave de {pm.PROVIDERS[llm.provider]['name']}"
    if not keys["tmdb_key"]:
        return keys, "Falta la clave de TMDB"
    if err := check_keys(llm.provider, llm_key, tmdb_key):
        return keys, err
    try:
        llm.check()
        pm.check_tmdb_key(keys["tmdb_key"])
    except Exception as e:
        return keys, friendly_error(e)
    return keys, None


@app.post("/api/check-keys")
def check_keys_route():
    _, err = form_keys()
    return (jsonify(error=err), 400) if err else jsonify(ok=True)


def tmdb_route(ask):
    """Answers with ask(tmdb, body). The key comes from the body when the server has none."""
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(error="JSON inválido"), 400
    key = str(body.get("tmdb_api_key") or "").strip() or os.environ.get("TMDB_API_KEY")
    if not key:
        return jsonify(error="Falta la clave de TMDB"), 400
    try:
        return jsonify(ask(pm.Tmdb(key), body))
    except urllib.error.HTTPError as e:
        return jsonify(error=friendly_error(e)), 400
    except (OSError, ValueError) as e:
        print(f"tmdb: {type(e).__name__}: {e}", file=sys.stderr)
        return jsonify(error="No se pudo consultar TMDB. Inténtalo de nuevo."), 502


@app.post("/api/tmdb/search")
def tmdb_search():
    def ask(tmdb, body):
        query = str(body.get("query") or "").strip()[:200]
        return {"results": tmdb.lookup(query) if query else []}
    return tmdb_route(ask)


@app.post("/api/tmdb/movie")
def tmdb_movie():
    return tmdb_route(lambda tmdb, body: pm.movie_from_tmdb(tmdb.details(int(body.get("tmdb_id") or 0))).to_dict())


@app.post("/api/group")
def group():
    """Groups the movies of a list or an analysis as asked. It changes nothing: the page shows the answer first."""
    body = request.get_json(silent=True)
    movies = body.get("movies") if isinstance(body, dict) else None
    if not isinstance(movies, list) or not 0 < len(movies) <= MAX_MOVIES or not all(isinstance(m, dict) for m in movies):
        return jsonify(error="JSON inválido"), 400
    asked = str(body.get("request") or "").strip()[:pm.MAX_REQUEST]
    if not asked:
        return jsonify(error="Escribe cómo quieres agruparlas"), 400
    key = str(body.get("llm_api_key") or "").strip() or None
    llm = pick_llm(str(body.get("llm") or ""), key)
    if not llm:
        return jsonify(error="Ese modelo de IA no está disponible"), 400
    if not llm.key:
        return jsonify(error=f"Falta la clave de {pm.PROVIDERS[llm.provider]['name']}"), 400
    if err := check_keys(llm.provider, key, None):
        return jsonify(error=err), 400
    try:
        return jsonify(pm.group_movies(movies, asked, str(body.get("transcript") or ""), llm) | {"cost": llm.cost})
    except Exception as e:
        print(f"group: {type(e).__name__}: {e}", file=sys.stderr)
        return jsonify(error=friendly_error(e), cost=llm.cost), 502


@app.post("/api/episodes")
def find_episodes():
    body = request.get_json(silent=True)
    link = body.get("url") if isinstance(body, dict) else None
    if not isinstance(link, str) or not link.strip():
        return jsonify(error="Pega un enlace primero"), 400
    try:
        return jsonify(pi.find_episodes(link))
    except pi.PodcastError as e:
        return jsonify(error=str(e)), 400


def form_text(key: str) -> str:
    return " ".join(request.form.get(key, "").split())[:MAX_NAME]


def start_job(name: str, source: Path, keys: dict, cache: Path, audio_url: str | None = None):
    job_id = source.parent.name
    model = request.form.get("model") if request.form.get("model") in MODELS else DEFAULT_MODEL
    names = request.form.get("speakers", "").split(",")
    date = request.form.get("episode_date", "")
    edit_key = secrets.token_hex(16)  # only this browser gets it: the site has no login
    about = {"podcast": form_text("podcast"), "episode": form_text("episode_name") or name,
             "episode_date": date if re.fullmatch(r"\d{4}-\d\d-\d\d", date) else "",
             "analyzed_by": form_text("analyzed_by"), "edit_hash": hash_key(edit_key)}
    stages = TEXT_ONLY if source.suffix == ".txt" else [s for s in STAGES if audio_url or s != "download"]
    minutes = request.form.get("minutes", 0, type=float)  # as far as the page knows; 0 = unknown
    jobs[job_id] = {"state": "running", "status": "Empezando…", "name": about["episode"], "llm": keys["llm"].info["name"],
                    "progress": Progress(stages, model, minutes * 60 if 0 < minutes < 6000 else 0),
                    "spent": lambda: keys["llm"].cost}
    grouping = request.form.get("grouping", "").strip()[:pm.MAX_REQUEST]
    threading.Thread(target=worker, args=(job_id, source, model, keys, names, cache, about, audio_url, grouping), daemon=True).start()
    return jsonify(id=job_id, edit_key=edit_key)


def new_job_dir() -> Path:
    dest = ROOT / uuid.uuid4().hex
    dest.mkdir(parents=True)
    return dest


def create_import_job(audio_url: str):
    try:
        pi.check_scheme(audio_url)
    except pi.PodcastError as e:
        return jsonify(error=str(e)), 400
    keys, err = form_keys()
    if err:
        return jsonify(error=err), 400
    name = form_text("episode_name") or "Episodio"
    digest = hashlib.sha256(audio_url.encode()).hexdigest()[:32]
    source = new_job_dir() / f"{secure_filename(name)[:80] or 'episodio'}.mp3"  # decoder ignores the extension
    return start_job(name, source, keys, IMPORTS / digest, audio_url)


@app.post("/api/jobs")
def create_job():
    if audio_url := request.form.get("episode_url", "").strip():
        return create_import_job(audio_url)
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify(error="Falta el archivo"), 400
    name = secure_filename(f.filename) or "episodio.mp3"
    if Path(name).suffix.lower() not in AUDIO_EXT:
        return jsonify(error="Formato no soportado. Sube un .mp3, .m4a, .wav… o un .txt"), 400
    keys, err = form_keys()
    if err:
        return jsonify(error=err), 400
    source = new_job_dir() / name
    f.save(source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:32]
    return start_job(Path(name).stem, source, keys, TRANSCRIPTS / digest)


@app.get("/api/jobs/<job_id>")
def job_status(job_id):
    job = jobs.get(job_id)
    if not job:  # jobs live in memory: the server restarted
        return jsonify(state="error", lost=True, status="Se perdió el contacto con el proceso porque el servidor se reinició. Si había una versión nueva, puede que aparezca en Episodios al terminar; si no, vuelve a empezarlo.")
    ids = list(jobs)
    ahead = sum(jobs[i]["state"] == "running" for i in ids[:ids.index(job_id)])
    return jsonify({k: v for k, v in job.items() if k not in ("progress", "spent")}
                   | {"cost": job["spent"](), "progress": job["progress"].snapshot() | {"ahead": ahead}})


@app.get("/files/<job_id>/<name>")
def files(job_id, name):
    if name not in ("movies.csv", "movies.md", "movies.json", "transcript.txt"):
        return "", 404
    return send_from_directory(ROOT / secure_filename(job_id), name, as_attachment=True)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=f"Archivo demasiado grande (máx. {app.config['MAX_CONTENT_LENGTH'] // 2**20} MB)"), 413


@app.get("/healthz")
def healthz():
    return "ok"



@app.get("/api/me")
def me():
    """Accounts only exist on Cloudflare (worker/auth.ts)."""
    return jsonify(login=False, user=None)


@app.get("/api/config")
def config():
    """Platforms and models to choose from, and which keys the server already has, so the form only asks for
    the missing ones."""
    providers = [p | {"models": [*p["models"]]} for p in pm.PROVIDERS.values()]
    if pm.EXTRACT_MODEL not in pm.LLMS:
        own = next(p for p in providers if p["id"] == pm.provider_of(pm.EXTRACT_MODEL))
        own["models"].append({"id": pm.EXTRACT_MODEL, "name": pm.EXTRACT_MODEL, "prices": []})
    env = {p["id"]: p["key_env"] for p in providers} | {"tmdb": "TMDB_API_KEY"}
    return jsonify(providers=providers, keys_on_server={k: bool(os.environ.get(v)) for k, v in env.items()}, cloud_speech=bool(pm.CLOUD_URL))


# ----------------------------------------------------------------- saved lists
# Same contract as worker/index.ts, which serves these routes on Cloudflare
# (there the container's disk is ephemeral, so lists live in the Durable Object).
MAX_NAME, MAX_MOVIES, MAX_BYTES = 120, 1000, 2_000_000
db_lock = threading.Lock()


@contextmanager
def db():
    """Serialized connection that commits on success and always closes."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with db_lock:
        conn = sqlite3.connect(DATA_DIR / "lists.db")
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("""CREATE TABLE IF NOT EXISTS lists (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, source TEXT NOT NULL DEFAULT '',
                movies TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY, podcast TEXT NOT NULL, episode TEXT NOT NULL, episode_date TEXT NOT NULL,
                analyzed_by TEXT NOT NULL, config TEXT NOT NULL, movies TEXT NOT NULL, movie_count INTEGER NOT NULL,
                transcript TEXT NOT NULL, warning TEXT NOT NULL, edit_hash TEXT NOT NULL, created_at TEXT NOT NULL)""")
            with conn:
                yield conn
        finally:
            conn.close()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def validate(body, partial: bool):
    """Returns (fields, error)."""
    if not isinstance(body, dict):
        return None, "JSON inválido"
    out = {}
    if "name" in body or not partial:
        name = body.get("name")
        if not isinstance(name, str) or not name.strip() or len(name) > MAX_NAME:
            return None, f"El nombre es obligatorio (máx. {MAX_NAME} caracteres)"
        out["name"] = name.strip()
    if "source" in body:
        out["source"] = str(body.get("source") or "")[:MAX_NAME]
    if "movies" in body or not partial:
        movies = body.get("movies")
        if not isinstance(movies, list) or len(movies) > MAX_MOVIES or not all(isinstance(m, dict) for m in movies):
            return None, f"«movies» debe ser una lista de hasta {MAX_MOVIES} películas"
        out["movies"] = json.dumps(movies, ensure_ascii=False)
        if len(out["movies"]) > MAX_BYTES:
            return None, "Lista demasiado grande"
    return out, None


def list_summary(row) -> dict:
    movies = json.loads(row["movies"])
    return {"id": row["id"], "name": row["name"], "source": row["source"], "created_at": row["created_at"],
            "updated_at": row["updated_at"], "count": sum(1 for m in movies if m.get("matched") is not False),
            "posters": [m["poster_url"] for m in movies if m.get("poster_url")][:4]}


@app.get("/api/lists")
def lists_index():
    with db() as conn:
        rows = conn.execute("SELECT * FROM lists ORDER BY updated_at DESC").fetchall()
    return jsonify(lists=[list_summary(r) for r in rows])


@app.post("/api/lists")
def lists_create():
    fields, err = validate(request.get_json(silent=True), partial=False)
    if err:
        return jsonify(error=err), 400
    list_id, ts = uuid.uuid4().hex, now()
    with db() as conn:
        conn.execute("INSERT INTO lists (id, name, source, movies, created_at, updated_at) VALUES (?,?,?,?,?,?)",
                     (list_id, fields["name"], fields.get("source", ""), fields["movies"], ts, ts))
    return jsonify(id=list_id), 201


@app.get("/api/lists/<list_id>")
def lists_get(list_id):
    with db() as conn:
        row = conn.execute("SELECT * FROM lists WHERE id = ?", (list_id,)).fetchone()
    if not row:
        return jsonify(error="Lista no encontrada"), 404
    return jsonify({k: row[k] for k in ("id", "name", "source", "created_at", "updated_at")} | {"movies": json.loads(row["movies"])})


@app.put("/api/lists/<list_id>")
def lists_update(list_id):
    fields, err = validate(request.get_json(silent=True), partial=True)
    if err:
        return jsonify(error=err), 400
    fields["updated_at"] = now()
    with db() as conn:
        cur = conn.execute(f"UPDATE lists SET {', '.join(f'{k} = ?' for k in fields)} WHERE id = ?",
                           (*fields.values(), list_id))
    if not cur.rowcount:
        return jsonify(error="Lista no encontrada"), 404
    return jsonify(ok=True)


@app.delete("/api/lists/<list_id>")
def lists_delete(list_id):
    with db() as conn:
        cur = conn.execute("DELETE FROM lists WHERE id = ?", (list_id,))
    if not cur.rowcount:
        return jsonify(error="Lista no encontrada"), 404
    return jsonify(ok=True)


# ----------------------------------------------------------------- analyses
# Every finished job is saved here on its own, with what is needed to compare it with others.
# Anybody can read them; changing one takes the edit key that its browser got when it started the job.
# On Cloudflare the Worker copies the row (/internal/analyses/<id>) and serves these routes itself.
ANALYSIS_COLUMNS = ("id", "podcast", "episode", "episode_date", "analyzed_by", "config", "movies", "movie_count",
                    "transcript", "warning", "edit_hash", "created_at")
ANALYSIS_SUMMARY = "id, podcast, episode, episode_date, analyzed_by, config, movie_count, created_at"
MAX_TRANSCRIPT = 900_000  # over 10 hours of talk; a row on Cloudflare can't pass 2 MB


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def spoken_minutes(transcript: str) -> int | None:
    stamps = re.findall(r"^\[(\d+):(\d\d):(\d\d)\]", transcript, re.M)
    if not stamps:
        return None
    h, m, s = map(int, stamps[-1])
    return max(1, round(h * 60 + m + s / 60))


def count_matched(movies: list[dict]) -> int:
    return sum(1 for m in movies if m.get("matched") is not False)


def save_analysis(job_id: str, about: dict, config: dict, movies: list[dict], transcript: str, warning: str) -> None:
    row = about | {"id": job_id, "config": json.dumps(config, ensure_ascii=False),
                   "movies": json.dumps(movies, ensure_ascii=False), "movie_count": count_matched(movies),
                   "transcript": transcript[:MAX_TRANSCRIPT], "warning": warning, "created_at": now()}
    with db() as conn:
        conn.execute(f"INSERT INTO analyses ({', '.join(ANALYSIS_COLUMNS)}) VALUES ({', '.join('?' * len(ANALYSIS_COLUMNS))})",
                     [row[c] for c in ANALYSIS_COLUMNS])


def find_analysis(analysis_id: str, columns: str = "*") -> dict | None:
    with db() as conn:
        row = conn.execute(f"SELECT {columns} FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
    return dict(row) if row else None


NO_ANALYSIS = "Análisis no encontrado. Puede que lo hayan borrado."


@app.get("/internal/analyses/<analysis_id>")
def analysis_row(analysis_id):
    row = find_analysis(analysis_id)
    return jsonify(row) if row else (jsonify(error=NO_ANALYSIS), 404)


@app.get("/api/analyses")
def analyses_index():
    with db() as conn:
        rows = conn.execute(f"SELECT {ANALYSIS_SUMMARY} FROM analyses ORDER BY created_at DESC").fetchall()
    return jsonify(analyses=[dict(r) | {"config": json.loads(r["config"])} for r in rows])


@app.get("/api/analyses/<analysis_id>")
def analyses_get(analysis_id):
    row = find_analysis(analysis_id, f"{ANALYSIS_SUMMARY}, movies, warning")
    if not row:
        return jsonify(error=NO_ANALYSIS), 404
    return jsonify(row | {"config": json.loads(row["config"]), "movies": json.loads(row["movies"])})


@app.get("/api/analyses/<analysis_id>/transcript")
def analyses_transcript(analysis_id):
    row = find_analysis(analysis_id, "transcript")
    return jsonify(row) if row else (jsonify(error=NO_ANALYSIS), 404)


def validate_analysis(body):
    """The fields an edit may change. Returns (fields, error)."""
    if not isinstance(body, dict):
        return None, "JSON inválido"
    out = {}
    for key in ("podcast", "episode", "analyzed_by"):
        if key in body:
            if not isinstance(body[key], str) or len(body[key]) > MAX_NAME or (key == "episode" and not body[key].strip()):
                return None, f"El episodio es obligatorio y cada dato puede tener hasta {MAX_NAME} caracteres"
            out[key] = body[key].strip()
    if "movies" in body:
        fields, err = validate({"movies": body["movies"]}, partial=True)
        if err:
            return None, err
        out |= fields | {"movie_count": count_matched(body["movies"])}
    if "transcript" in body:
        if not isinstance(body["transcript"], str) or len(body["transcript"]) > MAX_TRANSCRIPT:
            return None, "Transcripción no válida"
        out["transcript"] = body["transcript"]
    return (out, None) if out else (None, "No hay nada que cambiar")


def check_edit_key(analysis_id: str):
    row = find_analysis(analysis_id, "edit_hash")
    if not row:
        return jsonify(error=NO_ANALYSIS), 404
    if not hmac.compare_digest(hash_key(request.headers.get("X-Edit-Key", "")), row["edit_hash"]):
        return jsonify(error="Solo se puede cambiar desde el navegador que hizo el análisis"), 403
    return None


@app.put("/api/analyses/<analysis_id>")
def analyses_update(analysis_id):
    if refused := check_edit_key(analysis_id):
        return refused
    fields, err = validate_analysis(request.get_json(silent=True))
    if err:
        return jsonify(error=err), 400
    with db() as conn:
        conn.execute(f"UPDATE analyses SET {', '.join(f'{k} = ?' for k in fields)} WHERE id = ?", (*fields.values(), analysis_id))
    return jsonify(ok=True)


@app.delete("/api/analyses/<analysis_id>")
def analyses_delete(analysis_id):
    if refused := check_edit_key(analysis_id):
        return refused
    with db() as conn:
        conn.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
    return jsonify(ok=True)


# ----------------------------------------------------------------- pages
PAGE_TITLE = "<title>Podcast → Películas</title>"


def share_tags(row: dict) -> str:
    """What chat apps show when somebody pastes the link."""
    movies = [m for m in json.loads(row["movies"]) if m.get("matched") is not False]
    title = " · ".join(x for x in (row["episode"], row["podcast"]) if x)
    text = f"{len(movies)} películas: {', '.join(str(m.get('title', '')) for m in movies[:5])}{'…' if len(movies) > 5 else ''}"
    poster = next((m["poster_url"] for m in movies if m.get("poster_url")), "")
    tags = [("og:type", "website"), ("og:title", title), ("og:description", text)] + ([("og:image", poster)] if poster else [])
    return f"<title>{html.escape(title)}</title>" + "".join(
        f'\n<meta property="{k}" content="{html.escape(str(v))}">' for k, v in tags)


@app.get("/")
def index():
    return send_from_directory(HERE / "static", "index.html")


@app.get("/a/<analysis_id>")
def shared_analysis(analysis_id):
    page = (HERE / "static" / "index.html").read_text(encoding="utf-8")
    row = find_analysis(analysis_id, "podcast, episode, movies")
    return (page.replace(PAGE_TITLE, share_tags(row)), 200) if row else (page, 404)


if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)))

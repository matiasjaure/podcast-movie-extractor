/**
 * Cloudflare Worker in front of the Python app.
 *
 * - static/index.html is bundled in (a Text module, see wrangler.jsonc "rules") and served at "/".
 * - /api/config, /api/lists* and /api/analyses* are answered here, from the Durable Object's
 *   SQLite storage, so they persist and browsing them never wakes the container.
 * - /a/<id> is the same page with the analysis' title and poster in its <head>, for link previews.
 * - Everything else (/api/jobs, /files, /api/check-keys) goes to a single container
 *   instance per deployed version, running the Flask app (see ../Dockerfile). One
 *   instance on purpose: jobs live in that process's memory and run one at a time.
 *
 * A finished job is copied from the container to storage by collect(): when the browser asks
 * for its status or, if nobody does (closed tab), by an alarm.
 *
 * The container sends the audio back here in pieces, to Speech, which has Workers AI transcribe them.
 *
 * Accounts are in ./auth.ts. With sign-in on, anybody can look at analyses; everything else takes an account, and
 * lists are private to theirs. The default export checks the session before anything reaches the container.
 *
 * The lists and analyses APIs mirror the Flask implementation in ../app.py (used locally, without accounts).
 */
import { DurableObject, WorkerEntrypoint } from "cloudflare:workers";
import PAGE from "../static/index.html";
import PROVIDERS from "../static/llms.json";
import { Accounts, json, sha256, SIGN_IN, type AuthEnv, type User } from "./auth";

interface Env extends AuthEnv {
  APP: DurableObjectNamespace<App>;
  CF_VERSION_METADATA: WorkerVersionMetadata;
  AI: Ai;
  // Optional secrets (`wrangler secret put …`). The form asks visitors for whichever one is missing.
  ANTHROPIC_API_KEY?: string;
  GEMINI_API_KEY?: string;
  OPENAI_API_KEY?: string;
  DEEPSEEK_API_KEY?: string;
  TMDB_API_KEY?: string;
  WHISPER_MODEL?: string;
}

declare global {
  namespace Cloudflare {
    interface GlobalProps { mainModule: typeof import("./index") } // gives ctx.exports its types
  }
}

const PORT = 8080;
// CPU is billed by use, so more cores finish sooner for about the same money. Memory is billed while it is awake.
const INSTANCE = { vcpu: 8, memoryMib: 12288, diskMb: 16000 };
const SPEECH_HOST = "transcribe.internal"; // only exists inside the container
const MAX_SPEECH = 8_000_000; // base64; the app sends about 1.3 MB for two minutes
const IDLE_MS = 30 * 60 * 1000; // the results page polls, so a running job keeps it awake
const PASS_THROUGH = ["ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "TMDB_API_KEY", "WHISPER_MODEL"] as const;
const MAX_NAME = 120;
const MAX_MOVIES = 1000;
const MAX_BYTES = 2_000_000;

/** Whisper on Workers AI, for the container alone: it has no public address. The body is a piece of audio in base64. */
export class Speech extends WorkerEntrypoint<Env> {
  async fetch(request: Request): Promise<Response> {
    if (request.method !== "POST") return json({ error: "Método no permitido" }, 405);
    const audio = await request.text();
    if (!audio || audio.length > MAX_SPEECH) return json({ error: "Audio no válido" }, 413);
    try {
      const { segments = [] } = await this.env.AI.run("@cf/openai/whisper-large-v3-turbo",
        { audio, language: "es", vad_filter: true, condition_on_previous_text: false });
      return json({ segments: segments.map(({ text, words }) => ({ text, words })) });
    } catch (err) {
      console.error("speech failed", err);
      return json({ error: String(err) }, 502);
    }
  }
}

type Movie = Record<string, unknown>;
type Job = { started: number; user: User | null };
type ListRow = { id: string; name: string; source: string; movies: string; created_at: string; updated_at: string; owner: string };

function validate(body: unknown, partial: boolean): { fields?: Record<string, string>; error?: string } {
  if (!body || typeof body !== "object" || Array.isArray(body)) return { error: "JSON inválido" };
  const b = body as Record<string, unknown>;
  const fields: Record<string, string> = {};
  if ("name" in b || !partial) {
    if (typeof b.name !== "string" || !b.name.trim() || b.name.length > MAX_NAME)
      return { error: `El nombre es obligatorio (máx. ${MAX_NAME} caracteres)` };
    fields.name = b.name.trim();
  }
  if ("source" in b) fields.source = String(b.source ?? "").slice(0, MAX_NAME);
  if ("movies" in b || !partial) {
    const m = b.movies;
    if (!Array.isArray(m) || m.length > MAX_MOVIES || !m.every((x) => x && typeof x === "object" && !Array.isArray(x)))
      return { error: `«movies» debe ser una lista de hasta ${MAX_MOVIES} películas` };
    fields.movies = JSON.stringify(m);
    if (fields.movies.length > MAX_BYTES) return { error: "Lista demasiado grande" };
  }
  return { fields };
}

function summary(row: ListRow) {
  const movies = JSON.parse(row.movies) as Movie[];
  return {
    id: row.id, name: row.name, source: row.source, created_at: row.created_at, updated_at: row.updated_at,
    count: movies.filter((m) => m.matched !== false).length,
    posters: movies.map((m) => m.poster_url).filter((p): p is string => typeof p === "string" && !!p).slice(0, 4),
  };
}

type Analysis = {
  id: string; podcast: string; episode: string; episode_date: string; analyzed_by: string; config: string; movies: string;
  movie_count: number; transcript: string; warning: string; edit_hash: string; created_at: string; owner: string;
};
const COLUMNS = ["id", "podcast", "episode", "episode_date", "analyzed_by", "config", "movies", "movie_count",
  "transcript", "warning", "edit_hash", "created_at"] as const;
const SUMMARY = "id, podcast, episode, episode_date, analyzed_by, config, movie_count, created_at, owner";
const MAX_TRANSCRIPT = 900_000;
const NO_ANALYSIS = "Análisis no encontrado. Puede que lo hayan borrado.";
const JOB_CHECK_MS = 60_000;
const JOB_MAX_MS = 24 * 60 * 60 * 1000;

const matched = (movies: Movie[]) => movies.filter((m) => m.matched !== false);

/** The fields an edit may change. */
function validateAnalysis(body: unknown): { fields?: Record<string, string | number>; error?: string } {
  if (!body || typeof body !== "object" || Array.isArray(body)) return { error: "JSON inválido" };
  const b = body as Record<string, unknown>;
  const out: Record<string, string | number> = {};
  for (const key of ["podcast", "episode", "analyzed_by"]) {
    if (!(key in b)) continue;
    const v = b[key];
    if (typeof v !== "string" || v.length > MAX_NAME || (key === "episode" && !v.trim()))
      return { error: `El episodio es obligatorio y cada dato puede tener hasta ${MAX_NAME} caracteres` };
    out[key] = v.trim();
  }
  if ("movies" in b) {
    const { fields, error } = validate({ movies: b.movies }, true);
    if (error) return { error };
    out.movies = fields!.movies;
    out.movie_count = matched(b.movies as Movie[]).length;
  }
  if ("transcript" in b) {
    if (typeof b.transcript !== "string" || b.transcript.length > MAX_TRANSCRIPT) return { error: "Transcripción no válida" };
    out.transcript = b.transcript;
  }
  return Object.keys(out).length ? { fields: out } : { error: "No hay nada que cambiar" };
}

const PAGE_TITLE = "<title>Podcast → Películas</title>";
const escapeHtml = (s: unknown) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

/** What chat apps show when somebody pastes the link. */
function shareTags(row: Pick<Analysis, "podcast" | "episode" | "movies">): string {
  const movies = matched(JSON.parse(row.movies) as Movie[]);
  const title = [row.episode, row.podcast].filter(Boolean).join(" · ");
  const names = movies.slice(0, 5).map((m) => m.title).join(", ");
  const poster = movies.find((m) => m.poster_url)?.poster_url;
  const tags = [["og:type", "website"], ["og:title", title],
    ["og:description", `${movies.length} películas: ${names}${movies.length > 5 ? "…" : ""}`], ...(poster ? [["og:image", poster]] : [])];
  return `<title>${escapeHtml(title)}</title>` + tags.map(([k, v]) => `\n<meta property="${k}" content="${escapeHtml(v)}">`).join("");
}

const USER_HEADER = "x-signed-in-user"; // set by the default export only

const now = () => new Date().toISOString().replace(/\.\d{3}Z$/, "Z");

export class App extends DurableObject<Env> {
  private starting?: Promise<void>;
  private accounts: Accounts;

  constructor(ctx: DurableObjectState, env: Env) {
    super(ctx, env);
    ctx.storage.sql.exec(`CREATE TABLE IF NOT EXISTS lists (
      id TEXT PRIMARY KEY, name TEXT NOT NULL, source TEXT NOT NULL DEFAULT '',
      movies TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)`);
    ctx.storage.sql.exec(`CREATE TABLE IF NOT EXISTS analyses (
      id TEXT PRIMARY KEY, podcast TEXT NOT NULL, episode TEXT NOT NULL, episode_date TEXT NOT NULL,
      analyzed_by TEXT NOT NULL, config TEXT NOT NULL, movies TEXT NOT NULL, movie_count INTEGER NOT NULL,
      transcript TEXT NOT NULL, warning TEXT NOT NULL, edit_hash TEXT NOT NULL, created_at TEXT NOT NULL,
      owner TEXT NOT NULL DEFAULT '')`);
    // Lists existed before accounts did.
    if (!ctx.storage.sql.exec("SELECT 1 FROM pragma_table_info('lists') WHERE name = 'owner'").toArray().length)
      ctx.storage.sql.exec("ALTER TABLE lists ADD COLUMN owner TEXT NOT NULL DEFAULT ''");
    this.accounts = new Accounts(ctx.storage.sql, env);
  }

  private async lists(request: Request, id: string | undefined): Promise<Response> {
    const sql = this.ctx.storage.sql;
    const user = await this.accounts.user(request);
    if (this.accounts.enabled && !user) return json({ error: SIGN_IN }, 401);
    // Lists without an owner were saved while the site had no accounts: only admins still see them.
    const me = user?.id ?? "", other = user?.admin ? "" : me;
    const find = () => sql.exec<ListRow>("SELECT * FROM lists WHERE id = ? AND owner IN (?, ?)", id, me, other).toArray()[0];
    const body = async () => request.json().catch(() => null);

    if (!id) {
      if (request.method === "GET") {
        const rows = sql.exec<ListRow>("SELECT * FROM lists WHERE owner IN (?, ?) ORDER BY updated_at DESC", me, other).toArray();
        return json({ lists: rows.map(summary) });
      }
      if (request.method === "POST") {
        const { fields, error } = validate(await body(), false);
        if (error) return json({ error }, 400);
        const newId = crypto.randomUUID().replaceAll("-", "");
        const ts = now();
        sql.exec("INSERT INTO lists (id, name, source, movies, created_at, updated_at, owner) VALUES (?,?,?,?,?,?,?)",
          newId, fields!.name, fields!.source ?? "", fields!.movies, ts, ts, me);
        return json({ id: newId }, 201);
      }
      return json({ error: "Método no permitido" }, 405);
    }

    if (!find()) return json({ error: "Lista no encontrada" }, 404);
    if (request.method === "GET") {
      const { movies, owner, ...rest } = find()!;
      return json({ ...rest, movies: JSON.parse(movies) });
    }
    if (request.method === "PUT") {
      const { fields, error } = validate(await body(), true);
      if (error) return json({ error }, 400);
      const set = { ...fields, updated_at: now() };
      const cols = Object.keys(set); // whitelisted by validate()
      sql.exec(`UPDATE lists SET ${cols.map((c) => `${c} = ?`).join(", ")} WHERE id = ?`, ...Object.values(set), id);
      return json({ ok: true });
    }
    if (request.method === "DELETE") {
      sql.exec("DELETE FROM lists WHERE id = ?", id);
      return json({ ok: true });
    }
    return json({ error: "Método no permitido" }, 405);
  }

  // ---- analyses, in the "main" object (called by the objects that run containers)
  saveAnalysis(row: Analysis, user: User | null): void {
    if (user) row.analyzed_by = user.name; // signed with the account, not with what the form says
    this.ctx.storage.sql.exec(
      `INSERT OR IGNORE INTO analyses (${COLUMNS.join(", ")}, owner) VALUES (${COLUMNS.map(() => "?").join(", ")}, ?)`,
      ...COLUMNS.map((c) => row[c]), user?.id ?? "");
  }

  /** Who is asking: `open` means that the site has no accounts. */
  async whoIs(cookie: string): Promise<{ open: boolean; user: User | null }> {
    return { open: !this.accounts.enabled, user: await this.accounts.user(new Request("http://x/", { headers: { cookie } })) };
  }

  shareTags(id: string): string | null {
    const row = this.ctx.storage.sql
      .exec<Pick<Analysis, "podcast" | "episode" | "movies">>("SELECT podcast, episode, movies FROM analyses WHERE id = ?", id).toArray()[0];
    return row ? shareTags(row) : null;
  }

  private async analyses(request: Request, id: string | undefined, transcript: boolean): Promise<Response> {
    const sql = this.ctx.storage.sql;
    const find = (columns: string) => sql.exec<Analysis>(`SELECT ${columns} FROM analyses WHERE id = ?`, id).toArray()[0];
    const read = request.method === "GET";
    const user = await this.accounts.user(request);
    const mine = (row: Analysis) => !!user && (user.admin || row.owner === user.id);
    const visible = ({ owner, ...row }: Analysis) => ({ ...row, config: JSON.parse(row.config), mine: mine({ owner } as Analysis) });
    if (!id) {
      if (!read) return json({ error: "Método no permitido" }, 405);
      const rows = sql.exec<Analysis>(`SELECT ${SUMMARY} FROM analyses ORDER BY created_at DESC`).toArray();
      return json({ analyses: rows.map(visible) });
    }
    const row = find(!read ? "edit_hash, owner" : transcript ? "transcript" : `${SUMMARY}, movies, warning`);
    if (!row) return json({ error: NO_ANALYSIS }, 404);
    if (read) return json(transcript ? row : { ...visible(row), movies: JSON.parse(row.movies) });
    if (transcript || !["PUT", "DELETE"].includes(request.method)) return json({ error: "Método no permitido" }, 405);

    if (!mine(row) && (await sha256(request.headers.get("X-Edit-Key") ?? "")) !== row.edit_hash)
      return json({ error: "Solo lo puede cambiar quien hizo el análisis" }, 403);
    if (request.method === "DELETE") {
      sql.exec("DELETE FROM analyses WHERE id = ?", id);
      return json({ ok: true });
    }
    const { fields, error } = validateAnalysis(await request.json().catch(() => null));
    if (error) return json({ error }, 400);
    if (row.owner && "analyzed_by" in fields!) return json({ error: "La firma es el nombre de la cuenta" }, 400);
    const cols = Object.keys(fields!); // whitelisted by validateAnalysis()
    sql.exec(`UPDATE analyses SET ${cols.map((c) => `${c} = ?`).join(", ")} WHERE id = ?`, ...Object.values(fields!), id);
    return json({ ok: true });
  }

  // ---- jobs, in the object that runs the container. "job:<id>" marks one whose result isn't stored yet.
  private ask(path: string): Promise<Response> {
    return this.container.getTcpPort(PORT).fetch(`http://container${path}`);
  }

  /** Copies a finished job's result to the main object. Throws if it can't, so that it is tried again. */
  private async collect(id: string): Promise<void> {
    const res = await this.ask(`/internal/analyses/${id}`);
    if (!res.ok) throw new Error(`analysis ${id}: ${res.status}`);
    const job = await this.ctx.storage.get<Job>(`job:${id}`);
    await this.env.APP.getByName("main").saveAnalysis((await res.json()) as Analysis, job?.user ?? null);
    await this.ctx.storage.delete(`job:${id}`);
  }

  /** Forgets a job that won't have a result. The reason goes to the logs: nowhere else is it kept. */
  private async giveUp(id: string, reason: string): Promise<void> {
    if (!(await this.ctx.storage.delete(`job:${id}`))) return; // already told
    console.error("analysis failed:", reason.replace(/\b(sk-|AIza|eyJ)[\w.*-]+/g, "<key>").slice(0, 500));
  }

  private async watchJob(id: string, user: User | null): Promise<void> {
    await this.ctx.storage.put<Job>(`job:${id}`, { started: Date.now(), user });
    if ((await this.ctx.storage.getAlarm()) === null) await this.ctx.storage.setAlarm(Date.now() + JOB_CHECK_MS);
  }

  async alarm(): Promise<void> {
    const jobs = await this.ctx.storage.list<Job>({ prefix: "job:" });
    for (const [key, { started }] of jobs) {
      const id = key.slice(4);
      try {
        // Jobs live in the container's memory: once it stops or the job is too old, there is nothing to wait for.
        const { state, status } = this.container.running && Date.now() - started < JOB_MAX_MS
          ? ((await (await this.ask(`/api/jobs/${id}`)).json()) as { state: string; status?: string })
          : { state: "error", status: "the container stopped or the job is too old" };
        if (state === "done") await this.collect(id);
        else if (state === "error") await this.giveUp(id, status ?? "");
      } catch (err) {
        console.error("job check failed", id, err);
      }
    }
    if ((await this.ctx.storage.list({ prefix: "job:", limit: 1 })).size) await this.ctx.storage.setAlarm(Date.now() + JOB_CHECK_MS);
  }

  private get container(): Container {
    return this.ctx.container!;
  }

  private async ensureRunning(): Promise<void> {
    if (this.container.running) return;
    this.starting ??= this.start().finally(() => (this.starting = undefined));
    await this.starting;
  }

  private async start(): Promise<void> {
    const c = this.container;
    // Workers caps request bodies at 100 MB, so keep the app's own limit below that.
    const env: Record<string, string> = { PORT: String(PORT), MAX_UPLOAD_MB: "95" };
    for (const key of PASS_THROUGH) {
      const value = this.env[key];
      if (value) env[key] = value;
    }
    await c.interceptOutboundHttp(SPEECH_HOST, this.ctx.exports.Speech);
    env.TRANSCRIBE_URL = `http://${SPEECH_HOST}/`;
    c.start({ image: c.images.base, instance: INSTANCE, enableInternet: true, env });
    c.monitor().catch((err) => console.error("container exited", err));
    await c.setInactivityTimeout(IDLE_MS);

    for (let i = 0; i < 180; i++) {
      try {
        const res = await c.getTcpPort(PORT).fetch("http://container/healthz");
        if (res.ok) return;
      } catch {
        // not listening yet
      }
      await new Promise((r) => setTimeout(r, 1000));
    }
    throw new Error("Container did not become healthy in time");
  }

  async fetch(request: Request): Promise<Response> {
    const url = new URL(request.url);
    const account = await this.accounts.handle(request, url);
    if (account) return account;
    if (/^\/(auth|api\/(me|users|login|logout))(\/|$)/.test(url.pathname)) return json({ error: "No encontrado" }, 404);
    const m = url.pathname.match(/^\/api\/lists(?:\/([\w-]+))?\/?$/);
    if (m) return this.lists(request, m[1]);
    const a = url.pathname.match(/^\/api\/analyses(?:\/([\w-]+)(\/transcript)?)?\/?$/);
    if (a) return this.analyses(request, a[1], !!a[2]);
    if (url.pathname === "/api/config")
      return json({
        providers: PROVIDERS,
        keys_on_server: {
          anthropic: !!this.env.ANTHROPIC_API_KEY,
          google: !!this.env.GEMINI_API_KEY,
          openai: !!this.env.OPENAI_API_KEY,
          deepseek: !!this.env.DEEPSEEK_API_KEY,
          tmdb: !!this.env.TMDB_API_KEY,
        },
        cloud_speech: true,
      });

    try {
      await this.ensureRunning();
    } catch (err) {
      return new Response(`El servidor está arrancando, prueba de nuevo en un minuto. (${err})`, { status: 503 });
    }
    const user = JSON.parse(decodeURIComponent(request.headers.get(USER_HEADER) ?? "null")) as User | null;
    const forwarded = new Request(`http://container${url.pathname}${url.search}`, request);
    forwarded.headers.delete(USER_HEADER);
    forwarded.headers.delete("cookie");
    const res = await this.container.getTcpPort(PORT).fetch(forwarded);
    const job = url.pathname.match(/^\/api\/jobs(?:\/(\w+))?$/);
    if (job && res.ok) {
      const data = (await res.clone().json()) as { id?: string; state?: string; status?: string };
      if (request.method === "POST" && data.id) await this.watchJob(data.id, user);
      // The page only learns that a job is done once its result is stored.
      else if (job[1] && data.state === "done" && (await this.ctx.storage.get(`job:${job[1]}`))) await this.collect(job[1]);
      else if (job[1] && data.state === "error") await this.giveUp(job[1], data.status ?? "");
    }
    return res;
  }
}

export default {
  async fetch(request, env) {
    const { pathname } = new URL(request.url);
    const page = (html: string, status = 200) =>
      new Response(html, { status, headers: { "content-type": "text/html; charset=utf-8", "cache-control": "no-cache" } });
    if (request.method === "GET" && (pathname === "/" || pathname === "/index.html")) return page(PAGE);
    const shared = pathname.match(/^\/a\/([\w-]+)\/?$/);
    if (shared) {
      const tags = await env.APP.getByName("main").shareTags(shared[1]);
      return tags === null ? page(PAGE, 404) : page(PAGE.replace(PAGE_TITLE, () => tags));
    }
    if (pathname.startsWith("/internal/")) return json({ error: "No encontrado" }, 404); // between here and the container
    // Another site can't make a visitor's browser act here. (The session cookie is SameSite=Lax as well.)
    const origin = request.headers.get("origin");
    if (!["GET", "HEAD"].includes(request.method) && origin && origin !== new URL(request.url).origin)
      return json({ error: "Origen no permitido" }, 403);

    // Accounts, saved lists and analyses live in the "main" object's storage. The container runs in an object
    // named after the deployed version: a running container keeps its old image until
    // it goes idle, so this makes each deploy take effect on the next request. The
    // previous version's instance gets no more traffic and sleeps after IDLE_MS.
    const main = env.APP.getByName("main");
    if (/^\/(auth|api\/(me|users|login|logout|lists|analyses|config))(\/|$)/.test(pathname)) return main.fetch(request);

    const forwarded = new Request(request);
    forwarded.headers.delete(USER_HEADER);
    if (!(request.method === "GET" && pathname.startsWith("/api/jobs/"))) { // polled every second, and its id is a secret
      const { open, user } = await main.whoIs(request.headers.get("cookie") ?? "");
      if (!open && !user) return json({ error: SIGN_IN }, 401);
      forwarded.headers.set(USER_HEADER, encodeURIComponent(JSON.stringify(user)));
    }
    return env.APP.getByName(`app-${env.CF_VERSION_METADATA.id}`).fetch(forwarded);
  },
} satisfies ExportedHandler<Env>;

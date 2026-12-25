/**
 * Accounts: sign-in with a code sent by email or with Google, and sessions in an HttpOnly cookie.
 * Everything is stored in the "main" Durable Object. Only hashes of codes and session tokens are kept.
 *
 * Sign-in is on when at least one method is configured (see AuthEnv); otherwise the site stays open to everybody.
 */
export interface AuthEnv {
  EMAIL?: SendEmail; // binding in wrangler.jsonc
  EMAIL_FROM?: string; // e.g. "codigos@cine.example.com", in a domain onboarded in Cloudflare Email Sending
  GOOGLE_CLIENT_ID?: string;
  GOOGLE_CLIENT_SECRET?: string;
  ADMIN_EMAILS?: string; // comma separated: they see who has signed in and can edit any analysis
}

export type User = { id: string; email: string; name: string; admin: boolean };
type UserRow = { id: string; email: string; name: string };
type CodeRow = { email: string; code_hash: string; expires_at: number; attempts: number };

const MINUTE = 60_000, HOUR = 60 * MINUTE, DAY = 24 * HOUR;
const SESSION_MS = 90 * DAY;
const CODE_MS = 10 * MINUTE;
const MAX_ATTEMPTS = 5;
// Codes sent, per rolling period. They bound both guessing and what a stranger can make us send.
const PER_EMAIL_HOUR = 5, PER_EMAIL_DAY = 10, PER_IP_HOUR = 20, TOTAL_DAY = 300;
const MAX_NAME = 60;
const SESSION = "__Host-session", GOOGLE = "__Host-google";

export const json = (data: unknown, status = 200, headers: Record<string, string> = {}) =>
  new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json; charset=utf-8", ...headers } });

const hex = (bytes: Uint8Array) => [...bytes].map((b) => b.toString(16).padStart(2, "0")).join("");
const random = (bytes = 32) => hex(crypto.getRandomValues(new Uint8Array(bytes)));
export const sha256 = async (text: string) =>
  hex(new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text))));

const cookie = (name: string, value: string, seconds: number) =>
  `${name}=${value}; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=${seconds}`;
function readCookie(request: Request, name: string): string {
  for (const part of (request.headers.get("cookie") ?? "").split(";")) {
    const [k, ...v] = part.trim().split("=");
    if (k === name) return v.join("=");
  }
  return "";
}

const cleanEmail = (v: unknown) => {
  const email = typeof v === "string" ? v.trim().toLowerCase() : "";
  return email.length <= 254 && /^[^\s@<>",;:]+@[^\s@<>",;:]+\.[^\s@<>",;:]+$/.test(email) ? email : "";
};
const cleanName = (v: unknown) => (typeof v === "string" ? v.replace(/\s+/g, " ").trim().slice(0, MAX_NAME) : "");

export class Accounts {
  constructor(private sql: SqlStorage, private env: AuthEnv) {
    sql.exec(`CREATE TABLE IF NOT EXISTS users (
      id TEXT PRIMARY KEY, email TEXT NOT NULL UNIQUE, name TEXT NOT NULL, google_sub TEXT UNIQUE, last_method TEXT NOT NULL,
      logins INTEGER NOT NULL, created_at INTEGER NOT NULL, last_login_at INTEGER NOT NULL)`);
    sql.exec("CREATE TABLE IF NOT EXISTS sessions (token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, expires_at INTEGER NOT NULL)");
    sql.exec(`CREATE TABLE IF NOT EXISTS codes (
      challenge TEXT PRIMARY KEY, email TEXT NOT NULL, code_hash TEXT NOT NULL, ip TEXT NOT NULL,
      attempts INTEGER NOT NULL, sent_at INTEGER NOT NULL, expires_at INTEGER NOT NULL)`);
  }

  private get byEmail() { return !!(this.env.EMAIL && this.env.EMAIL_FROM); }
  private get byGoogle() { return !!(this.env.GOOGLE_CLIENT_ID && this.env.GOOGLE_CLIENT_SECRET); }
  get enabled() { return this.byEmail || this.byGoogle; }

  private asUser(row: UserRow): User {
    const admins = (this.env.ADMIN_EMAILS ?? "").split(",").map((e) => e.trim().toLowerCase()).filter(Boolean);
    return { id: row.id, email: row.email, name: row.name, admin: admins.includes(row.email) };
  }

  async user(request: Request): Promise<User | null> {
    const token = readCookie(request, SESSION);
    if (!token || !this.enabled) return null;
    const row = this.sql.exec<UserRow>(
      "SELECT u.id, u.email, u.name FROM sessions s JOIN users u ON u.id = s.user_id WHERE s.token_hash = ? AND s.expires_at > ?",
      await sha256(token), Date.now()).toArray()[0];
    return row ? this.asUser(row) : null;
  }

  /** Finds or creates the account of a proven address and returns the cookie of a new session. */
  private async signIn(email: string, method: "email" | "google", name = "", googleSub: string | null = null) {
    const token = random(), hash = await sha256(token), now = Date.now();
    const find = (where: string, value: string) =>
      this.sql.exec<UserRow>(`SELECT id, email, name FROM users WHERE ${where} = ?`, value).toArray()[0];
    let row = (googleSub && find("google_sub", googleSub)) || find("email", email);
    if (row)
      this.sql.exec(`UPDATE users SET last_method = ?, logins = logins + 1, last_login_at = ?, google_sub = COALESCE(google_sub, ?),
        name = CASE name WHEN '' THEN ? ELSE name END WHERE id = ?`, method, now, googleSub, name, row.id);
    else {
      row = { id: random(16), email, name };
      this.sql.exec("INSERT INTO users (id, email, name, google_sub, last_method, logins, created_at, last_login_at) VALUES (?,?,?,?,?,1,?,?)",
        row.id, email, name, googleSub, method, now, now);
    }
    this.sql.exec("DELETE FROM sessions WHERE expires_at < ?", now);
    this.sql.exec("INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (?,?,?)", hash, row.id, now + SESSION_MS);
    return { user: this.asUser(find("id", row.id)), cookie: cookie(SESSION, token, SESSION_MS / 1000) };
  }

  /** Answers the account routes; null for any other. */
  async handle(request: Request, url: URL): Promise<Response | null> {
    const route = `${request.method} ${url.pathname}`;
    const body = async () => ((await request.json().catch(() => null)) ?? {}) as Record<string, unknown>;
    switch (route) {
      case "GET /api/me": {
        const user = await this.user(request);
        return json({ login: this.enabled, email: this.byEmail, google: this.byGoogle, user: user && publicUser(user) });
      }
      case "PUT /api/me": {
        const user = await this.user(request), name = cleanName((await body()).name);
        if (!user) return json({ error: SIGN_IN }, 401);
        if (!name) return json({ error: "Escribe un nombre" }, 400);
        this.sql.exec("UPDATE users SET name = ? WHERE id = ?", name, user.id);
        return json({ user: publicUser({ ...user, name }) });
      }
      case "POST /api/logout":
        this.sql.exec("DELETE FROM sessions WHERE token_hash = ?", await sha256(readCookie(request, SESSION)));
        return json({ ok: true }, 200, { "set-cookie": cookie(SESSION, "", 0) });
      case "GET /api/users": {
        if (!(await this.user(request))?.admin) return json({ error: "Solo para quien administra la web" }, 403);
        return json({ users: this.sql.exec(`SELECT email, name, last_method, logins, created_at, last_login_at,
          (SELECT COUNT(*) FROM analyses a WHERE a.owner = users.id) AS analyses FROM users ORDER BY last_login_at DESC`).toArray() });
      }
      case "POST /api/login/code":
        return this.byEmail ? this.sendCode((await body()).email, request.headers.get("CF-Connecting-IP") ?? "") : null;
      case "POST /api/login":
        return this.byEmail ? this.checkCode(await body()) : null;
      case "GET /auth/google":
        return this.byGoogle ? this.startGoogle(url) : null;
      case "GET /auth/google/callback":
        return this.byGoogle ? this.finishGoogle(request, url) : null;
    }
    return null;
  }

  // ---- email code
  private async sendCode(address: unknown, ip: string): Promise<Response> {
    const email = cleanEmail(address);
    if (!email) return json({ error: "Escribe un email válido" }, 400);
    const challenge = random();
    const code = String(crypto.getRandomValues(new Uint32Array(1))[0] % 1_000_000).padStart(6, "0");
    const hash = await sha256(`${challenge}:${code}`);

    // From here to the INSERT nothing awaits, so simultaneous requests can't slip past the limits.
    const now = Date.now();
    this.sql.exec("DELETE FROM codes WHERE sent_at < ?", now - DAY);
    const sent = (since: number, where = "1", ...args: string[]) =>
      this.sql.exec<{ n: number }>(`SELECT COUNT(*) AS n FROM codes WHERE sent_at > ? AND ${where}`, now - since, ...args).one().n;
    if (sent(HOUR, "email = ?", email) >= PER_EMAIL_HOUR || sent(DAY, "email = ?", email) >= PER_EMAIL_DAY ||
        (ip && sent(HOUR, "ip = ?", ip) >= PER_IP_HOUR) || sent(DAY) >= TOTAL_DAY)
      return json({ error: "Se pidieron demasiados códigos. Prueba de nuevo más tarde." }, 429);
    this.sql.exec("INSERT INTO codes (challenge, email, code_hash, ip, attempts, sent_at, expires_at) VALUES (?,?,?,?,0,?,?)",
      challenge, email, hash, ip, now, now + CODE_MS);

    try {
      await this.env.EMAIL!.send({
        to: email,
        from: { email: this.env.EMAIL_FROM!, name: "Podcast → Películas" },
        subject: `${code} es tu código para entrar`,
        text: `Tu código para entrar a Podcast → Películas es ${code}\n\nVence en 10 minutos. No se lo pases a nadie. Si no lo pediste, ignora este mensaje.`,
        html: `<p>Tu código para entrar a Podcast → Películas es:</p><p style="font-size:32px;font-weight:700;letter-spacing:6px;margin:16px 0">${code}</p><p>Vence en 10 minutos. No se lo pases a nadie. Si no lo pediste, ignora este mensaje.</p>`,
      });
    } catch (err) {
      console.error("sending a code failed", (err as { code?: string }).code, err);
      return json({ error: "No se pudo mandar el código. Revisa el email o prueba más tarde." }, 502);
    }
    return json({ challenge });
  }

  private async checkCode(body: Record<string, unknown>): Promise<Response> {
    const challenge = String(body.challenge ?? ""), code = String(body.code ?? "").replace(/\s/g, "");
    // Counted before comparing, so parallel guesses can't go over the limit.
    const row = this.sql.exec<CodeRow>(
      "UPDATE codes SET attempts = attempts + 1 WHERE challenge = ? AND expires_at > ? AND attempts < ? RETURNING email, code_hash, expires_at, attempts",
      challenge, Date.now(), MAX_ATTEMPTS).toArray()[0];
    if (!row) return json({ error: "El código venció. Pide otro.", expired: true }, 400);
    if ((await sha256(`${challenge}:${code}`)) !== row.code_hash) return json({ error: "El código no coincide" }, 400);
    // Single use. The row stays, expired, because it counts towards the limits.
    const used = this.sql.exec("UPDATE codes SET expires_at = 0 WHERE challenge = ? AND expires_at > 0 RETURNING email", challenge).toArray();
    if (!used.length) return json({ error: "El código ya se usó. Pide otro.", expired: true }, 400);
    const session = await this.signIn(row.email, "email");
    return json({ user: publicUser(session.user) }, 200, { "set-cookie": session.cookie });
  }

  // ---- Google (OpenID Connect, authorization code flow)
  private startGoogle(url: URL): Response {
    const state = random(16), nonce = random(16);
    const to = new URL("https://accounts.google.com/o/oauth2/v2/auth");
    to.search = new URLSearchParams({
      client_id: this.env.GOOGLE_CLIENT_ID!, response_type: "code", scope: "openid email profile",
      redirect_uri: `${url.origin}/auth/google/callback`, state, nonce, prompt: "select_account",
    }).toString();
    return new Response(null, { status: 302, headers: { location: to.href, "set-cookie": cookie(GOOGLE, `${state}.${nonce}`, 600) } });
  }

  private async finishGoogle(request: Request, url: URL): Promise<Response> {
    const back = (hash: string, session?: string) => {
      const headers = new Headers({ location: `/#/${hash}` });
      headers.append("set-cookie", cookie(GOOGLE, "", 0));
      if (session) headers.append("set-cookie", session);
      return new Response(null, { status: 302, headers });
    };
    const [state, nonce] = readCookie(request, GOOGLE).split(".");
    const code = url.searchParams.get("code");
    if (!state || !nonce || url.searchParams.get("state") !== state || !code) return back("login/error");
    try {
      const res = await fetch("https://oauth2.googleapis.com/token", {
        method: "POST",
        body: new URLSearchParams({
          code, client_id: this.env.GOOGLE_CLIENT_ID!, client_secret: this.env.GOOGLE_CLIENT_SECRET!,
          redirect_uri: `${url.origin}/auth/google/callback`, grant_type: "authorization_code",
        }),
      });
      if (!res.ok) throw new Error(`token endpoint: ${res.status}`);
      const { id_token } = (await res.json()) as { id_token: string };
      // The signature needn't be checked: the token comes straight from Google over HTTPS.
      const payload = id_token.split(".")[1].replace(/-/g, "+").replace(/_/g, "/");
      const claims = JSON.parse(new TextDecoder().decode(Uint8Array.from(atob(payload), (c) => c.charCodeAt(0)))) as Record<string, unknown>;
      const email = cleanEmail(claims.email);
      if (!["https://accounts.google.com", "accounts.google.com"].includes(String(claims.iss)) || claims.aud !== this.env.GOOGLE_CLIENT_ID ||
          Number(claims.exp) * 1000 < Date.now() || claims.nonce !== nonce || typeof claims.sub !== "string" || !email || claims.email_verified !== true)
        throw new Error("unexpected ID token");
      const session = await this.signIn(email, "google", cleanName(claims.name), claims.sub);
      return back("login/done", session.cookie);
    } catch (err) {
      console.error("Google sign-in failed", err);
      return back("login/error");
    }
  }
}

export const SIGN_IN = "Entra con tu cuenta para continuar";
const publicUser = ({ email, name, admin }: User) => ({ email, name, admin });

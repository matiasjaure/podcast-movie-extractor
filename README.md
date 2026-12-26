# 🎬 Podcast → Películas

Website that takes a Spanish podcast (**.mp3**, .m4a, .wav…), transcribes it, finds every movie mentioned
(Spanish or English titles) and shows each one with poster, synopsis, director, writers, cast, genres, runtime,
TMDB rating, trailer and **IMDb** / **Letterboxd** / TMDB links.

Each movie also shows **what the podcast says about it**: context, verbatim quotes with their minute and speaker, and a
−1…+1 gauge of each person's opinion. Voices are told apart by sound; the LLM then works out their names, mainly from the introductions at the start.
Writing the names in the form ("Fio, Calo") helps, and they can be corrected afterwards under "Quiénes hablan". The **relationship map** links the movies through shared themes, shared people and direct relations
(compared in the episode, influence, saga). Themes and relations come from the LLM; shared people come from the TMDB credits,
so lists saved by older versions still get a (simpler) map.

Every finished analysis is **saved automatically** with its movies, map, transcript, author, date and settings:
- **Shareable link** (`/a/<id>`): opens on the map, read-only for everybody else, with a title and poster in chat previews.
- **Example**: the front page has a "Ver un ejemplo" button that opens the oldest analysis on the board, for visitors without an AI key.
- **Board** ("Episodios"): every analyzed episode with a thumbnail of its map, grouped by podcast.
- **Comparison** of two analyses of the same episode: settings, movies only one of them found, and opinions.

Results can also be **saved as named lists** ("Mis listas"), reopened later, renamed, merged (add a new episode's movies to an
existing list, without duplicates), edited (remove movies) and exported as a CSV you can import into Letterboxd.

```
audio ──faster-whisper (es) + sherpa-onnx (voices)──▶ transcript ──LLM──▶ titles ──TMDB──▶ IMDb ids ──▶ table · movies.csv · movies.md
```

Paste an episode link or upload the file. Links can be:
- **Spotify episode**: only its title is read from Spotify (audio can't be downloaded from there). The audio comes from the
  podcast's public RSS feed, found through Apple's podcast directory. Spotify exclusives won't be found: upload the file.
- **Apple Podcasts** episode or show, an **RSS feed** (pick an episode from the list) or a **direct audio URL**.

## What you need
| | Where | Cost |
|---|---|---|
| One of `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, `DEEPSEEK_API_KEY` | console.anthropic.com, aistudio.google.com, platform.openai.com, platform.deepseek.com | see the estimate in the form |
| `TMDB_API_KEY` (v3 key or v4 read token) | themoviedb.org → Settings → API | free |

Run locally, transcription happens inside the app (faster-whisper), no transcription API needed. On Cloudflare it is done
by Whisper large-v3-turbo on Workers AI (about $0.0005 per minute of audio, after a free daily allowance), several pieces at
once; if that fails, the container does it itself, more slowly.

### Progress
While a job runs the page shows a progress bar, elapsed and remaining time, each stage and what has been found so far
(`job_progress.py`). The remaining time starts as a guess from the audio's length and then follows the measured pace.
The job survives a page reload or a closed tab, and its result is saved on its own. A server restart loses it.

### Choosing the LLM
Pick a platform in the form (Anthropic, Google, OpenAI or DeepSeek); it then asks for that platform's key and offers its models, each with an estimated cost for the chosen episode (from its length), and
shows the cost worked out from the tokens really used when it finishes. The models and their prices are in `static/llms.json`:
**providers change prices, so update that file when they do** (`from` schedules a change, `over` is the price of long prompts,
`half_off_peak` halves it outside DeepSeek's peak hours).
The estimate is a rule of thumb (`estimate()` in `static/index.html`); expect half to double.

## Run locally
```bash
cp .env.example .env      # add your keys
./run.sh                  # http://127.0.0.1:5000
```
or with Docker: `docker compose up --build` (http://localhost:5000).

## Deploy

### Cloudflare (current: https://podcast-movie-extractor.matiasjaure.workers.dev)
A small Worker (`worker/index.ts`) forwards every request to one **Cloudflare Container** running the Python app
(`Dockerfile`, `standard-3`: 2 vCPU / 8 GiB). Requires the Workers Paid plan.

```bash
npm install
npx wrangler login            # or export CLOUDFLARE_API_TOKEN=…
npm run deploy                # needs Docker running: builds the image, pushes it, deploys the Worker
npx wrangler secret put TMDB_API_KEY         # recommended: the form stops asking for it
npx wrangler secret put ANTHROPIC_API_KEY    # optional, see the warning below
# same for GEMINI_API_KEY, OPENAI_API_KEY and DEEPSEEK_API_KEY
```
- The form only asks for the keys that are not set on the server. Secrets are kept across deploys.
- TMDB is free, with no daily cap (about 40 requests/s; the app sends them one at a time), so sharing that key is
  low risk. Setting any LLM key lets anyone with the URL spend your credits.
- The container sleeps after 30 min without requests. The first visit after that takes ~20 s to wake it up.
- Each deploy gets a fresh container instance (named after the Worker version), so changes are live on the next
  request. A job that is running while you deploy finishes in the old instance and shows up on the board, but the page that
  was waiting for it stops following it. Saved lists and analyses are unaffected.
- Once a job has started, its tab can be closed: the Worker checks it every minute and stores the result.
- API keys are checked before the upload starts (`POST /api/check-keys`), so a bad key fails in about a second.
- Uploads go through the Worker, which caps request bodies at 100 MB (the app allows 95 MB). A 1 h mp3 at 128 kbps is ~57 MB.
  Episodes imported from a link are downloaded by the container, so only `MAX_IMPORT_MB` (default 300) applies to them.
- The Whisper model is baked into the image (`--build-arg WHISPER_MODEL=small` for a smaller, faster one).

#### Accounts (optional)
Sign-in with a **code sent by email** and/or **Google** (`worker/auth.ts`). It turns on by itself when one of them is
configured; until then the site is open to everybody, as it is locally and on other hosts.

- **Email**: Cloudflare dashboard → Compute → Email Service → Email Sending → *Onboard Domain*, preferably a subdomain
  used for nothing else (onboarding adds a strict DMARC record if there is none). Then set `EMAIL_FROM` in
  `wrangler.jsonc` to an address in it, e.g. `codigos@cine.example.com`. 3,000 emails a month are included in Workers Paid.
- **Google**: console.cloud.google.com → Google Auth Platform → create a client of type *Web application* with the redirect URI
  `https://podcast-movie-extractor.matiasjaure.workers.dev/auth/google/callback`, then
  `npx wrangler secret put GOOGLE_CLIENT_ID` and `npx wrangler secret put GOOGLE_CLIENT_SECRET`.
- **Admins**: `npx wrangler secret put ADMIN_EMAILS` (comma separated). They see who has signed in, under their account,
  and can edit or delete any analysis.

With accounts on, anybody can still see the board and open shared links. Analyzing, editing and lists take an account; lists
are private to theirs, and analyses are signed with the account's name. Stored per person: email, name, sign-in method,
number of sign-ins, first and last one. Codes last 10 minutes, work once and allow 5 attempts; there are limits on how many
are sent per address, per IP and per day.

### Any Docker host (Render, Railway, Fly.io, VPS)
Deploy the repo as a **Docker** service and set `TMDB_API_KEY` and the keys of the LLMs you use as environment variables.
The app listens on `$PORT`; health check: `/healthz`.

- **RAM**: Whisper `small` ≈ 1 GB, `medium` and `large-v3-turbo` ≈ 2–3 GB, `large-v3` ≈ 4–5 GB.
- **Speed (CPU)**: `large-v3-turbo` takes about 16% of the audio's length on 4 cores and telling the voices apart another 10%.
  With 4 cores or more both run at once, each with its share.
- Jobs run one at a time (queued) and live in memory, so keep a single instance.
- Serverless platforms (Vercel, Netlify functions) won't work: uploads are capped at a few MB and functions time out.

> ⚠️ Without accounts (see above), if the site is public and an LLM key is set on the server, anyone with the URL can spend your
> credits. Either keep the URL private, or leave that key unset on the server so each visitor enters their own in the form.

## Fixing and exploring the results
- Every movie shows the moment its title is said, highlighted, with the conversation around it. It is searched in the
  transcript itself, so it's there even when the quotes picked by the LLM don't include the title.
- **No es esta película** / **Identificar** on a card searches TMDB by title, title + year, or an IMDb / TMDB link. What the
  podcast said about the movie is kept. If the right movie already had a card, both are joined.
- **Agrupar con IA** makes groups from a request in plain words («agrupame el ranking de Fiorella», «por década»), in a list
  or an analysis. It shows them first and keeps the ones you want as tags; a ranking also keeps each movie's place. The
  same request can be written before analysing an episode.
- **Tags** split a list into subgroups. The analysis suggests some from how each movie comes up («top de Fio», «no la vieron»);
  add or remove them on each card, or create, rename and delete them above the cards. Filter by one or more, also in the map,
  or tick **Agrupar por tag**. Lists from before this can start with their themes as tags.
- **Orden**: as named in the podcast, title, year, opinion or TMDB rating. The Letterboxd CSV uses the same order.
- **Mapa de relaciones**: drag to move, pinch or Ctrl + wheel to zoom, **Pantalla completa** to explore it.

## Saved lists
| Where it runs | Storage |
|---|---|
| Cloudflare | SQLite inside the Worker's Durable Object (`worker/index.ts`). Browsing lists never wakes the container. |
| Local / Docker | SQLite file `data/lists.db` (`DATA_DIR` to move it; mount it as a volume in Docker). |

The two are separate. To move a list between them, open it and click **Exportar lista** (downloads a `.json` with all the
movie details), then use **Mis listas → Importar lista** on the other one. Importing always creates a new list.

API (same on both): `GET/POST /api/lists`, `GET/PUT/DELETE /api/lists/<id>`. A list is `{name, source, movies[]}`;
each movie keeps the full details, so saved lists don't need TMDB to be displayed again.

## Saved analyses
Stored next to the lists (table `analyses`). **Anybody who can open the site sees the board, including
transcripts**. Editing or deleting an analysis takes the account that made it or, without accounts, a key that only the
browser that started it has (in its localStorage), so clearing the browser's data makes the analysis read-only for good.

API (same on both): `GET /api/analyses`, `GET/PUT/DELETE /api/analyses/<id>` (the last two need the `X-Edit-Key` header),
`GET /api/analyses/<id>/transcript`. Without accounts, lists can be changed by anybody who can open the site.

## Letterboxd
Letterboxd's API is invite-only, so lists can't be created automatically. After processing, click
**Descargar CSV para Letterboxd**, then go to letterboxd.com/list/new → **Import** and upload it (matches by IMDb/TMDB id).

## Command line
```bash
python podcast_movies.py episodio.mp3        # -> out/episodio/{transcript.txt,movies.md,movies.csv,movies.json}
python podcast_movies.py episodio.mp3 --speakers "Fio, Calo"   # everybody who speaks
python podcast_movies.py transcript.txt      # skip transcription
```

## Tests
```bash
python -m unittest discover tests
```

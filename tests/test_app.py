"""Smoke tests with the slow/paid steps stubbed out. Run: python -m unittest"""
import io
import os
import sys
import time
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tempfile  # noqa: E402

os.environ.update(ANTHROPIC_API_KEY="test", TMDB_API_KEY="test", DATA_DIR=tempfile.mkdtemp())

import app as web  # noqa: E402
import podcast_import as pi  # noqa: E402
import podcast_movies as pm  # noqa: E402

EXTRACT = pm.extract_movies  # the real one, before tests stub it


DETAILS = {
    "id": 129, "title": "El viaje de Chihiro", "original_title": "千と千尋の神隠し", "release_date": "2001-07-20",
    "runtime": 125, "genres": [{"name": "Animación"}], "overview": "Una niña…", "vote_average": 8.54, "vote_count": 100,
    "poster_path": "/p.jpg", "production_countries": [{"name": "Japan"}], "original_language": "ja",
    "external_ids": {"imdb_id": "tt0245429"},
    "credits": {"crew": [{"name": "Hayao Miyazaki", "job": "Director", "department": "Directing"},
                         {"name": "Hayao Miyazaki", "job": "Screenplay", "department": "Writing"},
                         {"name": "Hayao Miyazaki", "job": "Writer", "department": "Writing"}],
                "cast": [{"name": "Rumi Hiiragi"}]},
    "videos": {"results": [{"site": "YouTube", "type": "Teaser", "key": "t"},
                           {"site": "YouTube", "type": "Trailer", "key": "abc", "official": True}]},
}


class FakeTmdb:
    def __init__(self, key):
        pass

    def search(self, title, year):
        return {"id": 129}

    def details(self, tmdb_id):
        return DETAILS


class AppTest(unittest.TestCase):
    def setUp(self):
        pm.transcribe = lambda audio, model, progress=None: "hablamos de Chihiro"
        pm.extract_movies = lambda t, progress=None, api_key=None: [
            {"title_original": "Spirited Away", "title_mentioned": "Chihiro", "year": 2001, "context": "c"}]
        pm.Tmdb = FakeTmdb
        pm.check_anthropic_key = lambda key=None: None
        pm.check_tmdb_key = lambda key: None
        self.client = web.app.test_client()

    def test_parse_json_array(self):
        self.assertEqual(pm.parse_json_array('ok [{"a": 1}] done'), [{"a": 1}])
        self.assertEqual(pm.parse_json_array("no json"), [])

    def test_mp3_upload_end_to_end(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        r = self.client.post("/api/jobs", data={"file": (io.BytesIO(b"x"), "ep.mp3")})
        self.assertEqual(r.status_code, 200)
        job_id = r.get_json()["id"]
        for _ in range(50):
            s = self.client.get(f"/api/jobs/{job_id}").get_json()
            if s["state"] != "running":
                break
            time.sleep(0.1)
        self.assertEqual(s["state"], "done", s)
        m = s["movies"][0]
        self.assertEqual(m["imdb_url"], "https://www.imdb.com/title/tt0245429/")
        self.assertEqual(m["directors"], ["Hayao Miyazaki"])
        self.assertEqual(m["writers"], ["Hayao Miyazaki"])  # deduplicated
        self.assertEqual(m["rating"], 8.5)
        self.assertEqual(m["poster_url"], "https://image.tmdb.org/t/p/w342/p.jpg")
        self.assertEqual(m["trailer_url"], "https://www.youtube.com/watch?v=abc")  # official trailer wins
        self.assertEqual(m["mentioned_as"], "Chihiro")
        csv = self.client.get(f"/files/{job_id}/movies.csv").data.decode()
        self.assertIn("tt0245429", csv)

    def test_lists_crud(self):
        movie = pm.movie_from_tmdb(DETAILS, "Chihiro").to_dict()
        r = self.client.post("/api/lists", json={"name": "  Episodio 1 ", "source": "ep1", "movies": [movie]})
        self.assertEqual(r.status_code, 201)
        list_id = r.get_json()["id"]

        lists = self.client.get("/api/lists").get_json()["lists"]
        self.assertEqual([(l["id"], l["name"], l["count"]) for l in lists], [(list_id, "Episodio 1", 1)])
        self.assertEqual(lists[0]["posters"], [movie["poster_url"]])

        full = self.client.get(f"/api/lists/{list_id}").get_json()
        self.assertEqual(full["movies"][0]["directors"], ["Hayao Miyazaki"])
        self.assertEqual(full["source"], "ep1")

        self.assertEqual(self.client.put(f"/api/lists/{list_id}", json={"name": "Renombrada", "movies": []}).status_code, 200)
        full = self.client.get(f"/api/lists/{list_id}").get_json()
        self.assertEqual((full["name"], full["movies"]), ("Renombrada", []))

        self.assertEqual(self.client.delete(f"/api/lists/{list_id}").status_code, 200)
        self.assertEqual(self.client.get(f"/api/lists/{list_id}").status_code, 404)

    def test_lists_validation(self):
        self.assertEqual(self.client.post("/api/lists", json={"name": "", "movies": []}).status_code, 400)
        self.assertEqual(self.client.post("/api/lists", json={"name": "x", "movies": "nope"}).status_code, 400)
        self.assertEqual(self.client.post("/api/lists", json={"name": "x" * 121, "movies": []}).status_code, 400)
        self.assertEqual(self.client.put("/api/lists/missing", json={"name": "x"}).status_code, 404)

    def test_extract_uses_haiku_and_reports_truncation(self):
        import anthropic
        from types import SimpleNamespace as NS
        calls = []

        class FakeClient:
            def __init__(self, api_key=None):
                self.messages = self

            def create(self, **kw):
                calls.append(kw)
                text = '[{"title_original": "Coco", "title_mentioned": "Coco", "year": 2017, "context": "c"}]'
                return NS(stop_reason=self.stop, content=[NS(type="text", text=text)])

        real_extract, real_client = EXTRACT, anthropic.Anthropic
        anthropic.Anthropic = FakeClient
        try:
            FakeClient.stop = "end_turn"
            self.assertEqual(real_extract("hablamos de Coco")[0]["title_original"], "Coco")
            self.assertEqual(calls[0]["model"], "claude-haiku-5-5")
            self.assertGreaterEqual(calls[0]["max_tokens"], 16000)
            FakeClient.stop = "max_tokens"
            with self.assertRaisesRegex(RuntimeError, "se cortó"):
                real_extract("hablamos de Coco")
        finally:
            anthropic.Anthropic = real_client

    def test_rejects_swapped_keys(self):
        for ak, tk in (("eyJhbGciOi.tmdb", "x"), ("sk-ant-api03-x", "sk-ant-api03-abc")):
            r = self.client.post("/api/jobs", data={"file": (io.BytesIO(b"x"), "ep.mp3"),
                                                    "anthropic_api_key": ak, "tmdb_api_key": tk})
            self.assertEqual(r.status_code, 400)
            self.assertIn("cambiadas", r.get_json()["error"])

    def test_bad_key_fails_before_job_starts(self):
        import urllib.error
        import anthropic
        import httpx2 as httpx

        def bad_anthropic(key=None):
            req = httpx.Request("GET", "https://api.anthropic.com/v1/models/x")
            raise anthropic.AuthenticationError("bad", response=httpx.Response(401, request=req), body=None)

        def bad_tmdb(key):
            raise urllib.error.HTTPError("https://api.themoviedb.org/3/authentication", 401, "no", {}, None)

        transcribed = []
        pm.transcribe = lambda *a, **k: transcribed.append(1) or ""
        pm.check_anthropic_key = bad_anthropic
        r = self.client.post("/api/check-keys", data={"anthropic_api_key": "sk-ant-api03-bad"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("Anthropic rechazó", r.get_json()["error"])
        r = self.client.post("/api/jobs", data={"file": (io.BytesIO(b"x"), "ep.mp3")})
        self.assertEqual(r.status_code, 400)

        pm.check_anthropic_key = lambda key=None: None
        pm.check_tmdb_key = bad_tmdb
        r = self.client.post("/api/check-keys", data={})
        self.assertEqual(r.status_code, 400)
        self.assertIn("TMDB rechazó", r.get_json()["error"])
        self.assertEqual(transcribed, [])

        pm.check_tmdb_key = lambda key: None
        self.assertEqual(self.client.post("/api/check-keys", data={}).get_json(), {"ok": True})

    def test_friendly_auth_error(self):
        import anthropic
        import httpx2 as httpx
        req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        err = anthropic.AuthenticationError("bad", response=httpx.Response(401, request=req), body=None)
        self.assertIn("console.anthropic.com", web.friendly_error(err))

    def test_retry_reuses_transcript(self):
        calls = []
        pm.transcribe = lambda audio, model, progress=None: calls.append(1) or "hablamos de Chihiro"
        audio = f"same audio bytes {time.time()}".encode()  # unique: the cache outlives the test run
        for _ in range(2):
            job_id = self.client.post("/api/jobs", data={"file": (io.BytesIO(audio), "ep.mp3")}).get_json()["id"]
            for _ in range(50):
                if self.client.get(f"/api/jobs/{job_id}").get_json()["state"] != "running":
                    break
                time.sleep(0.1)
        self.assertEqual(len(calls), 1)

    def test_config(self):
        self.assertEqual(self.client.get("/api/config").get_json(), {"keys_on_server": True})

    def test_rejects_unknown_extension(self):
        r = self.client.post("/api/jobs", data={"file": (io.BytesIO(b"x"), "evil.exe")})
        self.assertEqual(r.status_code, 400)

    def wait(self, job_id):
        for _ in range(50):
            s = self.client.get(f"/api/jobs/{job_id}").get_json()
            if s["state"] != "running":
                return s
            time.sleep(0.1)
        self.fail("job still running")

    def test_import_job_downloads_once_and_removes_audio(self):
        url, urls = f"https://cdn.example/{time.time()}.mp3", []

        def fake_download(u, dest, max_mb, progress=None):
            urls.append(u)
            dest.write_bytes(b"audio")
        with mock.patch.object(pi, "download", fake_download):
            for _ in range(2):
                r = self.client.post("/api/jobs", data={"episode_url": url, "episode_name": "277: ¿Título?"})
                job_id = r.get_json()["id"]
                s = self.wait(job_id)
                self.assertEqual((s["state"], s["name"]), ("done", "277: ¿Título?"), s)
        self.assertEqual(urls, [url])  # the second run used the cached transcript
        self.assertEqual(list((web.ROOT / job_id).glob("*.mp3")), [])

    def test_import_job_blocks_internal_address(self):
        r = self.client.post("/api/jobs", data={"episode_url": "http://127.0.0.1:1/a.mp3"})
        s = self.wait(r.get_json()["id"])
        self.assertEqual((s["state"], s["status"]), ("error", "Ese enlace apunta a una dirección no permitida."))
        r = self.client.post("/api/jobs", data={"episode_url": "file:///etc/passwd"})
        self.assertEqual(r.status_code, 400)

    def test_episodes_route_errors(self):
        for body in ({}, [], {"url": 3}, {"url": " "}, {"url": "http://localhost/feed"},
                     {"url": "https://open.spotify.com/show/0kDiyuvAenuLfFmXMcJxeq"}, {"url": "http://["}):
            r = self.client.post("/api/episodes", json=body)
            self.assertEqual(r.status_code, 400, body)
            self.assertTrue(r.get_json()["error"])


if __name__ == "__main__":
    unittest.main()

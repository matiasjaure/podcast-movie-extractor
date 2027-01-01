"""Smoke tests with the slow/paid steps stubbed out. Run: python -m unittest"""
import io
import json
import os
import sys
import time
import unittest
from datetime import datetime, timezone
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tempfile  # noqa: E402
import threading  # noqa: E402

os.environ.update(ANTHROPIC_API_KEY="test", TMDB_API_KEY="test", DATA_DIR=tempfile.mkdtemp())

import app as web  # noqa: E402
import podcast_import as pi  # noqa: E402
import faster_whisper.audio  # noqa: E402
import podcast_movies as pm  # noqa: E402

web.ROOT = Path(tempfile.mkdtemp())  # transcripts cached by an earlier run must not leak in
web.TRANSCRIPTS, web.IMPORTS = web.ROOT / "transcripts", web.ROOT / "imports"

CHOOSE = pm.choose
TMDB = pm.Tmdb  # the real one, before tests stub it
DECODE = faster_whisper.audio.decode_audio
EXTRACT, RELATE, NAME, TMDB = pm.extract_movies, pm.relate_movies, pm.name_voices, pm.Tmdb  # the real ones, before tests stub them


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

    def search(self, title, year=None):
        return [DETAILS]

    def releases(self, day):
        return []

    def details(self, tmdb_id):
        return DETAILS


class AppTest(unittest.TestCase):
    def setUp(self):
        import faster_whisper.audio
        faster_whisper.audio.decode_audio = lambda path: []
        pm.transcribe = lambda audio, model, progress=None, **_: [[[0, 1, "hablamos"], [1, 2, "de"], [2, 3, "Chihiro"]]]
        pm.diarize = lambda audio, progress=None: [[0, 3, 0]]
        pm.PARALLEL_CORES = 999  # the stubs only exist in this process
        pm.name_voices = lambda transcript, llm=None: transcript
        pm.extract_movies = lambda t, progress=None, llm=None, day="": [
            {"title_original": "Spirited Away", "title_mentioned": "Chihiro", "year": 2001, "context": "c"}]
        pm.relate_movies = lambda movies, transcript, llm=None: None
        pm.Tmdb = FakeTmdb
        pm.choose = lambda items, options, llm, when: {}  # keeps the best scored ones
        pm.Llm.check = lambda llm: None
        pm.check_tmdb_key = lambda key: None
        self.client = web.app.test_client()

    def claude(self, *answers, stop="end_turn"):
        """Replaces the Anthropic client; returns the list of calls it receives."""
        import anthropic
        from types import SimpleNamespace as NS
        calls, queue, real = [], list(answers), anthropic.Anthropic

        class FakeClient:
            def __init__(self, api_key=None, max_retries=2):
                self.messages = self

            def stream(self, **kw):
                calls.append(kw)
                answer = mock.MagicMock()
                answer.__enter__.return_value.get_final_message = lambda: NS(stop_reason=stop, usage=NS(input_tokens=1000, output_tokens=2000), content=[NS(type="text", text=json.dumps(queue.pop(0)))])
                return answer

        anthropic.Anthropic = FakeClient
        self.addCleanup(setattr, anthropic, "Anthropic", real)
        return calls

    def test_quotes_come_from_the_transcript(self):
        f = pm.QuoteFinder("[0:00:05] Hola a todos\n[0:12:34] la verdad, Coco me hizo\n[0:12:40] llorar muchísimo ayer")
        self.assertEqual(f.find("Coco me hizo llorar muchisimo"), None)  # only 4 words in a row match
        self.assertEqual(f.find("La verdad Coco me hizo LLORAR un montón"),
                         {"time": "0:12:34", "speaker": "", "quote": "la verdad, Coco me hizo llorar muchísimo ayer"})
        self.assertIsNone(f.find("una frase que nadie dijo jamás en el programa"))
        self.assertEqual(pm.QuoteFinder("uno dos tres cuatro cinco").find("uno dos tres cuatro cinco")["time"], "")
        self.assertEqual(pm.timestamp(3725.9), "1:02:05")

    def test_mentions_always_show_where_the_title_is_said(self):
        t = ("[0:00:01] Fio: ¿Y ustedes qué vieron en el verano?\n[0:00:05] Calo: Amarga Navidad, la de Almodóvar.\n"
             "[0:00:09] Fio: Yo la he visto, es muy buena, me gusta mucho.\n[0:00:14] Calo: Después está Prime Time, que es rarísima.\n"
             "[0:00:20] Fio: Tony Gilroy hizo una. " + "bla " * 80 + "Vimos Tony anoche, qué lindo que es verla.")
        f = pm.QuoteFinder(t, {"Fio", "Calo"})
        named, opinion = f.mentions(["Amarga Navidad"], ["Yo la he visto, es muy buena"])  # the model quoted only the opinion
        self.assertEqual((named["time"], named["speaker"], named["said"]), ("0:00:05", "Calo", "Amarga Navidad,"))
        self.assertEqual(named["before"], [{"speaker": "Fio", "text": "¿Y ustedes qué vieron en el verano?"}])
        self.assertEqual(named["after"][0]["speaker"], "Fio")
        self.assertEqual((opinion["said"], opinion["speaker"]), ("", "Fio"))
        self.assertEqual(f.mentions(["primetime"], [])[0]["said"], "Prime Time,")
        self.assertEqual(f.mentions(["Amarga Navidat"], [])[0]["said"], "Amarga Navidad,")  # nearly the same
        self.assertIn("Vimos Tony", f.mentions(["Tony"], ["qué lindo que es verla"])[0]["quote"])  # not Tony Gilroy
        self.assertEqual(f.mentions(["Otra Cosa"], ["frase inventada del todo por el modelo"]), [])

    def test_relate_movies(self):
        movies = [pm.Movie("A", tmdb_id=1), pm.Movie("B", tmdb_id=2), pm.Movie("?", matched=False)]
        self.claude({"themes": [{"name": "duelo", "movies": [1, 2, 9], "why": "w"},
                                {"name": "solo", "movies": [1, 3], "why": "w"}],  # 3 isn't a matched movie
                     "tags": [{"name": " top  de Fio", "movies": [2, 1, 8]}, {"name": "Top de fio", "movies": [1, 2]},
                              {"name": "sola", "movies": [1]}],
                     "links": [{"a": 1, "b": 2, "kind": "podcast", "why": "x"},
                               {"a": 2, "b": 1, "kind": "podcast", "why": "repetida"},
                               {"a": 1, "b": 1, "kind": "saga", "why": "x"}, {"a": 1, "b": 7, "kind": "saga", "why": "x"}]})
        RELATE(movies, "t")
        self.assertEqual([m.themes for m in movies], [[{"name": "duelo", "why": "w"}]] * 2 + [[]])
        self.assertEqual([m.tags for m in movies], [["top de Fio"], ["top de Fio"], []])
        self.assertEqual([m.relations for m in movies], [[{"to": 2, "kind": "podcast", "why": "x"}], [], []])

    MOVIES = [{"title": "Alien", "directors": ["Ridley Scott"], "tags": ["Top de Fio"], "context": "Fio la ama",
               "opinions": [{"speaker": "Fio", "sentiment": 1, "says": "la ama"}],
               "mentions": [{"time": "0:01:00", "speaker": "Fio", "quote": "mi número dos es Alien", "after": [{"speaker": "Calo", "text": "¡qué bien!"}]}]},
              {"title": "", "mentioned_as": "el brutalista", "matched": False}, {"title": "Dune"}]

    def test_group_movies(self):
        prompts = self.claude({"note": " Falta el tercero. ", "groups": [
            {"name": " top  de fio ", "movies": [{"movie": 1, "position": 2}, {"movie": 3, "position": 0}, {"movie": 2, "position": 1},
                                                 {"movie": 1, "position": 5}, {"movie": 9, "position": 1}]},
            {"name": "TOP de Fio", "movies": [{"movie": 3, "position": -4}]},
            {"name": "nadie", "movies": [{"movie": 0, "position": 1}]}, {"name": " ", "movies": [{"movie": 1, "position": 1}]}]})
        got = pm.group_movies(self.MOVIES, "el ranking de Fiorella", llm=pm.Llm())
        self.assertEqual(got, {"note": "Falta el tercero.", "groups": [{"name": "Top de Fio", "movies": [
            {"index": 1, "position": 1}, {"index": 0, "position": 2}, {"index": 2, "position": 0}]}]})
        for text in ("el ranking de Fiorella", "1. Alien", "De: Ridley Scott", "2. el brutalista", "mi número dos es Alien / Calo: ¡qué bien!", "Opinión de Fio"):
            self.assertIn(text, prompts[0]["messages"][0]["content"])
        self.assertNotIn("Países", prompts[0]["messages"][0]["content"])  # nothing known, nothing said

    def test_group_route_changes_nothing_and_explains_errors(self):
        def ask(**body):
            return self.client.post("/api/group", json={"movies": self.MOVIES, "request": "por década", "llm": pm.EXTRACT_MODEL} | body)
        answer = {"note": "n", "groups": []}
        prompts = self.claude(answer, answer)
        r = ask(transcript="[0:00:01] Fio: hola")
        self.assertEqual((r.status_code, r.get_json()["groups"], r.get_json()["note"]), (200, [], "n"))
        self.assertGreater(r.get_json()["cost"], 0)
        self.assertIn("Fio: hola", prompts[0]["messages"][0]["content"])
        self.assertNotIn("mi número dos", prompts[0]["messages"][0]["content"])  # it is in the transcript already
        self.assertEqual(ask(movies=[{"mentions": [{"quote": "x"}], "opinions": [{}], "tags": None}]).status_code, 200)  # an odd imported list
        for bad in ({"request": " "}, {"movies": []}, {"movies": ["x"]}, {"movies": None}, {"llm": "otro"}, {"llm_api_key": "eyJx"}):
            r = ask(**bad)
            self.assertEqual(r.status_code, 400, bad)
            self.assertTrue(r.get_json()["error"])
        self.assertEqual(self.client.post("/api/group", data="x").status_code, 400)
        with mock.patch.object(pm, "group_movies", side_effect=RuntimeError("se cortó")):
            self.assertEqual(ask().status_code, 502)

    def test_groups_asked_for_with_the_analysis(self):
        src = Path(tempfile.mkdtemp()) / "t.txt"
        src.write_text("hola")

        def run(**k):
            warnings = []
            return pm.run_pipeline(src, src.parent / "out", warn=warnings.append, grouping="el ranking de Fio", **k), warnings
        found = {"groups": [{"name": "ranking de Fio", "movies": [{"index": 0, "position": 3}]}], "note": ""}
        with mock.patch.object(pm, "group_movies", return_value=found) as asked:
            (movie,), warnings = run()
        self.assertEqual((movie.tags, movie.ranks, warnings), (["ranking de Fio"], {"ranking de Fio": 3}, []))
        self.assertEqual(asked.call_args.args[1:3], ("el ranking de Fio", "hola"))
        with mock.patch.object(pm, "group_movies", return_value={"groups": [], "note": "No hay ranking."}):
            self.assertEqual(run()[1], ["No se armaron los grupos que pediste. No hay ranking."])
        with mock.patch.object(pm, "group_movies", side_effect=RuntimeError):
            (movie,), warnings = run()
        self.assertEqual((movie.title, len(warnings)), ("El viaje de Chihiro", 1))

    def test_relations_failure_keeps_the_movies(self):
        def boom(*a):
            raise RuntimeError("x")
        pm.relate_movies = boom
        warnings = []
        src = Path(tempfile.mkdtemp()) / "t.txt"
        src.write_text("hola")
        movies = pm.run_pipeline(src, src.parent / "out", warn=warnings.append)
        self.assertEqual((len(movies), len(warnings)), (1, 1))

    def test_same_movie_under_two_names_is_merged(self):
        def op(who, score, says):
            return {"speaker": who, "sentiment": score, "says": says}
        item = {"title_mentioned": "Chihiro", "context": "c", "opinions": [op("Fio", 1, "a")],
                "mentions": [{"time": "", "speaker": "Fio", "quote": "a"}]}
        other = item | {"title_mentioned": "El viaje", "opinions": [op("Fio", 0.5, "b"), op("Calo", -0.25, "c")],
                        "mentions": [{"time": "", "speaker": "Calo", "quote": "b"}]}
        (m,) = pm.resolve([item, other], FakeTmdb(""))
        self.assertEqual(m.opinions, [op("Fio", 0.75, "a b"), op("Calo", -0.25, "c")])
        self.assertEqual((m.sentiment, len(m.mentions)), (0.25, 2))
        self.assertIsNone(pm.overall([]))

    def test_the_right_movie_among_the_candidates(self):
        def film(id_, title, day, votes=100, original=None):
            return {"id": id_, "title": title, "original_title": original or title, "release_date": day, "vote_count": votes}
        old, new = film(1, "Michael", "1996-12-25", 700), film(2, "Michael", "2026-04-22", 4900)
        templo = film(3, "28 años después: El templo de los huesos", "2026-01-14", 2000, "28 Years Later: The Bone Temple")
        years = film(4, "28 años después", "2025-06-18", 5000, "28 Years Later")
        faust, beast = film(5, "Megalópolis", "2024-09-25", 900), film(6, "Behemoth!", "2026-10-01", 50)
        band = film(7, "Nirvanna the Band the Show the Movie", "2026-02-01", 80)

        class Films(FakeTmdb):
            def search(self, title, year=None):
                return {"Michael": [old, new], "The Bone Temple": [templo], "28 Years Later": [years, templo],
                        "Megalopolis": [faust], "The Band The Show The Movie": [band]}.get(title, [])

            def releases(self, day):
                return [new, beast, templo]
        items = [{"title_mentioned": "Michael", "title_original": "Michael", "year": 1996},
                 {"title_mentioned": "The Bone Temple", "title_original": "28 Years Later", "year": 2025},
                 {"title_mentioned": "Begemoth", "title_original": "Megalopolis", "year": 2024},
                 {"title_mentioned": "Nirvana The Band The Show The Movie", "title_original": None, "year": None},
                 {"title_mentioned": "Otra cosa", "title_original": None, "year": None}]
        got = pm.match(items, Films(""), day="2026-12-24")
        self.assertEqual([f and f["id"] for f, _ in got], [2, 3, 6, 7, None])
        # Talking about it in 1997, it's the other one.
        self.assertEqual(pm.match(items[:1], Films(""), day="1997-02-01")[0][0]["id"], 1)

        pm.choose = CHOOSE  # now the model has the last word, and a second search
        self.addCleanup(setattr, pm, "choose", CHOOSE)
        pick = lambda movie, choice, sure="si", search=None: {"movie": movie, "choice": choice, "sure": sure, "search": search}  # noqa: E731
        calls = self.claude({"picks": [pick(1, 2), pick(2, 1, "no"), pick(3, 0), pick(5, 0, "no", "Megalopolis"), pick(9, 1), pick(4, 99)]},
                            {"picks": [pick(1, 1, "no")]})
        got = pm.match(items, Films(""), llm=pm.Llm("claude-haiku-5-5", "k"), day="2026-12-24")
        self.assertEqual([(f and f["id"], sure) for f, sure in got], [(1, True), (3, False), (None, True), (7, True), (5, False)])
        self.assertIn("Fecha del episodio: 2026-12-24", calls[0]["messages"][0]["content"])
        self.claude()  # it fails: the best scored ones stay
        self.assertEqual(pm.match(items[:1], Films(""), llm=pm.Llm("claude-haiku-5-5", "k"), day="2026-12-24")[0][0]["id"], 2)

    def test_order_of_appearance_is_kept(self):
        class TwoFilms(FakeTmdb):
            def search(self, title, year=None):
                return [{"id": len(title), "title": title}]

            def details(self, tmdb_id):
                return DETAILS | {"id": tmdb_id, "title": "x" * tmdb_id}
        movies = pm.resolve([{"title_mentioned": n, "context": "", "mentions": []} for n in ("bbb", "a", "bbb")], TwoFilms(""))
        self.assertEqual({m.tmdb_id: m.order for m in movies}, {3: 1, 1: 2})  # first time each was named

    def test_lookup_by_title_year_or_link(self):
        calls = []

        def get(self, path, **params):
            calls.append((path, params.get("query"), params.get("year")))
            hit = {"id": 7, "title": "Duna", "original_title": "Dune", "release_date": "1984-12-14", "poster_path": "/d.jpg"}
            if path.startswith("/movie/404"):
                raise web.urllib.error.HTTPError("https://api.themoviedb.org/3/movie/404", 404, "no", {}, None)
            return hit if path.startswith("/movie/") else {"results": [hit], "movie_results": [hit]}
        with mock.patch.object(TMDB, "get", get):
            tmdb = TMDB("k")
            for query, expected in {
                "Dune 1984": [("/search/movie", "Dune", "1984"), ("/search/movie", "Dune 1984", None)],
                "1917": [("/search/movie", "1917", None)],
                "https://www.themoviedb.org/movie/841-dune?language=es": [("/movie/841", None, None)],
                "https://www.imdb.com/es/title/tt0087182/": [("/find/tt0087182", None, None)],
            }.items():
                calls.clear()
                (found,) = tmdb.lookup(query)  # the same film twice is listed once
                self.assertEqual(calls, expected)
            self.assertEqual((found["tmdb_id"], found["year"], found["poster_url"]),
                             (7, "1984", "https://image.tmdb.org/t/p/w92/d.jpg"))
            self.assertEqual(tmdb.lookup("https://www.themoviedb.org/movie/404"), [])

    def test_tmdb_routes(self):
        with mock.patch.object(FakeTmdb, "lookup", lambda self, q: [{"tmdb_id": 129}], create=True):
            r = self.client.post("/api/tmdb/search", json={"query": " Chihiro "})
            self.assertEqual(r.get_json(), {"results": [{"tmdb_id": 129}]})
            self.assertEqual(self.client.post("/api/tmdb/search", json={"query": ""}).get_json(), {"results": []})
        film = self.client.post("/api/tmdb/movie", json={"tmdb_id": 129}).get_json()
        self.assertEqual((film["title"], film["imdb_url"]), ("El viaje de Chihiro", "https://www.imdb.com/title/tt0245429/"))
        self.assertEqual(self.client.post("/api/tmdb/movie", json=[1]).status_code, 400)
        with mock.patch.dict(os.environ, {"TMDB_API_KEY": ""}):
            self.assertIn("clave de TMDB", self.client.post("/api/tmdb/search", json={"query": "x"}).get_json()["error"])

    def test_words_are_given_to_voices(self):
        words = [[[0, 1, "hola"], [1, 2, "Calo"], [2.1, 3, "hola"], [3, 4, "Fio"]], [[61, 62, "sigo"], [62, 63, "yo"]]]
        turns = [[0, 2, 7], [2.2, 50, 3], [60, 70, 7]]
        self.assertEqual(pm.label_words(words, turns),
                         "[0:00:00] Voz 1: hola Calo\n[0:00:02] Voz 2: hola Fio\n[0:01:01] Voz 1: sigo yo")
        self.assertEqual(pm.label_words(words[1:], []), "[0:01:01] sigo yo")

    def test_voices_get_names(self):
        t = "[0:00:00] Voz 1: soy Fio\n[0:00:02] Voz 2: hola, dijo Voz 1: chau\n[0:00:03] Voz 10: hola"
        self.claude({"voices": [{"voice": 1, "name": "fio"}, {"voice": 2, "name": None}, {"voice": 99, "name": "X"}]})
        self.assertEqual(NAME(t), t.replace("] Voz 1:", "] fio:"))  # only the label, not the text
        self.assertEqual(NAME("[0:00:00] Fio: hola"), "[0:00:00] Fio: hola")
        self.assertEqual(pm.clean_names([" Fio ", "", "Ca:lo", "Fio"]), ["Fio", "Ca lo"])

    def test_pieces_of_a_person_are_joined(self):
        import numpy
        a, b, jingle = numpy.eye(3)
        prints = {7: (900, a), 1: (50, .8 * a + .6 * b), 3: (800, 30 * b), 4: (30, .3 * a + .95 * b), 9: (5, jingle)}
        got = pm.same_people(prints)
        self.assertEqual(got[1], got[7])
        self.assertEqual(got[3], got[4])
        self.assertEqual(len(set(got.values())), 3)  # the jingle doesn't make the two people one
        self.assertEqual(pm.same_people({}), {})

        class Extractor:  # the "voiceprint" is the loudness: three levels stand for three voices
            create_stream = lambda self: mock.Mock(accept_waveform=lambda rate, x: setattr(self, "x", x))  # noqa: E731
            is_ready = lambda self, stream: True  # noqa: E731
            compute = lambda self, stream: numpy.eye(3)[round(float(self.x.mean()))]  # noqa: E731
        audio = numpy.repeat([0, 1, 0, 2], 10 * pm.RATE)
        turns = [[0, 10, 5], [10, 20, 6], [20, 30, 8], [30, 31, 2]]
        self.assertEqual(pm.join_voices(audio, turns, Extractor()), [[0, 10, 5], [10, 20, 6], [20, 30, 5]])  # and no crumbs
        self.assertEqual(pm.join_voices(audio, turns[3:], Extractor()), turns[3:])
        self.assertEqual(pm.join_voices(audio, [], Extractor()), [])

    def test_quotes_and_opinions_keep_their_speaker(self):
        t = ("[0:00:01] Fio: a mí Coco me hizo llorar muchísimo la verdad ¿a vos?\n"
             "[0:00:09] Calo: no, para nada\n[0:00:12] Fio: qué raro")
        self.assertEqual(pm.speakers_in(t), {"Fio", "Calo"})
        self.assertEqual(pm.speakers_in("Dijo: hola\nFio: a\nFio: b\nFio: c"), {"Fio"})  # plain .txt
        q = pm.QuoteFinder(t, {"Fio", "Calo"}).find("Coco me hizo llorar muchísimo la verdad ¿a vos? no, para nada")
        self.assertEqual((q["speaker"], q["quote"]), ("Fio", "Coco me hizo llorar muchísimo la verdad ¿a vos?"))
        self.claude({"movies": [{"title_original": "Coco", "title_mentioned": "Coco", "year": 2017, "context": "c", "quotes": [],
                                 "opinions": [{"speaker": "Fio", "sentiment": 0.9, "says": "s"},
                                              {"speaker": "Inventado", "sentiment": -1, "says": "s"}]}]})
        self.assertEqual([o["speaker"] for o in EXTRACT(t)[0]["opinions"]], ["Fio", ""])

    def test_failed_voice_separation_keeps_the_transcript(self):
        def boom(*a):
            raise RuntimeError("x")
        pm.diarize = boom
        warnings, out = [], Path(tempfile.mkdtemp())
        pm.run_pipeline(Path("ep.mp3"), out, warn=warnings.append)
        self.assertEqual((out / "transcript.txt").read_text(), "[0:00:00] hablamos de Chihiro")
        self.assertEqual(len(warnings), 1)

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
        coco = {"title_original": "Coco", "title_mentioned": "Coco", "year": 2017, "context": "c",
                "quotes": ["ayer hablamos de Coco y lloramos", "esto no se dijo nunca en el podcast"],
                "opinions": [{"speaker": None, "sentiment": 3, "says": "r"}]}
        calls = self.claude({"movies": [coco]})
        (m,) = EXTRACT("[0:00:01] ayer hablamos de Coco y lloramos")
        self.assertEqual((m["title_original"], m["opinions"][0]["sentiment"]), ("Coco", 1))
        self.assertEqual(m["mentions"], [{"time": "0:00:01", "speaker": "", "quote": "ayer hablamos de Coco y lloramos",
                                          "said": "Coco", "before": [], "after": []}])
        self.assertEqual(calls[0]["model"], "claude-haiku-5-5")
        self.assertGreaterEqual(calls[0]["max_tokens"], 16000)
        self.claude({"movies": []}, stop="max_tokens")
        with self.assertRaisesRegex(RuntimeError, "se cortó"):
            EXTRACT("hablamos de Coco")

    def test_rejects_swapped_keys(self):
        for ak, tk in (("eyJhbGciOi.tmdb", "x"), ("sk-ant-api03-x", "sk-ant-api03-abc")):
            r = self.client.post("/api/jobs", data={"file": (io.BytesIO(b"x"), "ep.mp3"),
                                                    "llm_api_key": ak, "tmdb_api_key": tk})
            self.assertEqual(r.status_code, 400)
            self.assertIn("cambiadas", r.get_json()["error"])

    def test_bad_key_fails_before_job_starts(self):
        import urllib.error
        import anthropic
        import httpx2 as httpx

        def bad_anthropic(llm):
            req = httpx.Request("GET", "https://api.anthropic.com/v1/models/x")
            raise anthropic.AuthenticationError("bad", response=httpx.Response(401, request=req), body=None)

        def bad_tmdb(key):
            raise urllib.error.HTTPError("https://api.themoviedb.org/3/authentication", 401, "no", {}, None)

        transcribed = []
        pm.transcribe = lambda *a, **k: transcribed.append(1) or ""
        pm.Llm.check = bad_anthropic
        r = self.client.post("/api/check-keys", data={"llm_api_key": "sk-ant-api03-bad"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("Anthropic rechazó", r.get_json()["error"])
        r = self.client.post("/api/jobs", data={"file": (io.BytesIO(b"x"), "ep.mp3")})
        self.assertEqual(r.status_code, 400)

        pm.Llm.check = lambda llm: None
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

    def test_voices_apart_while_transcribing(self):
        import numpy
        import faster_whisper.audio
        faster_whisper.audio.decode_audio = lambda path: numpy.zeros(16000, "float32")
        pm.PARALLEL_CORES = 1
        real, seen = pm.Diarizer.CHILD, []
        self.addCleanup(setattr, pm.Diarizer, "CHILD", real)

        def listen(child):
            pm.Diarizer.CHILD = child
            return pm.listen(Path("x.mp3"), "m", Path(tempfile.mkdtemp()), lambda *a, **k: seen.append(a), warnings.append)
        warnings = []
        text = listen("import time; print('chatter'); print('@0.5', flush=True); time.sleep(.9); print('@[[0, 2, 0], [2, 3, 1]]')")
        self.assertEqual(text, "[0:00:00] Voz 1: hablamos de\n[0:00:02] Voz 2: Chihiro")
        self.assertIn(("Distinguiendo las voces… 50%", "voices", 0.5), seen)
        self.assertEqual(warnings, [])
        self.assertEqual(listen("raise SystemExit(3)"), "[0:00:00] hablamos de Chihiro")  # still useful without them
        self.assertEqual(len(warnings), 1)

        started = []
        real_close = pm.Diarizer.close
        self.addCleanup(setattr, pm.Diarizer, "close", real_close)
        pm.Diarizer.close = lambda d: (real_close(d), started.append(d))
        pm.transcribe = mock.Mock(side_effect=RuntimeError("x"))
        with self.assertRaises(RuntimeError):
            listen("import time; time.sleep(60)")
        self.assertIsNotNone(started[0].process.returncode)  # not left running

    def cloud(self, answer):
        """Stands in for Speech in worker/index.ts. `answer(audio samples, number of the request)` -> (status, segments)."""
        import base64, io, numpy  # noqa: E401
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        count = iter(range(999))

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = base64.b64decode(self.rfile.read(int(self.headers["Content-Length"])))
                status, segments = answer(DECODE(io.BytesIO(body)), next(count))
                self.send_response(status)
                self.end_headers()
                self.wfile.write(json.dumps({"segments": segments}).encode())

            def log_message(self, *a):
                pass
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        for patch in (mock.patch.object(pm, "CLOUD_URL", f"http://127.0.0.1:{server.server_port}/"), mock.patch.object(pm.time, "sleep")):
            patch.start()
            self.addCleanup(patch.stop)
        # 5 minutes of noise with a silence at 1:50 and another at 3:45
        audio = numpy.random.default_rng(1).normal(0, .1, 300 * pm.RATE).astype("float32")
        for second in (110, 225):
            audio[second * pm.RATE:(second + 1) * pm.RATE] = 0
        return audio

    def test_cloud_pieces_are_cut_in_silences_and_put_together_in_order(self):
        lengths = {}

        def answer(audio, n):
            lengths[round(len(audio) / pm.RATE, 1)] = n
            if n == 0:
                return 502, []  # tried again
            return 200, [{"text": "a b", "words": [{"word": " a", "start": 1, "end": 2}, {"word": " b.", "start": 2, "end": 9999}]}]
        audio = self.cloud(answer)
        cuts = pm.pieces(audio)
        self.assertEqual([c[0] for c in cuts[1:]], [c[1] for c in cuts[:-1]])  # nothing lost
        for (_, end), silence in zip(cuts, (110, 225)):
            self.assertTrue(silence < end / pm.RATE < silence + 1, end / pm.RATE)
        seen = []
        got = pm.transcribe_in_cloud(audio, lambda *a, **k: seen.append((a, k)))
        starts = [round(c[0] / pm.RATE, 2) for c in cuts]
        self.assertEqual([p[0][:2] for p in got], [[round(s + 1, 2), round(s + 2, 2)] for s in starts])
        self.assertEqual(got[-1][-1], [round(starts[-1] + 2, 2), 300.0, "b."])  # never past its piece
        self.assertEqual(seen[-1][0][2], 1)
        self.assertEqual(seen[-1][1]["words"], 6)
        self.assertEqual(len(lengths), 3)
        for (a, b), got_length in zip(sorted(cuts, key=lambda c: c[1] - c[0]), sorted(lengths)):
            self.assertAlmostEqual((b - a) / pm.RATE, got_length, delta=.2)

    def test_what_the_cloud_jumps_over_is_asked_for_again(self):
        asked = []

        def answer(audio, n):
            seconds = round(len(audio) / pm.RATE)
            asked.append(seconds)
            if seconds == 39:
                return 200, [{"text": "soy Fio", "words": [{"word": "soy", "start": 30, "end": 31}, {"word": "Fio", "start": 31, "end": 32}]}]
            if seconds == 20:
                return 502, []  # doesn't spoil the rest
            return 200, [{"text": "x", "words": [{"word": w, "start": s, "end": e} for w, s, e in (("Hola", 0, 7), ("a", 46, 60), ("b", 80, 100))]}]
        got = pm.transcribe_in_cloud(self.cloud(answer)[:100 * pm.RATE])
        self.assertEqual([w for p in got for w in p], [[0, 7, "Hola"], [37, 38, "soy"], [38, 39, "Fio"], [46, 60, "a"], [80, 100, "b"]])
        self.assertEqual(asked, [100, 39, 20, 20, 20])

    def test_when_the_cloud_fails_the_server_transcribes(self):
        import faster_whisper.audio
        for answer in (lambda a, n: (502, []), lambda a, n: (200, []), lambda a, n: (200, [{"text": "hola"}])):
            audio = self.cloud(answer)
            faster_whisper.audio.decode_audio = lambda path: audio
            seen, warnings, cache = [], [], Path(tempfile.mkdtemp())
            text = pm.listen(Path("x.mp3"), pm.CLOUD, cache, lambda *a, **k: seen.append(k), warnings.append)
            self.assertEqual(text, "[0:00:00] Voz 1: hablamos de Chihiro")
            self.assertEqual(len(warnings), 1)
            self.assertIn({"whisper": pm.LOCAL_MODEL}, seen)
            self.assertEqual(sorted(p.name for p in cache.iterdir()), ["voices.json", f"words-{pm.LOCAL_MODEL}.json"])

    def test_long_stretches_are_cut_into_phrases(self):
        w = lambda *words: [[i, i + .9, x] for i, x in enumerate(words)]  # noqa: E731
        self.assertEqual([[x[2] for x in p] for p in pm.phrases(w("Hola.", "Vi", "Dune.", "Sí"))], [["Hola."], ["Vi", "Dune."], ["Sí"]])
        self.assertEqual([len(p) for p in pm.phrases(w(*["a"] * 30))], [14, 14, 2])
        self.assertEqual(len(pm.phrases([[0, 1, "a"], [2, 3, "b"]])), 2)  # a pause
        self.assertEqual(pm.phrases([]), [])

    def test_parts_are_asked_at_once_and_stay_in_order(self):
        both = threading.Barrier(2, timeout=5)

        class Slow:
            def ask_json(self, prompt, schema, what):
                both.wait()  # breaks if they go one after another
                first = what == "fragmento 1/2"
                time.sleep(.2 if first else 0)
                return {"movies": [{"title_mentioned": n, "title_original": n, "quotes": [], "opinions": []} for n in (["A", "B"] if first else ["B", "C"])]}
        with mock.patch.object(pm, "chunks", lambda t: ["uno", "dos"]):
            got = EXTRACT("x", llm=Slow())
        self.assertEqual([m["title_mentioned"] for m in got], ["A", "B", "C"])

    def test_a_part_with_too_many_movies_is_read_by_halves(self):
        asked = []

        class Short:
            def ask_json(self, prompt, schema, what):
                lines = prompt.split("<transcripcion>\n")[1].split("\n</transcripcion>")[0].splitlines()
                asked.append(len(lines))
                if len(lines) > 2:
                    raise pm.CutShort("se cortó")
                return {"movies": [{"title_mentioned": x, "title_original": x, "quotes": [], "opinions": []} for x in lines]}
        got = EXTRACT("A\nB\nC\nD\nE", llm=Short())
        self.assertEqual([m["title_mentioned"] for m in got], list("ABCDE"))
        self.assertEqual(asked, [5, 2, 3, 1, 2])

        class Never:
            ask_json = mock.Mock(side_effect=pm.CutShort("se cortó"))
        with self.assertRaisesRegex(RuntimeError, "se cortó"):
            EXTRACT("\n".join("abcdefghijklmnopq"), llm=Never())
        self.assertEqual(Never.ask_json.call_count, 4)  # doesn't go on for ever

    def test_retry_reuses_transcript(self):
        calls = []
        pm.transcribe = lambda audio, model, progress=None, **_: calls.append(1) or [[[0, 1, "Chihiro"]]]
        audio = f"same audio bytes {time.time()}".encode()  # unique: the cache outlives the test run
        for _ in range(2):
            job_id = self.client.post("/api/jobs", data={"file": (io.BytesIO(audio), "ep.mp3")}).get_json()["id"]
            for _ in range(50):
                if self.client.get(f"/api/jobs/{job_id}").get_json()["state"] != "running":
                    break
                time.sleep(0.1)
        self.assertEqual(len(calls), 1)

    def test_config(self):
        cfg = self.client.get("/api/config").get_json()
        self.assertEqual(cfg["keys_on_server"],
                         {"anthropic": True, "google": False, "openai": False, "deepseek": False, "tmdb": True})
        self.assertEqual([p["id"] for p in cfg["providers"]], ["anthropic", "google", "openai", "deepseek"])
        self.assertIn(pm.EXTRACT_MODEL, [m["id"] for m in cfg["providers"][0]["models"]])

    def test_each_platform_needs_only_its_own_key(self):
        def check(**data):
            return self.client.post("/api/check-keys", data=data).get_json()
        with mock.patch.dict(os.environ):
            del os.environ["ANTHROPIC_API_KEY"]
            for provider in pm.PROVIDERS.values():
                model = provider["models"][0]["id"]
                self.assertIn(provider["name"], check(llm=model)["error"])
                self.assertEqual(check(llm=model, llm_api_key="sk-ant-api03-x" if provider["id"] == "anthropic" else "k"), {"ok": True})
        self.assertIn("es de Anthropic", check(llm="gpt-6-luna", llm_api_key="sk-ant-api03-x")["error"])
        self.assertIn("no está disponible", check(llm="llama-x")["error"])

    def ask(self, model, *answers, schema=pm.EXTRACT_SCHEMA):
        """Runs ask_json against canned HTTP answers; returns (result, llm, requests sent)."""
        sent, queue, llm = [], list(answers), pm.Llm(model, "k")
        with mock.patch.object(pm, "_call", lambda *a, **k: sent.append(a) or queue.pop(0)), \
                mock.patch.object(pm, "off_peak", lambda now: False):
            return llm.ask_json("p", schema, "x"), llm, sent

    def test_gemini(self):
        def answer(reason="STOP"):
            return {"candidates": [{"finishReason": reason, "content": {"parts": [
                {"text": "pensando", "thought": True}, {"text": '{"movies": '}, {"text": "[]}"}]}}],
                "usageMetadata": {"promptTokenCount": 1_000_000, "candidatesTokenCount": 100_000, "thoughtsTokenCount": 100_000}}
        data, llm, sent = self.ask("gemini-3.5-flash-lite", answer())
        self.assertEqual((data, sent[0][1]), ({"movies": []}, "models/gemini-3.5-flash-lite:generateContent"))
        self.assertNotIn("anyOf", json.dumps(sent[0][3]))
        self.assertAlmostEqual(llm.cost, 0.3 + 0.2 * 2.5)  # thoughts are billed as output
        for reason, error in (("MAX_TOKENS", "se cortó"), ("SAFETY", "rechazó"), ("OTHER", "OTHER")):
            with self.assertRaisesRegex(RuntimeError, error):
                self.ask("gemini-3.5-flash-lite", *[answer(reason)] * (2 if reason == "OTHER" else 1))
        data, _, sent = self.ask("gemini-3.5-flash-lite", answer("OTHER"), answer())  # one bad answer doesn't spoil it
        self.assertEqual((data, len(sent)), ({"movies": []}, 2))

    def test_openai(self):
        def answer(content, status="completed", **extra):
            return {"status": status, "output": [{"type": "reasoning"}, {"type": "message", "content": [content]}],
                    "usage": {"input_tokens": 100_000, "output_tokens": 10_000}} | extra
        text = {"type": "output_text", "text": '{"movies": []}'}
        data, llm, sent = self.ask("gpt-6-luna", answer(text))
        self.assertEqual((data, sent[0][1], sent[0][3]["text"]["format"]["strict"]), ({"movies": []}, "responses", True))
        self.assertAlmostEqual(llm.cost, 0.01 + 0.005)
        with self.assertRaisesRegex(RuntimeError, "rechazó"):
            self.ask("gpt-6-luna", answer({"type": "refusal", "refusal": "no"}))
        with self.assertRaisesRegex(RuntimeError, "se cortó"):
            self.ask("gpt-6-luna", *[answer(text, "incomplete", incomplete_details={"reason": "max_output_tokens"})])

    def test_deepseek_gets_a_second_try(self):
        def answer(content, reason="stop"):
            return {"choices": [{"finish_reason": reason, "message": {"content": content}}],
                    "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 0}}
        data, llm, sent = self.ask("deepseek-flash", answer("   "), answer('{"movies": []}'))
        self.assertEqual((data, len(sent)), ({"movies": []}, 2))
        self.assertAlmostEqual(llm.cost, 0.6)  # both tries are paid
        self.assertIn("title_original", sent[0][3]["messages"][0]["content"])  # the schema is in the prompt
        with self.assertRaisesRegex(RuntimeError, "formato"):
            self.ask("deepseek-flash", answer('{"movies": [{}]}'), answer('{"x": 1}'))
        with self.assertRaisesRegex(RuntimeError, "se cortó"):
            self.ask("deepseek-flash", answer("{", "length"))

    def test_an_overloaded_service_is_given_time(self):
        import http.client, ssl, urllib.error  # noqa: E401

        def busy(code):
            return urllib.error.HTTPError("u", code, "x", {}, io.BytesIO(b'{"error": {"message": "overloaded"}}'))

        def call(*answers, **kw):
            waits.clear()
            with mock.patch.object(pm.urllib.request, "urlopen", side_effect=answers), mock.patch.object(pm.time, "sleep", waits.append):
                return pm._call("google", "x", "k", {}, **kw)
        waits, fine, fine2 = [], io.BytesIO(b'{"ok": 1}'), io.BytesIO(b'{"ok": 2}')
        dropped = http.client.RemoteDisconnected("x")
        self.assertEqual(call(busy(503), dropped, urllib.error.URLError("x"), busy(429), fine), {"ok": 1})
        self.assertEqual(waits, [5, 15, 30, 60])
        with self.assertRaisesRegex(pm.ApiError, "overloaded"):
            call(*[busy(503) for _ in range(5)])
        with self.assertRaises(http.client.RemoteDisconnected):
            call(*[dropped] * 5)
        with self.assertRaises(pm.ApiError):  # no use in asking again
            call(busy(400))
        self.assertEqual(waits, [])
        self.assertEqual(call(ssl.SSLEOFError(), fine2), {"ok": 2})
        with self.assertRaises(TimeoutError):  # five minutes each: not five times
            call(TimeoutError(), TimeoutError())
        waits.clear()
        with mock.patch.object(pm.urllib.request, "urlopen", side_effect=[busy(429), TimeoutError(), io.BytesIO(b'{"id": 1}'), busy(404)]), \
                mock.patch.object(pm.time, "sleep", waits.append):
            self.assertEqual(TMDB("k").get("/movie/1"), {"id": 1})
            self.assertEqual(waits, [1, 4])
            with self.assertRaises(urllib.error.HTTPError):  # an answer, not a hiccup
                TMDB("k").get("/movie/2")
        with self.assertRaises(pm.ApiError):  # checking a key doesn't wait
            call(busy(503), tries=1)
        self.assertEqual(waits, [])

    def test_schema_check(self):
        movie = {"title_original": None, "title_mentioned": "Coco", "year": 2017, "context": "c", "quotes": ["q"],
                 "opinions": [{"speaker": "Fio", "sentiment": 1, "says": "s"}]}
        self.assertTrue(pm._follows({"movies": [movie]}, pm.EXTRACT_SCHEMA))
        for bad in ({"year": "2017"}, {"quotes": "q"}, {"title_mentioned": None}, {"opinions": [{"speaker": "Fio"}]}):
            self.assertFalse(pm._follows({"movies": [movie | bad]}, pm.EXTRACT_SCHEMA), bad)
        link = {"a": 1, "b": 2, "kind": "saga", "why": "w"}
        self.assertTrue(pm._follows({"themes": [], "tags": [], "links": [link]}, pm.RELATE_SCHEMA))
        self.assertFalse(pm._follows({"themes": [], "tags": [], "links": [link | {"kind": "otro"}]}, pm.RELATE_SCHEMA))

    def test_prices_change_with_date_length_and_hour(self):
        def cost(model, tokens, *when):
            llm = pm.Llm(model, "k")
            with mock.patch.object(pm, "datetime") as d:
                d.now.return_value = datetime(*when, tzinfo=timezone.utc)
                llm._spend(tokens, 0)
            return round(llm.cost, 6)
        self.assertEqual(cost("gemini-3.8-flash", 1_000_000, 2026, 12, 31), 0.75)
        self.assertEqual(cost("gemini-3.8-flash", 1_000_000, 2027, 1, 1), 1.5)
        self.assertEqual(cost("claude-haiku-5-5", 100_000, 2027, 1, 1), 0.01)
        self.assertEqual(cost("claude-haiku-5-5", 200_000, 2027, 1, 1), 0.1)
        self.assertEqual(cost("deepseek-flash", 1_000_000, 2026, 12, 25, 7), 0.3)  # Friday, peak
        self.assertEqual(cost("deepseek-flash", 1_000_000, 2026, 12, 25, 4), 0.15)
        self.assertEqual(cost("deepseek-flash", 1_000_000, 2026, 12, 26, 7), 0.15)  # Saturday

    def test_job_reports_progress(self):
        release = threading.Event()

        def slow(audio, model, progress=None, **_):
            progress("Transcribiendo… 50%", "transcribe", 0.5, words=7, heard="hola")
            release.wait(5)
            return [[[0, 1, "Chihiro"]]]
        pm.transcribe = slow

        def post():
            audio = f"progress {time.time()}".encode()
            return self.client.post("/api/jobs", data={"file": (io.BytesIO(audio), "e.mp3"), "minutes": "10"}).get_json()["id"]
        first = post()
        for _ in range(50):
            p = self.client.get(f"/api/jobs/{first}").get_json()["progress"]
            if p["facts"].get("words"):
                break
            time.sleep(0.05)
        second = post()
        self.assertEqual((p["facts"]["words"], p["facts"]["audio_seconds"], p["ahead"]), (7, 600, 0))
        self.assertEqual([(x["id"], x["state"]) for x in p["stages"]][:2], [("transcribe", "active"), ("voices", "pending")])
        self.assertGreater(p["eta"], 0)
        waiting = self.client.get(f"/api/jobs/{second}").get_json()["progress"]
        self.assertEqual((waiting["eta"], waiting["ahead"]), (None, 1))
        release.set()
        self.wait(second)
        done = self.wait(first)
        self.assertEqual((done["progress"]["percent"], done["progress"]["eta"]), (100, None))
        self.assertTrue(self.client.get("/api/jobs/nope").get_json()["lost"])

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

    def test_import_job_downloads_once_and_keeps_few(self):
        url, urls, heard = f"https://cdn.example/{time.time()}", [], []

        def fake_download(u, dest, max_mb, progress=None):
            urls.append(u)
            dest.write_bytes(b"audio")
        pm.transcribe = lambda audio, model, progress=None, **_: heard.append(1) or [[[0, 1, "Chihiro"]]]

        def run(u):
            r = self.client.post("/api/jobs", data={"episode_url": u, "episode_name": "277: ¿Título?"})
            s = self.wait(r.get_json()["id"])
            self.assertEqual((s["state"], s["name"]), ("done", "277: ¿Título?"), s)
        with mock.patch.object(pi, "download", fake_download), mock.patch.object(web, "KEEP_IMPORTS", 2), \
                mock.patch.object(web, "IMPORTS", Path(tempfile.mkdtemp())):
            run(url)
            run(url)
            self.assertEqual((urls, len(heard)), ([url], 1))  # the second run reused audio and transcript
            run(url + "b")
            run(url + "c")
            self.assertEqual(len(list(web.IMPORTS.iterdir())), 2)
            run(url)  # was deleted: downloaded and transcribed again
            self.assertEqual((len(urls), len(heard)), (4, 4))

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

    # ---- saved analyses
    def analyze(self, **form):
        job = self.client.post("/api/jobs", data={"file": (io.BytesIO(f"hola {form}".encode()), "ep.mp3"), **form},
                               content_type="multipart/form-data").get_json()
        for _ in range(100):
            s = self.client.get(f"/api/jobs/{job['id']}").get_json()
            if s["state"] != "running":
                break
            time.sleep(0.05)
        self.assertEqual(s["state"], "done", s)
        return job["id"], {"X-Edit-Key": job["edit_key"]}

    def test_finished_jobs_are_saved_as_analyses(self):
        id_, _ = self.analyze(podcast=" Cine  al fondo ", episode_name="Nolan", episode_date="2026-12-01", analyzed_by="Mati",
                              model="small", llm="claude-haiku-5-5", llm_api_key="sk-ant-SECRET", tmdb_api_key="SECRET")
        a = self.client.get(f"/api/analyses/{id_}").get_json()
        self.assertEqual([a[k] for k in ("podcast", "episode", "episode_date", "analyzed_by", "movie_count")],
                         ["Cine al fondo", "Nolan", "2026-12-01", "Mati", 1])
        self.assertEqual({k: a["config"][k] for k in ("source", "whisper_model", "llm", "cost", "minutes", "reused")},
                         {"source": "file", "whisper_model": "small", "llm": "claude-haiku-5-5", "cost": 0, "minutes": 1, "reused": False})
        self.assertEqual(a["movies"][0]["tmdb_id"], 129)
        listed = next(x for x in self.client.get("/api/analyses").get_json()["analyses"] if x["id"] == id_)
        self.assertNotIn("movies", listed)
        self.assertIn("Chihiro", self.client.get(f"/api/analyses/{id_}/transcript").get_json()["transcript"])
        row = self.client.get(f"/internal/analyses/{id_}")
        self.assertEqual(set(row.get_json()), set(web.ANALYSIS_COLUMNS))  # what the Worker copies
        self.assertNotIn(b"SECRET", row.data)

    def test_only_the_author_changes_an_analysis(self):
        id_, key = self.analyze(episode_date="ayer")
        url = f"/api/analyses/{id_}"
        self.assertEqual(self.client.get(url).get_json()["episode_date"], "")
        self.assertNotIn("edit_hash", self.client.get(url).get_json())
        for headers in ({}, {"X-Edit-Key": "x"}):
            self.assertEqual(self.client.put(url, json={"podcast": "x"}, headers=headers).status_code, 403)
            self.assertEqual(self.client.delete(url, headers=headers).status_code, 403)
        for bad in ({}, [], {"episode": " "}, {"podcast": "x" * 121}, {"movies": "x"}, {"transcript": 1}, {"edit_hash": "x"}):
            self.assertEqual(self.client.put(url, json=bad, headers=key).status_code, 400, bad)
        self.assertEqual(self.client.put(url, json={"podcast": "P", "movies": [], "transcript": "t"}, headers=key).status_code, 200)
        a = self.client.get(url).get_json()
        self.assertEqual((a["podcast"], a["episode"], a["movies"], a["movie_count"]), ("P", "ep", [], 0))
        self.assertEqual(self.client.delete(url, headers=key).status_code, 200)
        self.assertEqual([self.client.get(u).status_code for u in (url, url + "/transcript", f"/a/{id_}")], [404] * 3)
        self.assertEqual(self.client.delete(url, headers=key).status_code, 404)

    def test_shared_link_has_a_preview(self):
        id_, _ = self.analyze(episode_name='<b>"Nolan"', podcast="P")
        page = self.client.get(f"/a/{id_}").data.decode()
        self.assertIn('<meta property="og:title" content="&lt;b&gt;&quot;Nolan&quot; · P">', page)
        self.assertIn('property="og:image" content="https://image.tmdb.org/', page)
        self.assertNotIn(web.PAGE_TITLE, page)
        self.assertIn(web.PAGE_TITLE, self.client.get("/").data.decode())
        self.assertIn(web.PAGE_TITLE, (Path(web.HERE) / "worker/index.ts").read_text())  # both replace the same text


if __name__ == "__main__":
    unittest.main()

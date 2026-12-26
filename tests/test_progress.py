import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import job_progress as jp  # noqa: E402


class ProgressTest(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        for patch in (mock.patch.dict(jp.measured, clear=True), mock.patch.object(jp, "CORES", 8), mock.patch.dict(jp.WHISPER, {"large-v3-turbo": 1.0})):
            patch.start()
            self.addCleanup(patch.stop)

    def job(self, stages=("transcribe", "voices", "names", "extract", "tmdb", "relate"), **kw):
        return jp.Progress(stages, clock=lambda: self.now, **kw)

    def test_eta_follows_the_measured_pace(self):
        p = self.job(["transcribe"], audio_seconds=3600)
        self.now = 50  # waiting in the queue
        self.assertIsNone(p.snapshot()["eta"])
        p.start()
        p("x", "transcribe")
        self.assertAlmostEqual(p.snapshot()["eta"], 3600)  # as slow as set above
        self.now += 900
        p("x", "transcribe", 0.5)  # twice as fast as guessed
        s = p.snapshot()
        self.assertAlmostEqual(s["eta"], 900)
        self.assertEqual((s["percent"], s["elapsed"]), (50, 950))
        self.now += 300  # nothing new reported: time passes, the pace stays
        self.assertAlmostEqual(p.snapshot()["eta"], 600)
        self.now += 5000
        self.assertGreater(p.snapshot()["eta"], 0)

    def test_percent_never_goes_back(self):
        p = self.job(audio_seconds=600)
        p("x", "transcribe")
        seen = []
        for t, stage, done in ((60, "transcribe", 0.5), (300, "transcribe", 0.55), (500, "voices", 0.01), (505, "extract", 0), (600, "tmdb", 0)):
            self.now = t
            p("x", stage, done)
            seen.append(p.snapshot()["percent"])
        self.assertEqual(seen, sorted(seen))
        self.assertLess(seen[-1], 100)
        self.assertEqual([x["state"] for x in p.snapshot()["stages"]], ["done", "done", "skipped", "done", "active", "pending"])
        p.finish()
        self.assertEqual(p.snapshot()["percent"], 100)

    def test_next_job_learns_the_speed_but_not_from_the_cache(self):
        p = self.job(audio_seconds=1000)
        p("x", "transcribe")
        p("cached", "voices")  # never reported `done`
        self.assertEqual(jp.measured, {})
        p = self.job(audio_seconds=1000)
        p("x", "transcribe", 0.9)
        self.now = 400
        p("x", "voices")
        self.assertEqual(jp.measured, {("transcribe", "large-v3-turbo"): 0.4})

    def test_a_model_that_took_over_is_the_one_measured(self):
        p = self.job(audio_seconds=1000)
        p("x", "transcribe", 0.2)
        p("x", whisper="small")
        p("x", "transcribe", 1)
        self.now = 500
        p("x", "voices")
        self.assertEqual(jp.measured, {("transcribe", "small"): 0.5})
        self.assertNotIn("whisper", p.snapshot()["facts"])


if __name__ == "__main__":
    unittest.main()

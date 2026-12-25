"""Links → episodes, without touching the network."""
import contextlib
import http.server
import io
import json
import sys
import tempfile
import threading
import unittest
from email.message import Message
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import podcast_import as pi  # noqa: E402

ID = "5WCFAMiCVRvUq6oGFXvyQO"
FEED = """<?xml version="1.0"?><rss xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"><channel>
<title>Hoy Trasnoche</title>
<item><title>277: Película</title><pubDate>Thu, 24 Dec 2026 12:00:00 GMT</pubDate>
<enclosure url="https://cdn.example/277.mp3" type="audio/mpeg"/><itunes:duration>01:04:53</itunes:duration></item>
<item><title>Sin audio</title></item>
<item><title>276</title><enclosure url="https://cdn.example/276.mp3"/><itunes:duration>120</itunes:duration></item>
</channel></rss>""".encode()


def track(title, url="https://cdn.example/a.mp3", **kw):
    return {"trackName": title, "episodeUrl": url, "collectionName": "Hoy Trasnoche",
            "releaseDate": "2026-12-24T12:00:00Z", "trackTimeMillis": 3893000, **kw}


class FakeWeb:
    """Replaces open_url: {url fragment: (content type, body)}."""
    def __init__(self, pages):
        self.pages, self.calls = pages, []

    def __call__(self, url):
        self.calls.append(url)
        for part, (kind, body) in self.pages.items():
            if part in url:
                res = io.BytesIO(body if isinstance(body, bytes) else json.dumps(body).encode())
                res.headers = Message()
                res.headers["Content-Type"] = kind
                return res
        raise pi.PodcastError("404")


def find(link, pages):
    web = FakeWeb(pages)
    with mock.patch.object(pi, "open_url", web), mock.patch.object(pi.time, "sleep"):
        return pi.find_episodes(link), web


class FindTest(unittest.TestCase):
    def test_spotify_link_forms(self):
        pages = {"oembed": ("application/json", {"title": "277: Película"}),
                 "/search": ("text/javascript", {"results": [track("Otra cosa", "https://x/1"), track("277 - PELICULA")]})}
        for link in (f"https://open.spotify.com/episode/{ID}?si=9c6", f"open.spotify.com/intl-es/episode/{ID}",
                     f" spotify:episode:{ID} "):
            found, _ = find(link, pages)
            self.assertEqual(found, {"exact": True, "episodes": [
                {"title": "277 - PELICULA", "podcast": "Hoy Trasnoche", "date": "2026-12-24", "minutes": 65,
                 "audio_url": "https://cdn.example/a.mp3"}]})

    def test_spotify_without_exact_match(self):
        oembed = {"oembed": ("application/json", {"title": "Episodio 1"})}
        found, web = find(f"https://open.spotify.com/episode/{ID}",
                          oembed | {"/search": ("text/javascript", {"results": [track("Otra")]})})
        self.assertFalse(found["exact"])
        self.assertEqual(len(found["episodes"]), 1)
        self.assertEqual(len(web.calls), 1 + len(pi.COUNTRIES))
        with self.assertRaisesRegex(pi.PodcastError, "fuera de Spotify"):
            find(f"https://open.spotify.com/episode/{ID}", oembed | {"/search": ("text/javascript", {"results": []})})

    def test_apple_is_retried(self):
        web = FakeWeb({"/search": ("text/javascript", {"results": []})})
        fails = iter([True, True, False])

        def flaky(url):
            if next(fails):
                raise pi.PodcastError("403")
            return web(url)
        with mock.patch.object(pi, "open_url", flaky), mock.patch.object(pi.time, "sleep"):
            self.assertEqual(pi.apple("search"), [])

    def test_apple_links(self):
        pages = {"/lookup": ("text/javascript", {"results": [
            {"feedUrl": "https://feed.example/rss"}, track("277", trackId=42)]}), "feed.example": ("text/xml", FEED)}
        found, _ = find("https://podcasts.apple.com/ar/podcast/x/id99?i=42", pages)
        self.assertEqual((found["exact"], found["episodes"][0]["title"]), (True, "277"))
        for link in ("https://podcasts.apple.com/ar/podcast/x/id99", "https://podcasts.apple.com/ar/podcast/x/id99?i=1"):
            found, _ = find(link, pages)
            self.assertEqual((found["exact"], len(found["episodes"])), (False, 2))

    def test_feed_and_direct_audio(self):
        found, _ = find("https://feed.example/rss", {"feed": ("text/xml", FEED)})
        self.assertEqual([(e["title"], e["date"], e["minutes"]) for e in found["episodes"]],
                         [("277: Película", "2026-12-24", 65), ("276", "", 2)])
        found, _ = find("https://cdn.example/mi%20ep.mp3?x=1", {"cdn": ("audio/mpeg", b"")})
        self.assertEqual((found["exact"], found["episodes"][0]["title"]), (True, "mi ep"))
        for body in (b"<html><p>hola", b"<html/>", b'<!DOCTYPE a [<!ENTITY b "c">]><rss><channel/></rss>'):
            with self.assertRaises(pi.PodcastError):
                find("https://web.example/", {"web": ("text/html", body)})


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "ftp://example.com/x")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html" if self.path == "/html" else "audio/mpeg")
        self.send_header("Content-Length", str(2**21 if self.path != "/short" else 2**21 + 5))
        self.end_headers()
        with contextlib.suppress(ConnectionError):  # the client hangs up on files it rejects
            self.wfile.write(b"x" * 2**21)

    def log_message(self, *a):
        pass


class HttpTest(unittest.TestCase):
    def test_only_public_addresses(self):
        for ip in ("127.0.0.1", "10.0.0.1", "192.168.1.1", "169.254.169.254", "100.64.0.1", "0.0.0.0", "::1",
                   "fd00::1", "fe80::1%eth0", "::ffff:127.0.0.1", "224.0.0.1"):
            self.assertFalse(pi.is_public(ip), ip)
        for ip in ("8.8.8.8", "2606:4700::1111"):
            self.assertTrue(pi.is_public(ip), ip)

    def test_download(self):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base, dest = f"http://127.0.0.1:{server.server_port}", Path(tempfile.mkdtemp()) / "a.mp3"
        with self.assertRaisesRegex(pi.PodcastError, "no permitida"):
            pi.download(base + "/ok", dest, 5)
        with mock.patch.object(pi, "is_public", lambda ip: True):
            pi.download(base + "/ok", dest, 5)
            self.assertEqual(dest.stat().st_size, 2**21)
            for path, mb, message in (("/ok", 1, "pesa demasiado"), ("/html", 5, "no devolvió"),
                                      ("/short", 5, "Se cortó"), ("/redirect", 5, "enlace válido")):
                with self.assertRaisesRegex(pi.PodcastError, message):
                    pi.download(base + path, dest, mb)


if __name__ == "__main__":
    unittest.main()

"""Find an episode's public audio from a link: Spotify, Apple Podcasts, an RSS feed or a direct audio URL.

Spotify audio is never downloaded (its terms forbid it). A Spotify link only gives us the episode
title (public oEmbed); the audio comes from the podcast's own RSS feed, found through Apple's directory.

The site has no login, so every user-supplied URL goes through `open_url`, which only connects to
public addresses (also after redirects).
"""
from __future__ import annotations

import http.client
import ipaddress
import json
import re
import socket
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from pathlib import Path

USER_AGENT = "Mozilla/5.0 (compatible; podcast-movies/1.0)"
AUDIO_SUFFIXES = (".mp3", ".m4a", ".wav", ".ogg", ".opus", ".flac", ".aac", ".webm", ".mp4")
COUNTRIES = ("ES", "AR", "US")  # Apple's directory is per country; tried in order until the title matches
MAX_FEED_BYTES = 30 * 2**20
MAX_EPISODES = 2000
DOWNLOAD_SECONDS = 20 * 60
APPLE_TRIES = 5  # Apple's API answers 403 now and then; asking again works
ITUNES = "{http://www.itunes.com/dtds/podcast-1.0.dtd}"


class PodcastError(Exception):
    """Message meant for the user."""


# ----------------------------------------------------------------- safe HTTP
def is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%")[0])
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return ip.is_global and not ip.is_multicast


def public_connection(address, timeout=30, source_address=None, **_):
    """socket.create_connection that refuses non-public addresses. It connects to the very
    address it checked, so a DNS name can't change between the check and the connection."""
    host, port = address
    error = None
    for *_, sockaddr in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM):
        if not is_public(sockaddr[0]):
            raise PodcastError("Ese enlace apunta a una dirección no permitida.")
        try:
            return socket.create_connection(sockaddr[:2], timeout, source_address)
        except OSError as e:
            error = e
    raise error or OSError("sin direcciones")


class _HTTP(http.client.HTTPConnection):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._create_connection = public_connection


class _HTTPS(http.client.HTTPSConnection):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._create_connection = public_connection


class _HTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(_HTTP, req)


class _HTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_HTTPS, req)


class _Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_scheme(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _HTTPHandler, _HTTPSHandler, _Redirects)


def check_scheme(url: str) -> None:
    try:
        parts = urllib.parse.urlsplit(url)
        ok = parts.scheme in ("http", "https") and parts.hostname
    except ValueError:
        ok = False
    if not ok:
        raise PodcastError("Eso no parece un enlace válido.")


def open_url(url: str):
    check_scheme(url)
    # Feeds sometimes carry spaces or accents in their URLs.
    url = urllib.parse.quote(url, safe="%/:=&?~#+!$,;'@()*[]")
    try:
        return opener.open(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=30)
    except urllib.error.HTTPError as e:
        raise PodcastError(f"El servidor del podcast respondió con un error ({e.code}).") from e
    except (OSError, http.client.HTTPException, ValueError) as e:
        raise PodcastError("No se pudo conectar con el servidor del podcast.") from e


def read_limited(res, limit: int) -> bytes:
    try:
        data = res.read(limit + 1)
    except (OSError, http.client.HTTPException) as e:
        raise PodcastError("Se cortó la conexión con el servidor del podcast.") from e
    if len(data) > limit:
        raise PodcastError("La respuesta del servidor es demasiado grande.")
    return data


def download(url: str, dest: Path, max_mb: int, progress=lambda msg, *_, **__: None) -> None:
    too_big = PodcastError(f"El episodio pesa demasiado (máx. {max_mb} MB).")
    limit, deadline, done, shown = max_mb * 2**20, time.monotonic() + DOWNLOAD_SECONDS, 0, None
    progress("Descargando el episodio…", "download")
    with open_url(url) as res:
        if res.headers.get_content_type().startswith("text/"):
            raise PodcastError("Ese enlace no devolvió un archivo de audio.")
        length = res.headers.get("Content-Length") or ""
        total = int(length) if length.isdigit() else 0
        if total > limit:
            raise too_big
        with dest.open("wb") as f:
            while True:
                try:
                    chunk = res.read(2**18)
                except (OSError, http.client.HTTPException) as e:
                    raise PodcastError("Se cortó la descarga del episodio. Inténtalo de nuevo.") from e
                if not chunk:
                    break
                done += len(chunk)
                if done > limit:
                    raise too_big
                if time.monotonic() > deadline:
                    raise PodcastError("La descarga del episodio tardó demasiado.")
                f.write(chunk)
                if total and (pct := done * 100 // total) != shown:
                    shown = pct
                    progress(f"Descargando el episodio… {pct} %", "download", done / total)
    if not done or done < total:  # http.client doesn't raise when a sized read() comes up short
        raise PodcastError("Se cortó la descarga del episodio. Inténtalo de nuevo.")


# ----------------------------------------------------------------- sources
def episode(title, audio_url, podcast="", date="", minutes=None) -> dict:
    return {"title": title, "podcast": podcast, "date": date, "minutes": minutes, "audio_url": audio_url}


def normalize(title: str) -> str:
    text = unicodedata.normalize("NFKD", title.casefold())
    return " ".join(re.findall(r"\w+", "".join(c for c in text if not unicodedata.combining(c))))


def spotify_title(episode_id: str) -> str:
    link = urllib.parse.quote(f"https://open.spotify.com/episode/{episode_id}", safe="")
    try:
        with open_url(f"https://open.spotify.com/oembed?url={link}") as res:
            title = json.loads(read_limited(res, 2**20)).get("title")
    except (PodcastError, ValueError) as e:
        raise PodcastError("Spotify no reconoce ese episodio. Revisa el enlace.") from e
    if not title:
        raise PodcastError("Spotify no dio el título de ese episodio.")
    return title


def apple(path: str, **params) -> list[dict]:
    url = f"https://itunes.apple.com/{path}?{urllib.parse.urlencode(params)}"
    for attempt in range(APPLE_TRIES):
        if attempt:
            time.sleep(1)
        try:
            with open_url(url) as res:
                return json.loads(read_limited(res, MAX_FEED_BYTES)).get("results", [])
        except (PodcastError, ValueError):
            continue
    raise PodcastError("El directorio de Apple Podcasts no responde. Prueba en un minuto o pega el RSS del podcast.")


def from_apple(e: dict) -> dict:
    ms = e.get("trackTimeMillis")
    return episode(e.get("trackName") or "", e["episodeUrl"], e.get("collectionName") or "",
                   (e.get("releaseDate") or "")[:10], round(ms / 60000) if ms else None)


def find_by_title(title: str) -> tuple[list[dict], bool]:
    """(episodes, exact): the ones with this very title, or else the closest results."""
    similar: dict[str, dict] = {}
    for country in COUNTRIES:
        results = apple("search", term=title, media="podcast", entity="podcastEpisode", country=country, limit=25)
        found = {e["episodeUrl"]: from_apple(e) for e in results if e.get("episodeUrl")}
        if exact := [e for e in found.values() if normalize(e["title"]) == normalize(title)]:
            return exact, True
        similar |= found
    return list(similar.values())[:25], False


def parse_minutes(text: str) -> int | None:
    """itunes:duration is either seconds or [HH:]MM:SS."""
    try:
        seconds = 0
        for part in text.strip().split(":"):
            seconds = seconds * 60 + int(float(part))
        return round(seconds / 60) or None
    except (ValueError, OverflowError):
        return None


def parse_feed(data: bytes) -> list[dict]:
    not_feed = PodcastError("Ese enlace no es un episodio de Spotify o Apple Podcasts, ni un RSS, ni un audio.")
    if b"<!ENTITY" in data:
        raise not_feed
    try:
        channel = ET.fromstring(data).find("channel")
    except (ET.ParseError, ValueError, LookupError) as e:
        raise not_feed from e
    if channel is None:
        raise not_feed
    podcast, episodes = (channel.findtext("title") or "").strip(), []
    for item in channel.iter("item"):
        enclosure = item.find("enclosure")
        url = (enclosure.get("url") or "").strip() if enclosure is not None else ""
        if not url:
            continue
        try:
            date = parsedate_to_datetime(item.findtext("pubDate") or "").date().isoformat()
        except (ValueError, TypeError):
            date = ""
        episodes.append(episode((item.findtext("title") or "").strip() or "Episodio", url, podcast, date,
                                parse_minutes(item.findtext(f"{ITUNES}duration") or "")))
        if len(episodes) == MAX_EPISODES:
            break
    if not episodes:
        raise PodcastError("Ese RSS no tiene episodios con audio.")
    return episodes


def from_url(url: str) -> tuple[list[dict], bool]:
    with open_url(url) as res:
        path = urllib.parse.unquote(urllib.parse.urlsplit(url).path)
        kind = res.headers.get_content_type()
        if kind.startswith("audio/") or (path.lower().endswith(AUDIO_SUFFIXES) and not kind.startswith("text/")):
            return [episode(Path(path).stem or "Episodio", url)], True
        episodes = parse_feed(read_limited(res, MAX_FEED_BYTES))
    return episodes, len(episodes) == 1


def from_apple_link(parts) -> tuple[list[dict], bool]:
    show = re.search(r"/id(\d+)", parts.path)
    if not show:
        raise PodcastError("Ese enlace de Apple Podcasts no es de un programa ni de un episodio.")
    country = re.match(r"/([a-z]{2})/", parts.path)
    results = apple("lookup", id=show[1], media="podcast", entity="podcastEpisode", limit=200,
                    country=country[1] if country else "US")
    wanted = urllib.parse.parse_qs(parts.query).get("i", [""])[0]
    for e in results:
        if wanted and str(e.get("trackId")) == wanted and e.get("episodeUrl"):
            return [from_apple(e)], True
    # A link to the show, or to an episode older than the 200 Apple returns: list the whole feed.
    feed = next((e["feedUrl"] for e in results if e.get("feedUrl")), None)
    if not feed:
        raise PodcastError("Ese podcast no tiene un RSS público.")
    return from_url(feed)[0], False


def find_episodes(link: str) -> dict:
    """{"episodes": [...], "exact": bool}. `exact` means the link identified the episode(s) by itself."""
    link = link.strip()
    if m := re.fullmatch(r"spotify:(\w+):(\w+)", link):
        link = f"https://open.spotify.com/{m[1]}/{m[2]}"
    if "://" not in link:
        link = f"https://{link}"
    check_scheme(link)
    parts = urllib.parse.urlsplit(link)
    host = parts.hostname
    if host == "spotify.com" or host.endswith((".spotify.com", "spotify.link")):
        m = re.search(r"/episode/([A-Za-z0-9]{22})(?:/|$)", parts.path)
        if not m:
            raise PodcastError("Pega el enlace de un episodio de Spotify (Compartir → Copiar enlace del episodio), "
                               "o el RSS del podcast para ver todos sus episodios.")
        title = spotify_title(m[1])
        episodes, exact = find_by_title(title)
        if not episodes:
            raise PodcastError(f"No encontré «{title}» fuera de Spotify. Puede ser exclusivo: "
                               "prueba con el RSS del podcast o sube el audio.")
    elif host == "podcasts.apple.com":
        episodes, exact = from_apple_link(parts)
    else:
        episodes, exact = from_url(link)
    return {"episodes": episodes, "exact": exact}

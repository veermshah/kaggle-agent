"""Posts the live snapshot (docs/live-snapshot.md) to the public site.

The loop reads the database, never writes to it, and is safe to start or stop at any time. Kaggle lookups run
on a background thread, so a slow or broken API only means a rank that is a little old, or missing.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from competitions.kaggle_client import KaggleApiClient
from core.proc import PidLock
from core.settings import PROJECT_ROOT, load_settings, workspaces_root
from publishing.machine import History, read_json, sample_machine, write_json
from publishing.remote import RemoteMachines
from publishing.snapshot import NO_POSITION, ReadOnlyTracker, build_snapshot

log = logging.getLogger("kaggle_agent.publish")

SAMPLE_EVERY = 10.0      # machine readings and change checks
MIN_INTERVAL = 15.0      # never post more often than this
HEARTBEAT = 30.0         # post at least this often; the site calls a 3 minute old snapshot offline
MAX_BACKOFF = 600.0
MAX_BODY = 1_000_000
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class PublishError(RuntimeError):
    """Safe to log: messages never contain the token."""


# Where to send it

def resolve_url(raw: str | None) -> str:
    if not raw:
        raise PublishError("No site address. Set publish.url in config/local.yaml or KAGGLE_AGENT_PUBLISH_URL.")
    parts = urlsplit(raw.strip())
    local = parts.hostname in LOCAL_HOSTS
    if parts.scheme != "https" and not (parts.scheme == "http" and local):
        raise PublishError("The site address must use https (http is accepted for localhost only).")
    if not parts.hostname or parts.username or parts.password:
        raise PublishError("The site address must be a plain URL without credentials in it.")
    path = parts.path if parts.path not in ("", "/") else "/api/ingest"
    return parts._replace(path=path, query="", fragment="").geturl()


def configured_url() -> str:
    return resolve_url(os.environ.get("KAGGLE_AGENT_PUBLISH_URL") or (load_settings().get("publish") or {}).get("url"))


def load_token() -> str:
    """Read again for every post, so a rotated token is picked up without a restart."""
    token = os.environ.get("KAGGLE_AGENT_PUBLISH_TOKEN")
    if not token:
        path = Path((load_settings().get("publish") or {}).get("token_file") or "config/site_token.txt")
        try:
            token = (path if path.is_absolute() else PROJECT_ROOT / path).read_text(encoding="utf-8-sig")
        except OSError:
            raise PublishError("No publish token. Save it to the publish.token_file path or set "
                               "KAGGLE_AGENT_PUBLISH_TOKEN.") from None
    token = token.strip()
    if not re.fullmatch(r"[\x21-\x7e]{16,}", token):   # also keeps http.client from quoting a bad header in an error
        raise PublishError("The publish token must be at least 16 printable characters without spaces.")
    return token


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib would forward the Authorization header to wherever a redirect points."""

    def redirect_request(self, *args, **kwargs):
        return None


def post_snapshot(url: str, token: str, snapshot: dict[str, Any], timeout: float = 15.0) -> None:
    body = json.dumps(snapshot, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if len(body) > MAX_BODY:
        raise PublishError(f"Snapshot is {len(body)} bytes; the site accepts {MAX_BODY}")
    request = urllib.request.Request(url, data=body, method="POST", headers={
        "Authorization": f"Bearer {token}", "Content-Type": "application/json", "User-Agent": "kaggle-agent"})
    handlers: list[Any] = [_NoRedirect]
    if url.startswith("http:"):
        handlers.append(urllib.request.ProxyHandler({}))   # a localhost token must not travel through a proxy
    try:
        with urllib.request.build_opener(*handlers).open(request, timeout=timeout) as resp:
            reply = resp.read(65536)
    except urllib.error.HTTPError as exc:
        exc.close()
        raise PublishError(f"The site answered HTTP {exc.code}") from None
    except urllib.error.URLError as exc:
        raise PublishError(f"Could not reach the site ({type(exc.reason).__name__})") from None
    except Exception as exc:
        raise PublishError(f"Posting failed ({type(exc).__name__})") from None
    try:
        accepted = json.loads(reply).get("ok") is True
    except (ValueError, AttributeError):
        accepted = False
    if not accepted:   # e.g. a login page served with status 200
        raise PublishError("The site did not confirm the snapshot")


# Kaggle standings

class Standings:
    """Rank, team count and leader score per competition, cached on disk. `get` never touches the network."""

    TTL, KEEP = 900.0, 6 * 3600.0   # look up at most every 15 min; show the last known answer for 6 h of failures

    def __init__(self, path: Path, client_factory: Callable[[], Any] = KaggleApiClient,
                 clock: Callable[[], float] = time.time):
        self.path, self.client_factory, self.clock = path, client_factory, clock
        saved = read_json(path)
        self.entries: dict[str, dict[str, Any]] = {k: v for k, v in saved.items() if isinstance(v, dict)} \
            if isinstance(saved, dict) else {}
        self.wanted: set[str] = set()   # what the snapshot asked for, i.e. every real competition
        self._thread: threading.Thread | None = None
        self._thread_started = 0.0

    def get(self, slug: str) -> dict[str, Any]:
        self.wanted.add(slug)
        entry = self.entries.get(slug) or {}
        if not isinstance(entry.get("value"), dict) or self.clock() - entry.get("ok_at", 0) > self.KEEP:
            return dict(NO_POSITION)
        return {k: entry["value"].get(k) for k in NO_POSITION}

    def stale(self, slugs: list[str]) -> list[str]:
        return [s for s in slugs if not 0 <= self.clock() - self.entries.get(s, {}).get("tried_at", -1e12) < self.TTL]

    def refresh(self, slugs: list[str]) -> None:
        for slug in self.stale(slugs):
            entry = {**self.entries.get(slug, {}), "tried_at": self.clock()}
            self.entries[slug] = entry
            try:
                value = self.client_factory().leaderboard_position(slug)
                self.entries[slug] = {**entry, "ok_at": self.clock(), "value": {k: value.get(k) for k in NO_POSITION}}
            except (Exception, SystemExit) as exc:   # the kaggle package exits when it finds no credentials
                log.warning("no Kaggle standings for %s (%s)", slug, type(exc).__name__)
        try:
            write_json(self.path, self.entries)
        except OSError:
            pass

    def refresh_in_background(self, wait: float = 0.0) -> None:
        slugs = sorted(self.wanted)
        stuck = self.clock() - self._thread_started > 600
        if self.stale(slugs) and (self._thread is None or not self._thread.is_alive() or stuck):
            self._thread = threading.Thread(target=self.refresh, args=(slugs,), daemon=True, name="kaggle-standings")
            self._thread_started = self.clock()
            self._thread.start()
        if wait and self._thread:
            self._thread.join(wait)


# The loop

def content_key(snapshot: dict[str, Any]) -> str:
    """Hash of what a visitor would call news: the clock, load figures and countdowns always change."""
    doc = {k: v for k, v in snapshot.items() if k not in ("generated_at", "machine")}
    doc["running"] = [{k: v for k, v in r.items() if k != "eta_seconds"} for r in snapshot["running"]]
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


class Publisher:
    """Decides when to post. `build` returns a snapshot, `send` posts it or raises."""

    def __init__(self, build: Callable[[], dict[str, Any]], send: Callable[[dict[str, Any]], None], *,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
                 rand: Callable[[], float] = random.random):
        self.build, self.send, self.clock, self.sleep, self.rand = build, send, clock, sleep, rand
        self.posts = self.errors = self._failures = 0
        self._next_allowed = self._heartbeat_at = float("-inf")
        self._last_key: str | None = None

    def tick(self) -> bool:
        """Build a snapshot and post it if it is due. Returns True after a successful post; never raises."""
        try:
            snapshot = self.build()
            now = self.clock()
            key = content_key(snapshot)
            if now < self._next_allowed or (key == self._last_key and now < self._heartbeat_at):
                return False
            self.send(snapshot)
        except Exception as exc:
            self.errors += 1
            self._failures += 1
            delay = min(MAX_BACKOFF, MIN_INTERVAL * 2 ** min(self._failures - 1, 10)) * (1 + 0.25 * self.rand())
            self._next_allowed = self.clock() + delay
            log.warning("publish failed, next try in %.0fs: %s", delay,
                        exc if isinstance(exc, PublishError) else type(exc).__name__)
            return False
        if self._failures:
            log.info("publishing again after %s failed attempts", self._failures)
        self.posts += 1
        self._failures, self._last_key = 0, key
        self._next_allowed, self._heartbeat_at = now + MIN_INTERVAL, now + HEARTBEAT
        return True

    def pause(self) -> float:
        """Seconds until the next tick: the sampling rhythm, cut short when a heartbeat falls due before it."""
        until_heartbeat = max(self._heartbeat_at, self._next_allowed) - self.clock()
        return min(SAMPLE_EVERY, max(until_heartbeat, 1.0))

    def run_forever(self) -> None:
        while True:
            self.tick()
            self.sleep(self.pause())


def _paths() -> tuple[Path, Path, Path]:
    root = workspaces_root()
    return root / ".publish_history.json", root / ".kaggle_standings.json", root / ".publish.lock"


def _setting(name: str) -> Any:
    return (load_settings().get("publish") or {}).get(name)


def _machine(history: History, reading: dict[str, Any], now: float, remotes: RemoteMachines) -> dict[str, Any]:
    return {**reading, "history": history.recent(now), "others": remotes.snapshot()}


def preview(include_simulated: bool = False) -> dict[str, Any]:
    """The snapshot as it would be posted now. Reads only: no network, no lock, no files written."""
    history_path, standings_path, _ = _paths()
    now = time.time()
    return build_snapshot(ReadOnlyTracker(), workspaces_root(), now=now, include_simulated=include_simulated,
                          judged=_setting("judged"),
                          machine=_machine(History(history_path), sample_machine(0.3), now,
                                           RemoteMachines(_setting("machines"), workspaces_root())),
                          leaderboard=Standings(standings_path).get)


def run(once: bool = False, include_simulated: bool = False) -> dict[str, Any]:
    url = configured_url()
    load_token()   # fail now rather than in the first post
    history_path, standings_path, lock_path = _paths()
    lock = PidLock(lock_path)
    if not lock.acquire():
        raise PublishError(f"A publisher is already running (PID {lock.owner()})")
    try:
        tracker, root = ReadOnlyTracker(), workspaces_root()
        history, standings = History(history_path), Standings(standings_path)
        remotes, judged = RemoteMachines(_setting("machines"), root), _setting("judged")

        def build() -> dict[str, Any]:
            now, reading = time.time(), sample_machine(0.3 if once else None)
            history.add(now, (reading["gpu"] or {}).get("util_pct"), reading["cpu_pct"])

            def snapshot() -> dict[str, Any]:
                return build_snapshot(tracker, root, now=now, include_simulated=include_simulated, judged=judged,
                                      machine=_machine(history, reading, now, remotes), leaderboard=standings.get)
            doc = snapshot()
            standings.refresh_in_background(wait=20.0 if once else 0.0)
            remotes.refresh_in_background(wait=25.0 if once else 0.0)
            return snapshot() if once else doc

        def send(doc: dict[str, Any]) -> None:
            post_snapshot(url, load_token(), doc)

        if once:
            doc = build()
            send(doc)
            return {"published": True, "url": url, "state": doc["agent"]["state"],
                    "competitions": len(doc["competitions"]), "experiments": len(doc["experiments"])}
        publisher = Publisher(build, send)
        sample_machine()   # the first CPU reading only starts the measurement
        log.info("publishing to %s every %.0f-%.0fs; Ctrl+C stops", url, MIN_INTERVAL, HEARTBEAT)
        try:
            publisher.run_forever()
        except KeyboardInterrupt:
            pass
        return {"url": url, "posts": publisher.posts, "errors": publisher.errors}
    finally:
        lock.release()

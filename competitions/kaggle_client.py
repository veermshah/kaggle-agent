"""Kaggle access behind a small interface so onboarding and submission logic can be tested offline.

KaggleApiClient wraps the official `kaggle` package. LocalDirectoryClient serves a competition from a
local folder (mock data, pre-downloaded data, tests) and simulates submissions without touching Kaggle.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import re
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol


class KaggleError(RuntimeError):
    pass


class KaggleAuthError(KaggleError):
    pass


class NotSubmittedError(KaggleError):
    """The submission certainly did not reach Kaggle. Any other error while submitting leaves that unknown."""


HTTP_TIMEOUT = (15, 180)    # connect, longest silence in seconds
UPLOAD_FAILED = "Could not submit to competition"   # what the SDK returns, without raising, when the upload fails


def _limit_http_waits() -> None:
    """The Kaggle SDK sends its requests without a timeout, so one dead connection would hang the daemon, the
    GPU lock included. Give every request in this process that sets no timeout a default one."""
    from requests.adapters import HTTPAdapter
    if getattr(HTTPAdapter.send, "_has_default_timeout", False):
        return
    send = HTTPAdapter.send

    def send_with_timeout(self, request, stream=False, timeout=None, **kwargs):
        return send(self, request, stream=stream, timeout=HTTP_TIMEOUT if timeout is None else timeout, **kwargs)

    send_with_timeout._has_default_timeout = True
    HTTPAdapter.send = send_with_timeout


def _http_status(exc: BaseException | None) -> int | None:
    """The HTTP status Kaggle answered with, or None when there was no answer."""
    while exc is not None:
        code = getattr(getattr(exc, "response", None), "status_code", None)
        if isinstance(code, int):
            return code
        exc = exc.__cause__
    return None


def _reason(exc: BaseException) -> str:
    """Kaggle's own words for turning a request down, on one line; its replies are JSON with a `message`."""
    try:
        body = exc.response.json()
        text = body.get("message") or (body.get("error") or {}).get("message") or ""
    except (AttributeError, ValueError, TypeError):
        return ""
    return " ".join(str(text).split())[:300]


def _refused(exc: BaseException) -> bool:
    """True when Kaggle answered with a 4xx, i.e. it saw the request and turned it down."""
    code = _http_status(exc)
    return code is not None and 400 <= code < 500 and code != 408


class KaggleClient(Protocol):
    simulated: bool

    def competition_metadata(self, slug: str) -> dict[str, Any]: ...
    def list_files(self, slug: str) -> list[dict[str, Any]]: ...
    def download(self, slug: str, dest: Path) -> list[Path]: ...
    def submit(self, slug: str, file_path: Path, message: str) -> dict[str, Any]: ...
    def submissions(self, slug: str) -> list[dict[str, Any]]: ...
    def leaderboard_position(self, slug: str) -> dict[str, Any]: ...
    # Code competitions (kernel = "owner/name")
    def username(self) -> str: ...
    def push_notebook(self, folder: Path) -> dict[str, Any]: ...
    def notebook_info(self, kernel: str) -> dict[str, Any] | None: ...
    def notebook_status(self, kernel: str) -> dict[str, Any]: ...
    def notebook_output(self, kernel: str, dest: Path, file_name: str) -> Path | None: ...
    def submit_notebook(self, slug: str, kernel: str, version: int, file_name: str, message: str) -> dict[str, Any]: ...


def safe_extract(archive: Path, dest: Path) -> list[Path]:
    """Extract a zip refusing absolute paths and '..' traversal. Nothing extracted is ever executed."""
    dest = dest.resolve()
    out = []
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if not target.is_relative_to(dest):
                raise KaggleError(f"Refusing unsafe path in archive: {member.filename}")
            if member.is_dir():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            out.append(target)
    return out


def _enum_name(value: Any) -> str | None:
    if value is None:
        return None
    name = getattr(value, "name", str(value))
    return name.split("_")[-1].lower() if "_" in name else name.lower()


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


class KaggleApiClient:
    """Official Kaggle API. Credentials come from KAGGLE_API_TOKEN, ~/.kaggle/access_token or kaggle.json."""

    simulated = False

    def __init__(self) -> None:
        self._api = None

    @property
    def api(self):
        if self._api is None:
            # `import kaggle` authenticates at import time and prints to stdout; keep our JSON output clean.
            with contextlib.redirect_stdout(sys.stderr):
                try:
                    from kaggle.api.kaggle_api_extended import KaggleApi
                except ImportError as exc:
                    raise KaggleError("The 'kaggle' package is not installed: pip install kaggle") from exc
                api = KaggleApi()
                try:
                    api.authenticate()
                except (Exception, SystemExit) as exc:
                    raise KaggleAuthError(
                        "Kaggle credentials not found. Run `kaggle auth login`, set KAGGLE_API_TOKEN, "
                        "or place an API token in ~/.kaggle/access_token (see README)."
                    ) from exc
            _limit_http_waits()
            self._api = api
        return self._api

    def _call(self, fn, *args, **kwargs):
        try:
            with contextlib.redirect_stdout(sys.stderr):
                return fn(*args, **kwargs)
        except KaggleError:
            raise
        except Exception as exc:  # the SDK raises a mix of HTTP and value errors
            text = str(exc)
            if "403" in text or "Forbidden" in text:
                raise KaggleError(
                    f"Kaggle returned 403 ({_reason(exc) or 'no reason given'}). Usual causes: the competition is not "
                    "joined and its rules not accepted on kaggle.com, the account is not verified there, or the API "
                    "token lacks the permission."
                ) from exc
            if "401" in text:
                raise KaggleAuthError("Kaggle rejected the credentials (401). Regenerate your API token.") from exc
            raise KaggleError(f"Kaggle API call failed: {text}") from exc

    def _find(self, slug: str):
        resp = self._call(self.api.competitions_list, search=slug, page_size=50)
        for comp in getattr(resp, "competitions", None) or []:
            ref = str(getattr(comp, "ref", "") or "")
            if ref.rstrip("/").split("/")[-1] == slug:
                return comp
        raise KaggleError(f"Competition '{slug}' not found via the Kaggle API search.")

    def leaderboard_position(self, slug: str) -> dict[str, Any]:
        """Our rank, the number of teams and the leader's score (read-only; None where Kaggle gives nothing)."""
        comp = self._find(slug)
        try:
            top = self._call(self.api.competition_leaderboard_view, slug) or []
        except KaggleError:   # e.g. a hidden leaderboard; rank and team count are still worth having
            top = []
        return {"rank": getattr(comp, "user_rank", None) or None, "teams": getattr(comp, "team_count", None) or None,
                "leader_score": _to_float(getattr(top[0], "score", None)) if top else None}

    def competition_metadata(self, slug: str) -> dict[str, Any]:
        match = self._find(slug)
        return {
            "slug": slug,
            "title": getattr(match, "title", slug),
            "url": getattr(match, "url", None),
            "description": getattr(match, "description", None),
            "category": getattr(match, "category", None),
            "deadline": _iso(getattr(match, "deadline", None)),
            "evaluation_metric": getattr(match, "evaluation_metric", None),
            "max_daily_submissions": getattr(match, "max_daily_submissions", None),
            "max_team_size": getattr(match, "max_team_size", None),
            "user_has_entered": getattr(match, "user_has_entered", None),
            "is_kernels_submissions_only": getattr(match, "is_kernels_submissions_only", None),
            "submissions_disabled": getattr(match, "submissions_disabled", None),
            "reward": getattr(match, "reward", None),
            "tags": [getattr(t, "name", str(t)) for t in (getattr(match, "tags", None) or [])],
        }

    def list_files(self, slug: str) -> list[dict[str, Any]]:
        resp = self._call(self.api.competition_list_files, slug, page_size=200)
        files = getattr(resp, "files", None) or []
        return [{"name": f.name, "size": getattr(f, "total_bytes", None)} for f in files]

    def download(self, slug: str, dest: Path) -> list[Path]:
        dest.mkdir(parents=True, exist_ok=True)
        self._call(self.api.competition_download_files, slug, path=str(dest), quiet=True)
        extracted: list[Path] = []
        for archive in dest.glob("*.zip"):
            extracted += safe_extract(archive, dest)
            archive.unlink()
        return extracted or [p for p in dest.iterdir() if p.is_file()]

    def _send(self, fn, *args, **kwargs):
        """A call that changes something at Kaggle: tell a refusal from an unknown outcome."""
        try:
            return self._call(fn, *args, **kwargs)
        except KaggleError as exc:
            if isinstance(exc, KaggleAuthError) or _refused(exc):
                raise NotSubmittedError(str(exc)) from exc
            raise

    @staticmethod
    def _receipt(resp: Any) -> dict[str, Any]:
        ref, text = str(getattr(resp, "ref", "") or ""), getattr(resp, "message", None)
        if text == UPLOAD_FAILED:
            raise NotSubmittedError("the file upload failed")
        if not ref:
            raise KaggleError(f"Kaggle returned no submission reference: {text or 'empty reply'}")
        return {"ref": ref, "message": text}

    def submit(self, slug: str, file_path: Path, message: str) -> dict[str, Any]:
        return self._receipt(self._send(self.api.competition_submit, str(file_path), message, slug, quiet=True))

    # Code competitions
    def submit_notebook(self, slug: str, kernel: str, version: int, file_name: str, message: str) -> dict[str, Any]:
        if not isinstance(version, int) or version < 1:     # without one the SDK submits whatever is latest
            raise NotSubmittedError("a notebook submission needs an exact version number")
        return self._receipt(self._send(self.api.competition_submit_code, file_name, message, slug, kernel, version,
                                        quiet=True))

    def username(self) -> str:
        name = self.api.get_config_value("username")
        if not name:
            raise KaggleError("Kaggle did not say which user these credentials belong to")
        return str(name)

    def push_notebook(self, folder: Path) -> dict[str, Any]:
        """Upload a notebook folder and start its run. Never a public one, or one with internet access."""
        meta = json.loads((Path(folder) / "kernel-metadata.json").read_text(encoding="utf-8"))
        if meta.get("is_private") is not True or meta.get("enable_internet") is not False:
            raise NotSubmittedError("refusing to push a notebook that is not private and offline")
        resp = self._send(self.api.kernels_push, str(folder))
        if getattr(resp, "error", None):
            raise NotSubmittedError(str(resp.error))
        version = getattr(resp, "version_number", None)
        if not version:
            raise KaggleError("Kaggle returned no notebook version")
        invalid = [s for kind in ("dataset", "competition", "kernel", "model")
                   for s in getattr(resp, f"invalid_{kind}_sources", None) or []]
        return {"version": int(version), "url": getattr(resp, "url", None), "invalid_sources": invalid}

    def notebook_info(self, kernel: str) -> dict[str, Any] | None:
        """Privacy and latest version of one of our notebooks, or None when there is no such notebook."""
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
        request = ApiGetKernelRequest()
        request.user_name, request.kernel_slug = kernel.split("/")

        def get():
            with self.api.build_kaggle_client() as kaggle:
                return kaggle.kernels.kernels_api_client.get_kernel(request)
        try:
            meta = self._call(get).metadata
        except KaggleError as exc:
            if _http_status(exc) in (403, 404):     # Kaggle answers 403 for a name that does not exist
                return None
            raise
        return {"private": getattr(meta, "is_private", None), "version": getattr(meta, "current_version_number", None)}

    def notebook_status(self, kernel: str) -> dict[str, Any]:
        resp = self._call(self.api.kernels_status, kernel)
        return {"status": str(getattr(resp.status, "name", resp.status)).lower(),
                "message": getattr(resp, "failure_message", None)}

    def notebook_output(self, kernel: str, dest: Path, file_name: str) -> Path | None:
        """Download one output file of the latest run into the empty folder `dest`; None if it was not written."""
        path = Path(dest) / file_name
        try:
            self._call(self.api.kernels_output, kernel, str(dest), file_pattern=f"^{re.escape(file_name)}$",
                       force=True, quiet=True)
        except KaggleError as exc:
            # The SDK writes the run's log last, in the system's encoding; the file itself is already complete.
            if not (isinstance(exc.__cause__, UnicodeError) and path.exists()):
                raise
        return path if path.exists() else None

    def submissions(self, slug: str) -> list[dict[str, Any]]:
        subs = self._call(self.api.competition_submissions, slug, page_size=100) or []
        out = []
        for s in subs:
            if s is None:
                continue
            out.append({
                "ref": str(getattr(s, "ref", "")),
                "date": _iso(getattr(s, "date", None)),
                "description": getattr(s, "description", None),
                "status": _enum_name(getattr(s, "status", None)),
                "public_score": _to_float(getattr(s, "public_score", None)),
                "private_score": _to_float(getattr(s, "private_score", None)),
                "error": getattr(s, "error_description", None),
                "file_name": getattr(s, "file_name", None),
            })
        return out


def _to_float(value: Any) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


class LocalDirectoryClient:
    """Serves competition files from a local directory; submissions are simulated and never leave the machine.

    Optional `metadata.json` in the directory mimics Kaggle competition metadata. If it contains
    `solution_file` (a CSV with the true test targets), simulated submissions receive a score.
    """

    simulated = True

    def __init__(self, source_dir: Path):
        self.source_dir = Path(source_dir)
        if not self.source_dir.is_dir():
            raise KaggleError(f"Data directory not found: {self.source_dir}")
        self._log = self.source_dir / "_simulated_submissions.json"

    def _meta(self) -> dict[str, Any]:
        path = self.source_dir / "metadata.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def competition_metadata(self, slug: str) -> dict[str, Any]:
        meta = {"slug": slug, "title": slug, "evaluation_metric": None, "max_daily_submissions": 5,
                "deadline": None, "is_kernels_submissions_only": False, "submissions_disabled": False}
        meta.update({k: v for k, v in self._meta().items() if k != "solution_file"})
        return meta

    def list_files(self, slug: str) -> list[dict[str, Any]]:
        return [{"name": p.name, "size": p.stat().st_size} for p in sorted(self.source_dir.iterdir())
                if p.is_file() and not p.name.startswith("_") and p.name != "metadata.json"]

    def download(self, slug: str, dest: Path) -> list[Path]:
        dest.mkdir(parents=True, exist_ok=True)
        out = []
        solution = self._meta().get("solution_file")
        for f in self.list_files(slug):
            if f["name"] == solution:
                continue  # the answer key never enters the workspace
            src = self.source_dir / f["name"]
            if src.suffix == ".zip":
                out += safe_extract(src, dest)
            else:
                shutil.copy2(src, dest / f["name"])
                out.append(dest / f["name"])
        return out

    def _read_log(self) -> list[dict[str, Any]]:
        return json.loads(self._log.read_text()) if self._log.exists() else []

    def submit(self, slug: str, file_path: Path, message: str) -> dict[str, Any]:
        log = self._read_log()
        digest = hashlib.sha256(Path(file_path).read_bytes()).hexdigest()[:12]
        ref = f"sim-{len(log) + 1}-{digest}"
        score = self._score(Path(file_path))
        log.append({"ref": ref, "date": datetime.now(timezone.utc).isoformat(), "description": message,
                    "status": "complete", "public_score": score, "private_score": None, "error": None,
                    "file_name": Path(file_path).name})
        self._log.write_text(json.dumps(log, indent=2))
        return {"ref": ref, "message": "Simulated submission (local data source, not sent to Kaggle)"}

    def submissions(self, slug: str) -> list[dict[str, Any]]:
        return list(reversed(self._read_log()))

    def leaderboard_position(self, slug: str) -> dict[str, Any]:
        return {"rank": None, "teams": None, "leader_score": None}   # nobody else competes in a local folder

    def _score(self, file_path: Path) -> float | None:
        meta = self._meta()
        solution = meta.get("solution_file")
        if not solution or not (self.source_dir / solution).exists():
            return None
        import pandas as pd
        from evaluation.metrics import get_metric, score_submission_frame
        sub = pd.read_csv(file_path)
        sol = pd.read_csv(self.source_dir / solution)
        try:
            return score_submission_frame(sub, sol, get_metric(meta.get("metric", "roc_auc")))
        except Exception:
            return None


def make_client(data_dir: str | Path | None = None) -> KaggleClient:
    return LocalDirectoryClient(Path(data_dir)) if data_dir else KaggleApiClient()

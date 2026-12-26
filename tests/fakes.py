"""A scripted Kaggle for competitions scored outside the training loop. Never touches the network."""
import json
from datetime import datetime, timezone
from pathlib import Path

from competitions.kaggle_client import KaggleError, NotSubmittedError


class FakeKaggle:
    simulated = False

    def __init__(self, files=None, **meta):
        self.files = files or {}
        self.meta = {"title": "A competition", "deadline": "2099-01-01T00:00:00", "max_daily_submissions": 5,
                     "user_has_entered": True, "is_kernels_submissions_only": False, **meta}
        self.rows, self.sent, self.pushed = [], [], []
        self.listing, self.submit_mode, self.push_mode = True, "ok", "ok"
        self.kernel = None                      # what Kaggle holds under our name: {"private", "version"}
        self.run = {"status": "complete", "message": None}
        self.output = "id,p\n1,0.5\n2,0.5\n"

    # Onboarding
    def competition_metadata(self, slug):
        return {"slug": slug, **self.meta}

    def list_files(self, slug):
        return [{"name": n, "size": len(t)} for n, t in self.files.items()]

    def download(self, slug, dest):
        for name, text in self.files.items():
            (Path(dest) / name).write_text(text)
        return []

    # Submissions
    def submissions(self, slug):
        if not self.listing:
            raise KaggleError("429")
        return list(self.rows)

    def _accept(self, message, **sent):
        if self.submit_mode == "refused":
            raise NotSubmittedError("400")
        self.sent.append({"message": message, **sent})
        self.rows.insert(0, {"ref": str(len(self.rows) + 1), "date": datetime.now(timezone.utc).isoformat(),
                             "description": message, "status": "pending"})
        if self.submit_mode == "lost_reply":
            raise KaggleError("read timed out")
        return {"ref": self.rows[0]["ref"], "message": "ok"}

    def submit(self, slug, path, message):
        return self._accept(message, file=Path(path).read_text())

    def submit_notebook(self, slug, kernel, version, file_name, message):
        return self._accept(message, kernel=kernel, version=version, file_name=file_name)

    # Notebooks
    def username(self):
        return "me"

    def push_notebook(self, folder):
        if self.push_mode == "refused":
            raise NotSubmittedError("Maximum batch GPU session count reached")
        meta = json.loads((Path(folder) / "kernel-metadata.json").read_text())
        self.pushed.append(meta)
        self.kernel = {"private": meta["is_private"], "version": (self.kernel or {}).get("version", 0) + 1}
        if self.push_mode == "lost_reply":
            raise KaggleError("read timed out")
        return {"version": self.kernel["version"], "url": "https://www.kaggle.com/code/me/x", "invalid_sources": []}

    def notebook_info(self, kernel):
        return dict(self.kernel) if self.kernel else None

    def notebook_status(self, kernel):
        return dict(self.run)

    def notebook_output(self, kernel, dest, file_name):
        if self.output is None:
            return None
        (Path(dest) / file_name).write_text(self.output)
        return Path(dest) / file_name

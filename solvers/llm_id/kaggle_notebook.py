"""Name That LLM: the notebook Kaggle runs offline. It finds the attached files, installs our wheels and starts infer.py.

Kaggle has mounted inputs at different depths over the years, so everything is found by content and not by a fixed path.
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

INPUT, OUT = Path("/kaggle/input"), Path("/kaggle/working/submission.parquet")


def files(root):
    """name -> every file of that name under root, shortest path first."""
    found = {}
    for folder, _, names in os.walk(root):
        for n in names:
            found.setdefault(n, []).append(Path(folder) / n)
    return {n: sorted(v, key=lambda p: (len(p.parts), str(p))) for n, v in found.items()}


def command(root, out, hours):
    """(folder to put on the Python path, arguments for solvers.llm_id.infer)."""
    found = files(root)
    assets = found["llm_id_assets.json"][0].parent
    listed = json.loads((assets / "llm_id_assets.json").read_text())
    test = next(p for p in found["test.csv"] if (p.parent / "train.csv").exists())
    args = ["--train", str(test.parent / "train.csv"), "--test", str(test), "--oof", str(assets / "oof.npz"),
            "--pool", str(assets / "pool.parquet"), "--out", str(out), "--hours", str(hours)]
    for r in listed["readers"]:
        # a whole folder name must match: "8b" is the chat model, "8b-base" the one the adapter was trained on
        base = [p.parent for p in found.get("config.json", []) if r["base"].lower() in [s.lower() for s in p.relative_to(root).parts]]
        if not base:
            print(f"{r['name']}: no base weights under a folder named {r['base']}, left out", flush=True)
            continue
        folder = assets / "readers" / r["name"]
        args += ["--reader", f"{r['name']}={folder};{base[0]};{folder / (r['name'] + '.npz')}"]
    return assets / "code", args


def main():
    code, args = command(INPUT, OUT, hours=8)
    wheels = sorted((code.parent / "wheels").glob("*.whl"))
    missing = [w for w in wheels if importlib.util.find_spec(w.name.split("-")[0]) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", *map(str, missing)], check=False)
    env = {**os.environ, "PYTHONPATH": str(code), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
    subprocess.run([sys.executable, "-m", "solvers.llm_id.infer", *args], check=True, env=env)


if __name__ == "__main__":
    main()

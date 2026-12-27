"""Prepare the exact CP3 encoder once, before starting the API."""

import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen


def prepare(directory: Path) -> None:
    manifest = json.loads((directory / "manifest.json").read_bytes())
    base = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/"
    for name, digest in manifest["files"].items():
        target = directory / name
        if target.is_file() and sha256(target) == digest:
            continue
        remote = "onnx/model.onnx?download=true" if name == "model.onnx" else name
        url = f"{base}{manifest['revision']}/{remote}"
        tmp = target.with_suffix(".part")
        try:
            with urlopen(url, timeout=180) as source, tmp.open("wb") as stream:
                copyfileobj(source, stream)
            if sha256(tmp) != digest:
                raise ValueError(f"SHA-256 mismatch for {name}")
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parents[1] / "encoder")

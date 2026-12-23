"""Pinned, explicitly downloaded ONNX artifacts; checking itself is offline."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen, Request


@dataclass(frozen=True)
class Artifact:
    remote: str
    sha256: str


@dataclass(frozen=True)
class ModelSpec:
    repo: str
    revision: str
    artifacts: tuple[Artifact, ...]


MODEL_FILE = "model_quint8_avx2.onnx"
MODELS = {
    "embed": ModelSpec("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", (
        Artifact("config.json", "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41"),
        Artifact("tokenizer.json", "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
        Artifact(f"onnx/{MODEL_FILE}", "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21"),
    )),
    "nli": ModelSpec("cross-encoder/nli-deberta-v3-small", "fa2804872c3b4bd748f38c0185cc85775361e735", (
        Artifact("config.json", "885d0dceae8fa5c136da9209121ec9eb11160488e840de3bc1f29353674e5712"),
        Artifact("tokenizer.json", "5124ef2ead1a10a717703bc436de7f353da76d6340e4587719b42b1693707964"),
        Artifact(f"onnx/{MODEL_FILE}", "03c2221313dc0c3eac9cec1f746d1319d33f2c2901fcce1c0f08f4daac9b6dae"),
    )),
}


def model_directory() -> Path:
    return Path(os.environ.get("GROUNDING_MODEL_DIR", Path.home() / ".cache" / "grounding-checker" / "phase1.2"))


def checksum(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_models(directory: Path) -> None:
    for name, spec in MODELS.items():
        for artifact in spec.artifacts:
            path = directory / name / Path(artifact.remote).name
            if not path.is_file() or checksum(path) != artifact.sha256:
                raise ValueError(f"Missing or invalid model artifact: {path}. Run python -m grounding_checker.models --model-dir {directory}")


def download_models(directory: Path) -> None:
    for name, spec in MODELS.items():
        (directory / name).mkdir(parents=True, exist_ok=True)
        for artifact in spec.artifacts:
            path = directory / name / Path(artifact.remote).name
            if path.is_file() and checksum(path) == artifact.sha256:
                print(f"Verified {name}/{path.name}")
                continue
            url = f"https://huggingface.co/{spec.repo}/resolve/{spec.revision}/{artifact.remote}?download=true"
            print(f"Downloading {name}/{path.name}...", flush=True)
            # Same-directory temporary file and atomic replacement; an interrupted
            # download cannot masquerade as a valid artifact.
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
                pending = Path(temp.name)
            try:
                with urlopen(Request(url, headers={"User-Agent": "grounding-checker/1.2"}), timeout=120) as stream, pending.open("wb") as out:
                    shutil.copyfileobj(stream, out, length=1024 * 1024)
                if checksum(pending) != artifact.sha256:
                    raise ValueError(f"SHA-256 mismatch for {artifact.remote}")
                pending.replace(path)
            finally:
                pending.unlink(missing_ok=True)
    verify_models(directory)
    print("All model artifacts verified.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=model_directory())
    parser.add_argument("--verify", action="store_true", help="Verify existing files without network access.")
    args = parser.parse_args()
    try:
        if args.verify:
            verify_models(args.model_dir)
            print("All model artifacts verified.")
        else:
            download_models(args.model_dir)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Model setup failed: {exc}\n")


if __name__ == "__main__":
    main()

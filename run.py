"""Cross-platform reviewer entry point. Default mode requires only Python."""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def step(python: Path, args: list[str], *, setup: bool = False, env=None) -> None:
    subprocess.run(
        [str(python), "-X", "utf8", *args], cwd=ROOT, env=env,
        stdout=sys.stderr if setup else None, check=True,
    )


def semantic_python(model_dir: Path | None, env: dict[str, str]) -> Path:
    if sys.version_info < (3, 11):
        raise ValueError("Semantic mode needs Python 3.11+; Python 3.12 is recommended.")
    if platform.machine().lower() not in {"x86_64", "amd64"}:
        raise ValueError("Semantic models require an x86-64 CPU with AVX2. Use default mode on other hardware.")

    venv = ROOT / ".venv"
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        progress("Setup: creating .venv")
        step(Path(sys.executable), ["-m", "venv", str(venv)], setup=True, env=env)
    else:
        progress("Setup: reusing .venv")
    # The requirements file contains exact pins. Query metadata in the target
    # environment (without importing any packages or contacting a package index).
    requirements = ROOT / "requirements-semantic.txt"
    pins = [line.strip().split("==", 1) for line in requirements.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    probe = (
        "import importlib.metadata as m, json, sys; "
        "installed = {d.metadata['Name'].lower(): d.version for d in m.distributions()}; "
        "sys.exit(0 if sys.version_info >= (3, 11) and "
        "all(installed.get(n.lower()) == v for n, v in json.loads(sys.argv[1])) else 1)"
    )
    result = subprocess.run([str(python), "-c", probe, json.dumps(pins)], cwd=ROOT, env=env)
    if result.returncode != 0:
        progress("Setup: installing pinned semantic dependencies")
        step(python, ["-m", "pip", "--disable-pip-version-check", "install", "-r", str(requirements)],
             setup=True, env=env)
    else:
        progress("Setup: semantic dependencies already installed")
    progress("Setup: checking model cache (first run may download about 205 MB)")
    args = ["-m", "grounding_checker.models"]
    if model_dir is not None:
        args += ["--model-dir", str(model_dir)]
    step(python, args, setup=True, env=env)
    return python


def main() -> int:
    if sys.version_info < (3, 10):
        progress("Python 3.10+ is required; Python 3.12 is recommended.")
        return 2
    from grounding_checker.__main__ import build_parser, validate_args

    parser = build_parser()
    parser.add_argument("--verify", action="store_true", help="Run tests and benchmark instead of the example demo")
    args = parser.parse_args()
    validate_args(parser, args)
    if args.verify and (args.reference or args.json):
        parser.error("--verify cannot be combined with custom files or --json")

    env = os.environ.copy()
    if args.model_dir:
        args.model_dir = args.model_dir.resolve()
        env["GROUNDING_MODEL_DIR"] = str(args.model_dir)
    # Set before any optional native runtime can be imported.
    if args.semantic:
        env["ORT_DISABLE_TELEMETRY"] = "1"
    try:
        python = semantic_python(args.model_dir, env) if args.semantic else Path(sys.executable)
        if args.verify:
            env["RUN_SEMANTIC_TESTS"] = "1" if args.semantic else "0"
            progress("Verification: automated tests")
            step(python, ["-m", "unittest", "discover", "-s", "tests", "-v"], env=env)
            progress("Verification: policy benchmark")
            step(python, ["-m", "evaluation.evaluate_phase1_2", "--assert-gates"] if args.semantic
                 else ["-m", "evaluation.evaluate"], env=env)
            progress("Verification passed.")
        else:
            command = ["-m", "grounding_checker"]
            for name in ("reference", "answer", "required_facts", "model_dir"):
                path = getattr(args, name)
                if path is not None:
                    command.extend(["--" + name.replace("_", "-"), str(path.resolve())])
            if args.semantic:
                command.append("--semantic")
            if args.json:
                command.append("--json")
            step(python, command, env=env)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        progress(f"Run failed: {exc}")
        if args.semantic:
            progress("Semantic setup/run did not complete. Try again, or use python run.py for the dependency-free checker.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

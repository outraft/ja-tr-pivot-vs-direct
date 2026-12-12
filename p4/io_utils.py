"""Small file helpers. Console output is limited to counts, ids and paths."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import sys
import warnings
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Iterable

SECRET_VARS = ("GEMINI_API_KEY", "TYPESAFE_API_KEY")


class PipelineError(RuntimeError):
    """A condition the user has to fix. Shown as one message, without traceback."""


def redact(text: str) -> str:
    """Remove API key values from any text before it is printed or stored."""
    for name in SECRET_VARS:
        value = os.environ.get(name)
        if value:
            text = text.replace(value, f"<{name}>")
    return text


def say(message: str) -> None:
    text = redact(message)
    try:
        print(text, flush=True)
    except UnicodeEncodeError:  # old Windows consoles
        print(text.encode("ascii", "backslashreplace").decode("ascii"), flush=True)


def setup_logging(results_dir: Path) -> None:
    """Library warnings go to a file in full instead of flooding the terminal."""
    results_dir.mkdir(parents=True, exist_ok=True)
    log_file = results_dir / "warnings.log"
    handler = logging.FileHandler(log_file, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    logging.captureWarnings(True)
    warnings.simplefilter("default")
    for name in ("py.warnings", "transformers", "huggingface_hub", "sacrebleu", "google_genai"):
        logger = logging.getLogger(name)
        if not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
            logger.addHandler(handler)
        logger.propagate = False
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    """Read every line. A broken line is an error, never skipped."""
    rows: list[dict] = []
    if not path.exists():
        return rows
    with open(path, "r", encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise PipelineError(f"invalid JSON: {path} line {number} col {exc.colno}") from exc
    return rows


def _dump(row: dict) -> str:
    return json.dumps(row, ensure_ascii=False) + "\n"


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    os.replace(temporary, path)


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    write_text_atomic(path, "".join(_dump(row) for row in rows))


def append_jsonl(path: Path, row: dict) -> None:
    """One finished item per line, flushed at once so a disconnect loses nothing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(_dump(row))
        handle.flush()
        os.fsync(handle.fileno())


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def write_json(path: Path, value: dict) -> None:
    write_text_atomic(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def library_versions() -> dict:
    versions = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ("torch", "transformers", "tokenizers", "sacrebleu", "scikit-learn",
                 "google-genai"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def update_run_record(results_dir: Path, section: str, value: dict) -> None:
    path = results_dir / "run_record.json"
    record = read_json(path)
    record[section] = value
    record["library_versions"] = library_versions()
    record["last_updated"] = now_iso()
    write_json(path, record)

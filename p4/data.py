"""Load FLORES+ (manual download), freeze the main test set, load the anime set."""
from __future__ import annotations

from pathlib import Path

from .config import Config
from .io_utils import (PipelineError, read_jsonl, say, sha256_file, update_run_record,
                       write_jsonl, write_text_atomic)

FLORES_LANGS = ("jpn_Jpan", "tur_Latn")
ANIME_FIELDS = {"ja": "jpn_Jpan", "tr_reference": "tur_Latn"}

DOWNLOAD_HELP = """FLORES+ is gated on Hugging Face; this code does not bypass the gate.
 1. Log in at https://huggingface.co/datasets/openlanguagedata/flores_plus and accept the terms.
 2. Under 'Files and versions' download: {files}
 3. Put them at: {targets}"""


def flores_path(cfg: Config, split: str, lang: str) -> Path:
    return cfg.flores_dir / split / f"{lang}.jsonl"


def _require_flores(cfg: Config, split: str) -> None:
    missing = [lang for lang in FLORES_LANGS if not flores_path(cfg, split, lang).exists()]
    if missing:
        raise PipelineError(DOWNLOAD_HELP.format(
            files=", ".join(f"{split}/{lang}.jsonl" for lang in missing),
            targets=", ".join(str(flores_path(cfg, split, lang)) for lang in missing)))


def load_flores_lang(cfg: Config, split: str, lang: str) -> dict[str, dict]:
    """id -> raw row, in file order."""
    path = flores_path(cfg, split, lang)
    rows: dict[str, dict] = {}
    for number, row in enumerate(read_jsonl(path), start=1):
        if "id" not in row or "text" not in row:
            raise PipelineError(f"unexpected format: {path} row {number} has keys {sorted(row)}; "
                                "expected 'id' and 'text'")
        item_id = str(row["id"])
        if item_id in rows:
            raise PipelineError(f"duplicate id {item_id} in {path}")
        if not str(row["text"]).strip():
            raise PipelineError(f"empty text for id {item_id} in {path}")
        rows[item_id] = row
    return rows


def load_parallel(cfg: Config, split: str) -> list[dict]:
    """Pair the two languages by id and verify the alignment."""
    _require_flores(cfg, split)
    first, second = (load_flores_lang(cfg, split, lang) for lang in FLORES_LANGS)
    only_first = sorted(set(first) - set(second))
    only_second = sorted(set(second) - set(first))
    if only_first or only_second:
        raise PipelineError(f"id mismatch in {split}: only in {FLORES_LANGS[0]}: {only_first}; "
                            f"only in {FLORES_LANGS[1]}: {only_second}")
    # Same id must also point to the same source article.
    wrong = [i for i in first if first[i].get("url") != second[i].get("url")]
    if wrong:
        raise PipelineError(f"alignment check failed in {split}: url differs for ids {wrong}")
    return [{"id": i, FLORES_LANGS[0]: first[i]["text"], FLORES_LANGS[1]: second[i]["text"]}
            for i in first]


def _checksum_file(cfg: Config) -> Path:
    return cfg.frozen_main.with_suffix(".sha256")


def freeze_main(cfg: Config) -> str:
    """Write frozen_main.jsonl once. It is never overwritten."""
    if cfg.frozen_main.exists():
        checksum = verify_frozen(cfg)
        say(f"freeze: exists, kept: {cfg.frozen_main} sha256={checksum}")
    else:
        if _checksum_file(cfg).exists():
            raise PipelineError(f"{_checksum_file(cfg)} exists but {cfg.frozen_main} is missing. "
                                "Restore the frozen file; do not regenerate it.")
        rows = load_parallel(cfg, "devtest")
        if len(rows) != cfg.expected_main_count:
            raise PipelineError(f"devtest has {len(rows)} items, expected {cfg.expected_main_count}")
        write_jsonl(cfg.frozen_main, rows)
        checksum = sha256_file(cfg.frozen_main)
        write_text_atomic(_checksum_file(cfg), checksum + "\n")
        say(f"freeze: wrote {len(rows)} items: {cfg.frozen_main} sha256={checksum}")
    sources = {lang: sha256_file(flores_path(cfg, "devtest", lang))
               for lang in FLORES_LANGS if flores_path(cfg, "devtest", lang).exists()}
    update_run_record(cfg.results_dir, "frozen_main",
                      {"path": str(cfg.frozen_main), "sha256": checksum,
                       "count": len(read_jsonl(cfg.frozen_main)),
                       "flores_source_sha256": sources})
    return checksum


def verify_frozen(cfg: Config) -> str:
    if not cfg.frozen_main.exists():
        raise PipelineError(f"missing {cfg.frozen_main}; run the freeze step first")
    actual = sha256_file(cfg.frozen_main)
    if not _checksum_file(cfg).exists():
        raise PipelineError(f"missing {_checksum_file(cfg)} (checksum of the frozen file)")
    expected = _checksum_file(cfg).read_text(encoding="utf-8").strip()
    if actual != expected:
        raise PipelineError(f"{cfg.frozen_main} changed after freezing: "
                            f"expected sha256={expected} got sha256={actual}")
    return actual


def load_main(cfg: Config) -> list[dict]:
    """Frozen items in the requested direction: {id, source, reference}."""
    verify_frozen(cfg)
    return [{"id": r["id"], "source": r[cfg.src_code], "reference": r[cfg.tgt_code]}
            for r in read_jsonl(cfg.frozen_main)]


def load_anime_raw(cfg: Config) -> list[dict]:
    """The hand-written file as it is. Empty list if the file does not exist."""
    if not cfg.anime_file.exists():
        return []
    rows = read_jsonl(cfg.anime_file)
    seen: set[str] = set()
    problems: list[str] = []
    for number, row in enumerate(rows, start=1):
        item_id = str(row.get("id", "")).strip()
        label = item_id or f"line-{number}"
        for field in ("id", "ja", "tr_reference", "note"):
            if field not in row:
                problems.append(f"{label}: missing field {field}")
        for field in ANIME_FIELDS:
            if field in row and not str(row[field]).strip():
                problems.append(f"{label}: empty {field}")
        if item_id in seen:
            problems.append(f"{label}: duplicate id")
        seen.add(item_id)
    if problems:
        raise PipelineError(f"{cfg.anime_file}: " + "; ".join(problems))
    return rows


def load_anime(cfg: Config) -> list[dict]:
    by_lang = {lang: field for field, lang in ANIME_FIELDS.items()}
    return [{"id": str(r["id"]), "source": r[by_lang[cfg.src_code]],
             "reference": r[by_lang[cfg.tgt_code]]} for r in load_anime_raw(cfg)]


def load_sets(cfg: Config) -> dict[str, list[dict]]:
    sets = {"main": load_main(cfg)}
    anime = load_anime(cfg)
    if anime:
        sets["anime"] = anime
    else:
        say(f"anime set: skipped, no file at {cfg.anime_file}")
    return sets


def check_data(cfg: Config) -> None:
    """Report which input files exist, with checksums."""
    paths = [flores_path(cfg, "devtest", lang) for lang in FLORES_LANGS]
    paths += [flores_path(cfg, "dev", lang) for lang in FLORES_LANGS]
    paths += [cfg.anime_file, cfg.frozen_main]
    for path in paths:
        if path.exists():
            say(f"found {path} rows={len(read_jsonl(path))} sha256={sha256_file(path)}")
        else:
            say(f"absent {path}")
    if not cfg.frozen_main.exists():
        _require_flores(cfg, "devtest")

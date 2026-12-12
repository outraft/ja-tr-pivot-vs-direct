"""MANUAL judge mode: one self-contained prompt file per fresh chat, strict import.

Caveat: items inside one batch share the chat context (batch effect).
"""
from __future__ import annotations

import json
import re
import shutil
from collections import Counter

from . import judge_core as core
from .config import Config
from .io_utils import (PipelineError, append_jsonl, now_iso, read_json, say, sha256_text,
                       update_run_record, write_json, write_text_atomic)

BATCH_NAME = re.compile(r"^round([123])_batch(\d+)\.(txt|json)$")


def _check_judge_name(name: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise PipelineError(f"invalid judge name: {name!r} (letters, digits, . _ - only)")


def export_batches(cfg: Config, judge_name: str, force: bool = False) -> None:
    """Write judge_export/<judge>/round{r}_batch{k}.txt for items not judged yet."""
    _check_judge_name(judge_name)
    folder = cfg.export_dir / judge_name
    manifest_path = folder / "manifest.json"
    if manifest_path.exists() and force:
        backup = cfg.export_dir / f"{judge_name}_old_{now_iso().replace(':', '')}"
        shutil.move(str(folder), str(backup))
        say(f"export {judge_name}: previous export moved to {backup}")

    items = core.load_items(cfg)
    keys = core.judge_subset(cfg, judge_name, "manual", items)
    mapping = core.ab_mapping(cfg, items)
    # Existing batch files are never changed. Items added later (e.g. new subtitle
    # lines) get new batch numbers after the existing ones.
    manifest: dict[str, list[str]] = read_json(manifest_path)
    added = 0
    for round_no in core.ROUNDS:
        records = core.load_records(cfg, round_no)
        prefix = f"round{round_no}_batch"
        numbers = [int(name[len(prefix):]) for name in manifest if name.startswith(prefix)]
        exported = {k for name, members in manifest.items() if name.startswith(prefix)
                    for k in members}
        pending = [k for k in keys if (judge_name, k) not in records and k not in exported]
        # Batch membership and order are reshuffled for every round.
        shuffled = core.seeded_order(cfg, f"batches-round{round_no}", pending)
        for start in range(0, len(shuffled), cfg.batch_size):
            number = max(numbers, default=0) + start // cfg.batch_size + 1
            members = shuffled[start:start + cfg.batch_size]  # partition; every key lands once
            members = core.seeded_order(cfg, f"order-r{round_no}-b{number}", members)
            name = f"round{round_no}_batch{number}"
            prompt = core.batch_prompt(cfg, [items[k] for k in members], round_no, mapping)
            write_text_atomic(folder / f"{name}.txt", prompt + "\n")
            manifest[name] = members
        placed = [k for name, ks in manifest.items() if name.startswith(prefix) for k in ks]
        assert Counter(placed) == Counter(exported) + Counter(pending), "batching lost or duplicated items"
        added += len(pending)
        say(f"export {judge_name} round{round_no}: new_items={len(pending)} "
            f"batches_total={sum(n.startswith(prefix) for n in manifest)}")
    write_json(manifest_path, manifest)
    (cfg.import_dir / judge_name).mkdir(parents=True, exist_ok=True)
    say(f"export {judge_name}: prompts in {folder} ; paste answers into {cfg.import_dir / judge_name}")


def validate_answers(raw: str, expected: list[str]) -> tuple[dict[str, str], dict[str, list]]:
    """Return accepted {id: verdict} and every problem found. Nothing is silent."""
    problems: dict[str, list] = {"file": [], "missing": [], "duplicate": [], "unknown": [],
                                 "invalid_verdict": [], "malformed_entry": []}
    accepted: dict[str, str] = {}
    try:
        answers = json.loads(raw.strip())
    except json.JSONDecodeError as exc:
        problems["file"].append(f"not valid JSON (line {exc.lineno} col {exc.colno})")
        problems["missing"] = list(expected)
        return accepted, problems
    if not isinstance(answers, list):
        problems["file"].append("top level is not a JSON list")
        problems["missing"] = list(expected)
        return accepted, problems

    counts: Counter = Counter()
    for position, entry in enumerate(answers, start=1):
        if not isinstance(entry, dict) or set(entry) != {"id", "verdict"} \
                or not isinstance(entry["id"], str):
            problems["malformed_entry"].append(position)
            continue
        key = entry["id"]
        counts[key] += 1
        if key not in expected:
            problems["unknown"].append(key)
        elif entry["verdict"] not in core.VERDICTS:
            problems["invalid_verdict"].append(key)
        else:
            accepted[key] = entry["verdict"]
    problems["duplicate"] = [k for k, n in counts.items() if n > 1]
    for key in problems["duplicate"]:  # ambiguous: accept neither
        accepted.pop(key, None)
    problems["missing"] = [k for k in expected if counts[k] == 0]
    return accepted, problems


def import_answers(cfg: Config, judge_name: str, model_label: str = "not recorded") -> None:
    _check_judge_name(judge_name)
    manifest = read_json(cfg.export_dir / judge_name / "manifest.json")
    if not manifest:
        raise PipelineError(f"no export found for {judge_name} in {cfg.export_dir / judge_name}")
    folder = cfg.import_dir / judge_name
    items = core.load_items(cfg)
    present = {p.stem: p for p in folder.glob("*.json")} if folder.exists() else {}
    stray = sorted(set(present) - set(manifest))
    if stray:
        say(f"import {judge_name}: files with no matching export batch (ignored): "
            + " ".join(str(present[s]) for s in stray))
    unfilled = sorted(set(manifest) - set(present))
    issues: list[str] = []
    new: dict[int, list[dict]] = {r: [] for r in core.ROUNDS}
    for name, path in sorted(present.items()):
        if name not in manifest:
            continue
        match = BATCH_NAME.match(path.name)
        round_no = int(match.group(1))
        raw = path.read_text(encoding="utf-8-sig")
        accepted, problems = validate_answers(raw, manifest[name])
        found = {k: v for k, v in problems.items() if v}
        if found:
            issues.append(f"{path}: " + "; ".join(f"{k}={v}" for k, v in found.items()))
            marker = sha256_text(raw)
            append_jsonl(cfg.results_dir / "judge_failures.jsonl",
                         {"judge_name": judge_name, "round": round_no, "file": str(path),
                          "problems": found, "file_sha256": marker, "raw": raw, "at": now_iso()})
        for key, verdict in accepted.items():
            new[round_no].append(core.make_record(items[key], round_no, judge_name, verdict,
                                                  "manual", model_label, raw=verdict, batch=name))
    for round_no, records in new.items():
        if records:
            changed = core.save_records(cfg, round_no, records)
            say(f"import {judge_name} round{round_no}: accepted={len(records)} "
                f"changed_verdicts={changed} file={cfg.round_file(round_no)}")
    update_run_record(cfg.results_dir, f"judge_{judge_name}_manual",
                      {"model_label": model_label, "batch_size": cfg.batch_size,
                       "caveat": "batch effect: items in one batch share the chat context"})
    if unfilled:
        say(f"import {judge_name}: batches without an answer file: {' '.join(unfilled)}")
    for issue in issues:
        say(f"import problem: {issue}")
    say(f"import {judge_name}: files_read={len(present) - len(stray)} files_with_problems={len(issues)} "
        f"batches_unanswered={len(unfilled)}")

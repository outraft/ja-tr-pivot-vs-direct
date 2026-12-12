"""Reviewer sheet (blind) and Cohen's kappa between the reviewer and each judge."""
from __future__ import annotations

import csv
import io

from . import judge_core as core
from .analysis import SYSTEM_LABELS, complete_judges, safe_kappa, system_verdicts
from .config import Config
from .io_utils import (PipelineError, read_json, say, sha256_file, update_run_record, write_json,
                       write_text_atomic)

COLUMNS = ["item_key", "set", "source", "candidate_A", "candidate_B", "verdict"]


def _excel_safe(text: str) -> str:
    """A leading space stops spreadsheets from reading dialogue dashes as formulas."""
    return " " + text if text[:1] in ("=", "+", "-", "@") else text


def sheet_path(cfg: Config):
    return cfg.reviewer_dir / "reviewer_sheet.csv"


def filled_path(cfg: Config):
    return cfg.reviewer_dir / "reviewer_sheet_filled.csv"


def export_sheet(cfg: Config) -> None:
    path = sheet_path(cfg)
    if path.exists():
        say(f"reviewer sheet: exists, kept (never overwritten): {path}")
        return
    items = core.load_items(cfg)
    mapping = core.ab_mapping(cfg, items)
    main = [k for k, v in items.items() if v["set"] == "main"]
    # The pool is the smallest judged subset, so every judge covers these items.
    sizes = [e["judge_n"] for e in read_json(core.subset_file(cfg)).values()]
    sizes.append(cfg.judge_n if cfg.judge_n is not None else cfg.judge_n_manual_default)
    pool = core.seeded_order(cfg, "judge-subset", main)[:min(sizes)]
    chosen = core.seeded_order(cfg, "reviewer", pool)[:cfg.reviewer_n]  # held-out sample
    if len(chosen) < cfg.reviewer_n:
        say(f"reviewer sheet: only {len(chosen)} judged main items available, "
            f"asked for {cfg.reviewer_n}")
    anime = [k for k, v in items.items() if v["set"] == "anime"]
    keys = core.seeded_order(cfg, "reviewer-row-order", chosen + anime)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(COLUMNS)
    for key in keys:
        a, b = core.shown_candidates(items[key], 1, mapping)
        writer.writerow([key, items[key]["set"], _excel_safe(items[key]["source"]),
                         _excel_safe(a), _excel_safe(b), ""])
    write_text_atomic(path, "﻿" + buffer.getvalue())  # BOM: Excel shows ja/tr correctly
    update_run_record(cfg.results_dir, "reviewer_sheet",
                      {"path": str(path), "sha256": sha256_file(path), "main_keys": chosen,
                       "anime_keys": anime})
    say(f"reviewer sheet: rows={len(keys)} main={len(chosen)} anime={len(anime)} file={path}")


def read_filled(cfg: Config, expected: set[str]) -> tuple[dict[str, str], dict[str, list], str]:
    path = filled_path(cfg) if filled_path(cfg).exists() else sheet_path(cfg)
    if not path.exists():
        raise PipelineError(f"no reviewer sheet at {sheet_path(cfg)}")
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Spreadsheet saved in a legacy code page. Only the ASCII columns are read.
        text = raw.decode("latin-1")
    header = text.split("\n", 1)[0]
    delimiter = ";" if header.count(";") > header.count(",") else ","
    if header.count("\t") > header.count(delimiter):
        delimiter = "\t"
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    if not reader.fieldnames or not {"item_key", "verdict"} <= set(reader.fieldnames):
        raise PipelineError(f"{path}: columns item_key and verdict not found")
    canonical = {v.lower(): v for v in core.VERDICTS}
    verdicts: dict[str, str] = {}
    problems: dict[str, list] = {"blank": [], "invalid": [], "unknown": [], "duplicate": [],
                                 "missing_rows": []}
    seen: set[str] = set()
    for row in reader:
        key = (row["item_key"] or "").strip()
        value = (row["verdict"] or "").strip().replace("İ", "i")
        if key in seen:
            problems["duplicate"].append(key)
            verdicts.pop(key, None)
            continue
        seen.add(key)
        if key not in expected:
            problems["unknown"].append(key)
        elif not value:
            problems["blank"].append(key)
        elif value.lower() not in canonical:
            problems["invalid"].append(key)
        else:
            verdicts[key] = canonical[value.lower()]
    problems["missing_rows"] = sorted(expected - seen)
    return verdicts, problems, str(path)


def kappa_block(keys: list[str], reviewer: dict, judge: dict) -> dict:
    from sklearn.metrics import confusion_matrix

    human = [reviewer[k] for k in keys]
    machine = [judge[k] for k in keys]
    kept = [k for k in keys if "review" not in (reviewer[k], judge[k])]
    matrix = confusion_matrix(human, machine, labels=list(SYSTEM_LABELS)).tolist() if keys else []
    return {
        "n": len(keys),
        "agreement": sum(a == b for a, b in zip(human, machine)) / len(keys) if keys else None,
        "kappa_review_as_class": safe_kappa(human, machine),
        "kappa_review_excluded": safe_kappa([reviewer[k] for k in kept], [judge[k] for k in kept]),
        "n_review_excluded": len(kept),
        "confusion_matrix": {"labels": list(SYSTEM_LABELS), "rows": "reviewer", "columns": "judge",
                             "values": matrix},
        "disagreements": [{"key": k, "reviewer": reviewer[k], "judge": judge[k]}
                          for k in keys if reviewer[k] != judge[k]],
    }


def run_kappa(cfg: Config, allow_incomplete: bool = False) -> None:
    items = core.load_items(cfg)
    mapping = core.ab_mapping(cfg, items)
    record = read_json(cfg.results_dir / "run_record.json").get("reviewer_sheet")
    if not record:
        raise PipelineError("export the reviewer sheet first")
    expected = set(record["main_keys"]) | set(record["anime_keys"])
    shown, problems, path = read_filled(cfg, expected)
    for kind, keys in problems.items():
        if keys:
            say(f"kappa: reviewer sheet {kind}={len(keys)}: {' '.join(keys)}")
    if not shown:
        say(f"kappa: no reviewer verdicts yet in {path}; fill the 'verdict' column")
        return
    judges = complete_judges(cfg, items, allow_incomplete)
    if not judges:
        say("kappa: no judge with complete results yet")
        return
    # The sheet shows the round-1 A/B order.
    reviewer = {k: core.to_system(v, k, 1, mapping) for k, v in shown.items()}
    report: dict = {"reviewer_file": path, "labels": "system space (direct/pivot/tie/review)",
                    "reviewer_problems": problems, "reviewer_verdicts": reviewer, "judges": {}}
    lines = ["# Reviewer vs judge disagreements", ""]
    for name, entry in judges.items():
        verdicts = system_verdicts(cfg, items, name, entry["keys"])
        report["judges"][name] = {}
        for set_name in ("main", "anime"):
            keys = [k for k in reviewer if items[k]["set"] == set_name and k in set(entry["keys"])]
            not_judged = [k for k in reviewer if items[k]["set"] == set_name and k not in keys]
            if not_judged:
                say(f"kappa {name} {set_name}: reviewed but not judged: {' '.join(not_judged)}")
            if not keys:
                continue
            report["judges"][name][set_name] = {}
            for round_no in core.ROUNDS:
                block = kappa_block(keys, reviewer, verdicts[round_no])
                report["judges"][name][set_name][str(round_no)] = block
                say(f"kappa {name} {set_name} round{round_no}: n={block['n']} "
                    f"with_review={block['kappa_review_as_class']} "
                    f"review_excluded={block['kappa_review_excluded']} "
                    f"(n={block['n_review_excluded']})")
                say(f"  confusion {'/'.join(SYSTEM_LABELS)} rows=reviewer: "
                    f"{block['confusion_matrix']['values']}")
                say(f"  disagreements={len(block['disagreements'])}: "
                    + " ".join(d["key"] for d in block["disagreements"]))
                for d in block["disagreements"]:
                    item = items[d["key"]]
                    lines += [f"## {name} · round {round_no} · {d['key']}",
                              f"- reviewer: {d['reviewer']} · judge: {d['judge']}",
                              f"- source: {item['source']}",
                              f"- direct: {item['direct']}",
                              f"- pivot: {item['pivot']}",
                              f"- reference: {item['reference']}", ""]
    write_json(cfg.results_dir / "kappa.json", report)
    write_text_atomic(cfg.results_dir / "kappa_disagreements.md", "\n".join(lines))
    say(f"kappa: wrote {cfg.results_dir / 'kappa.json'} and "
        f"{cfg.results_dir / 'kappa_disagreements.md'}")

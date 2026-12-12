"""Candidate examples for the 'problems we hit' story. Rule-based, no interpretation."""
from __future__ import annotations

import re

from . import judge_core as core
from .analysis import complete_judges, system_verdicts
from .config import Config
from .io_utils import (PipelineError, read_jsonl, say, write_jsonl, write_text_atomic)

TOP_N = 10
HONORIFICS_JA = ("さん", "ちゃん", "くん", "君", "様", "さま", "先輩", "せんぱい", "先生", "殿")
HONORIFIC_MARKERS = re.compile(
    r"(?<!\w)(san|chan|kun|sama|senpai|sensei|bey|beyefendi|hanım|hanımefendi|efendi|hocam?|"
    r"öğretmen\w*|bay|bayan|abi|abla|sayın)(?!\w)", re.IGNORECASE)
PRONOUNS_JA = ("私", "わたし", "僕", "ぼく", "俺", "おれ", "あなた", "君", "きみ", "お前", "おまえ",
               "彼", "あいつ", "こいつ", "そいつ")
PRONOUNS_EN = re.compile(r"\b(I|you|he|she|we|they)\b", re.IGNORECASE)


def _fold(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").casefold()


def possible_names(reference: str) -> list[str]:
    """Capitalised words that do not start a sentence (suffix after apostrophe removed)."""
    names = []
    for sentence in re.split(r"[.!?…]+\s*", reference):
        words = re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)?", sentence)
        for position, word in enumerate(words):
            if position and word[0].isupper():
                names.append(re.split(r"['’]", word)[0])
    return names


def anime_flags(item: dict, english: str) -> list[str]:
    flags = []
    found = [h for h in HONORIFICS_JA if h in item["source"]]
    if found and not HONORIFIC_MARKERS.search(item["pivot"]):
        kept = "direct keeps a marker" if HONORIFIC_MARKERS.search(item["direct"]) \
            else "direct has no marker either"
        flags.append(f"possible lost honorific ({', '.join(found)}); {kept}")
    lost = [n for n in possible_names(item["reference"]) if _fold(n) not in _fold(item["pivot"])]
    if lost:
        flags.append(f"possible lost or changed name (in reference, not in pivot): {', '.join(lost)}")
    pronoun = PRONOUNS_EN.search(english)
    if pronoun and not any(p in item["source"] for p in PRONOUNS_JA):
        flags.append(f"English intermediate adds a subject/person word ('{pronoun.group(0)}') "
                     "that the Japanese line does not state")
    return flags


def build_story(cfg: Config, allow_incomplete: bool = False) -> None:
    if cfg.src_code != "jpn_Jpan":
        say("story: anime heuristics assume Japanese source; they are skipped for this direction")
    items = core.load_items(cfg)
    outputs = {core.item_key(s, r["id"]): r for s in ("main", "anime")
               for r in read_jsonl(cfg.outputs_file(s))}
    chrf = {core.item_key("main", r["id"]): r
            for r in read_jsonl(cfg.results_dir / "per_item_chrf.jsonl")}
    if not chrf:
        raise PipelineError("run the metrics step first (per-item chrF++ is missing)")
    try:
        judges = complete_judges(cfg, items, allow_incomplete)
    except PipelineError as exc:
        say(f"story: judge categories left out: {exc}")
        judges = {}
    verdicts = {n: system_verdicts(cfg, items, n, e["keys"]) for n, e in judges.items()}

    categories: dict[str, list[tuple[str, str]]] = {
        "largest chrF++ gap between routes": [
            (k, f"chrF++ direct={v['chrf++_direct']:.2f} pivot={v['chrf++_pivot']:.2f}")
            for k, v in sorted(chrf.items(),
                               key=lambda kv: -abs(kv[1]["gap_direct_minus_pivot"]))],
        "judge answered 'review'": [], "round 3 conflicts with round 1 or 2": [],
        "anime line: possible loss in the pivot (heuristic)": [],
    }
    for name, v in verdicts.items():
        for key in judges[name]["keys"]:
            rounds = [r for r in core.ROUNDS if v[r][key] == "review"]
            if rounds:
                categories["judge answered 'review'"].append((key, f"{name} rounds {rounds}"))
            if v[3][key] != v[1][key] or v[3][key] != v[2][key]:
                categories["round 3 conflicts with round 1 or 2"].append(
                    (key, f"{name}: r1={v[1][key]} r2={v[2][key]} r3={v[3][key]}"))
    if cfg.src_code == "jpn_Jpan":
        for key, item in items.items():
            if item["set"] == "anime":
                flags = anime_flags(item, outputs[key]["english_pivot_intermediate"])
                if flags:
                    categories["anime line: possible loss in the pivot (heuristic)"].append(
                        (key, " | ".join(flags)))

    everything = [{"category": c, "key": k, "why": why}
                  for c, entries in categories.items() for k, why in entries]
    write_jsonl(cfg.results_dir / "story_candidates_all.jsonl", everything)

    # Take one from each category in turn until TOP_N distinct items are listed.
    queues = {c: list(v) for c, v in categories.items()}
    picked: dict[str, list[str]] = {}
    while len(picked) < TOP_N and any(queues.values()):
        for category, queue in queues.items():
            while queue and len(picked) < TOP_N:
                key, why = queue.pop(0)
                new = key not in picked
                picked.setdefault(key, []).append(f"{category}: {why}")
                if new:
                    break

    lines = ["# Story candidates",
             "",
             "Selected by fixed rules. They are candidates, not findings: read them and interpret "
             "them yourself. The full unfiltered list is in `story_candidates_all.jsonl` "
             f"({len(everything)} entries).",
             ""]
    for number, (key, reasons) in enumerate(picked.items(), start=1):
        item = items[key]
        lines += [f"## {number}. {key}", *[f"- why: {r}" for r in reasons],
                  f"- source: {item['source']}",
                  f"- English intermediate: {outputs[key]['english_pivot_intermediate']}",
                  f"- direct: {item['direct']}",
                  f"- pivot: {item['pivot']}",
                  f"- reference: {item['reference']}"]
        for name, v in verdicts.items():
            if key in v[1]:
                lines.append(f"- {name}: r1={v[1][key]} r2={v[2][key]} r3={v[3][key]}")
        lines.append("")
    path = cfg.results_dir / "story_candidates.md"
    write_text_atomic(path, "\n".join(lines))
    say(f"story: listed={len(picked)} all_entries={len(everything)} ids={' '.join(picked)} file={path}")

"""Attach system names to verdicts (only once judging is complete), summarise, panel."""
from __future__ import annotations

from collections import Counter
from itertools import combinations

from . import judge_core as core
from .config import Config
from .io_utils import PipelineError, read_json, say, write_json, write_jsonl

SYSTEM_LABELS = ("direct", "pivot", "tie", "review")


def judge_status(cfg: Config, items: dict) -> dict[str, dict]:
    """For every judge with a recorded subset: records present, missing keys, stale keys."""
    subsets = read_json(core.subset_file(cfg))
    rounds = {r: core.load_records(cfg, r) for r in core.ROUNDS}
    status = {}
    for judge_name, entry in subsets.items():
        keys = entry["main"] + entry["anime"]
        missing = {r: [k for k in keys if (judge_name, k) not in rounds[r]] for r in core.ROUNDS}
        stale = sorted({k for r in core.ROUNDS for k in keys if (judge_name, k) in rounds[r]
                        and rounds[r][(judge_name, k)]["candidates_sha256"]
                        != core.candidates_hash(items[k])})
        n_records = sum(len(keys) - len(missing[r]) for r in core.ROUNDS)
        status[judge_name] = {"keys": keys, "missing": missing, "stale": stale,
                              "n_records": n_records,
                              "complete": not stale and all(not v for v in missing.values())}
    return status


def complete_judges(cfg: Config, items: dict, allow_incomplete: bool = False) -> dict[str, dict]:
    """Gate: no system names next to verdicts while a started judge is unfinished."""
    status = judge_status(cfg, items)
    for name, entry in status.items():
        if entry["stale"]:
            raise PipelineError(f"judge {name}: verdicts were given on different translations for "
                                f"ids {entry['stale']}; re-judge them")
    unfinished = {n: e for n, e in status.items() if not e["complete"] and e["n_records"]}
    if unfinished and not allow_incomplete:
        details = "; ".join(f"{n} round{r} missing {e['missing'][r]}"
                            for n, e in unfinished.items() for r in core.ROUNDS if e["missing"][r])
        raise PipelineError("judging is not complete, so results stay blind. " + details +
                            " . Finish judging, or use --allow-incomplete to analyse only the "
                            "complete judges.")
    skipped = [n for n, e in status.items() if not e["complete"]]
    if skipped:
        say(f"analysis: judges left out (incomplete or not started): {' '.join(skipped)}")
    return {n: e for n, e in status.items() if e["complete"]}


def system_verdicts(cfg: Config, items: dict, judge_name: str, keys: list[str]) -> dict[int, dict]:
    mapping = core.ab_mapping(cfg, items)
    out = {}
    for round_no in core.ROUNDS:
        records = core.load_records(cfg, round_no)
        out[round_no] = {k: core.to_system(records[(judge_name, k)]["verdict"], k, round_no, mapping)
                         for k in keys}
    return out


def _set_summary(cfg: Config, judge_name: str, keys: list[str], verdicts: dict) -> dict:
    n = len(keys)
    out: dict = {"n": n, "rounds": {}}
    for round_no in core.ROUNDS:
        records = core.load_records(cfg, round_no)
        counts = Counter(verdicts[round_no][k] for k in keys)
        positional = Counter(records[(judge_name, k)]["verdict"] for k in keys)
        out["rounds"][str(round_no)] = {
            "counts_by_system": {label: counts[label] for label in SYSTEM_LABELS},
            "counts_by_position": {label: positional[label] for label in core.VERDICTS},
            "win_rate": {route: counts[route] / n for route in ("direct", "pivot")},
        }
    same = [k for k in keys if verdicts[1][k] == verdicts[2][k]]
    decided = [k for k in keys if "review" not in (verdicts[1][k], verdicts[2][k])]
    conflicts = [k for k in keys
                 if verdicts[3][k] != verdicts[1][k] or verdicts[3][k] != verdicts[2][k]]
    out["position_consistency"] = {
        "rate": len(same) / n, "consistent": len(same), "n": n,
        "rate_excluding_review": (sum(k in decided for k in same) / len(decided)) if decided else None,
        "n_excluding_review": len(decided),
        "inconsistent_keys": [k for k in keys if k not in same],
    }
    out["round3_conflicts"] = {"count": len(conflicts), "keys": conflicts}
    return out


def summarise(cfg: Config, allow_incomplete: bool = False) -> dict:
    items = core.load_items(cfg)
    judges = complete_judges(cfg, items, allow_incomplete)
    summary: dict = {}
    conflict_rows = []
    for name, entry in judges.items():
        verdicts = system_verdicts(cfg, items, name, entry["keys"])
        summary[name] = {}
        for set_name in ("main", "anime"):
            keys = [k for k in entry["keys"] if items[k]["set"] == set_name]
            if not keys:
                continue
            block = _set_summary(cfg, name, keys, verdicts)
            summary[name][set_name] = block
            conflict_rows += [{"judge_name": name, "key": k, "round1": verdicts[1][k],
                               "round2": verdicts[2][k], "round3": verdicts[3][k],
                               "needs": "bilingual review"}
                              for k in block["round3_conflicts"]["keys"]]
            consistency = block["position_consistency"]
            say(f"judge {name} {set_name}: n={block['n']} position_consistency="
                f"{consistency['consistent']}/{consistency['n']} "
                f"round3_conflicts={block['round3_conflicts']['count']}")
            for round_no, data in block["rounds"].items():
                counts = data["counts_by_system"]
                say(f"  round{round_no} " + " ".join(f"{k}={v}" for k, v in counts.items()))
    write_json(cfg.results_dir / "judge_summary.json", summary)
    write_jsonl(cfg.results_dir / "round3_conflicts.jsonl", conflict_rows)
    say(f"analysis: wrote {cfg.results_dir / 'judge_summary.json'} and "
        f"{cfg.results_dir / 'round3_conflicts.jsonl'} judges={len(summary)}")
    return summary


# ---------------------------------------------------------------- panel

def safe_kappa(first: list[str], second: list[str]) -> float | None:
    """Cohen's kappa, or None when it is undefined (no items / only one label)."""
    from sklearn.metrics import cohen_kappa_score

    if not first or len(set(first) | set(second)) < 2:
        return None
    value = float(cohen_kappa_score(first, second))
    return None if value != value else value


def council_verdict(votes: list[str]) -> str:
    label, count = Counter(votes).most_common(1)[0]
    return label if count > len(votes) / 2 else "review"


def run_panel(cfg: Config, allow_incomplete: bool = False) -> None:
    items = core.load_items(cfg)
    judges = complete_judges(cfg, items, allow_incomplete)
    path = cfg.results_dir / "panel.json"
    if len(judges) < 2:
        say(f"panel: needs 2 judges with complete results, have {len(judges)}; nothing written")
        return
    verdicts = {n: system_verdicts(cfg, items, n, e["keys"]) for n, e in judges.items()}
    names = sorted(judges)
    report: dict = {"judges": names,
                    "note": ("Only two judges: the panel is thin; any disagreement becomes 'review'."
                             if len(names) == 2 else "Majority vote over the judges listed."),
                    "rounds": {}, "redundancy_threshold": cfg.redundancy_agreement}
    for round_no in core.ROUNDS:
        block: dict = {"pairs": {}}
        for first, second in combinations(names, 2):
            common = [k for k in judges[first]["keys"] if k in set(judges[second]["keys"])]
            a = [verdicts[first][round_no][k] for k in common]
            b = [verdicts[second][round_no][k] for k in common]
            agreement = sum(x == y for x, y in zip(a, b)) / len(common) if common else None
            pair = f"{first}|{second}"
            block["pairs"][pair] = {
                "n": len(common), "agreement": agreement, "kappa": safe_kappa(a, b),
                "redundant": agreement is not None and agreement >= cfg.redundancy_agreement,
                "disagreements": [{"key": k, first: x, second: y}
                                  for k, x, y in zip(common, a, b) if x != y],
            }
            say(f"panel round{round_no} {pair}: n={len(common)} agreement="
                f"{'n/a' if agreement is None else f'{agreement:.4f}'} "
                f"kappa={block['pairs'][pair]['kappa']} "
                f"disagreements={len(block['pairs'][pair]['disagreements'])}")
            if block["pairs"][pair]["redundant"]:
                say(f"panel round{round_no} {pair}: agreement >= {cfg.redundancy_agreement}; one of "
                    "the two adds almost no information")
        shared = [k for k in judges[names[0]]["keys"]
                  if all(k in set(judges[n]["keys"]) for n in names)]
        block["council"] = {k: council_verdict([verdicts[n][round_no][k] for n in names])
                            for k in shared}
        block["council_counts"] = dict(Counter(block["council"].values()))
        block["keys_not_judged_by_all"] = sorted(
            set().union(*(judges[n]["keys"] for n in names)) - set(shared))
        report["rounds"][str(round_no)] = block
    write_json(path, report)
    say(f"panel: judges={len(names)} {'(thin: two judges)' if len(names) == 2 else ''} file={path}")

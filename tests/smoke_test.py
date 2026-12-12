"""Smoke test on the SYNTHETIC fixture. Exercises code paths; produces no reportable numbers.

  python tests/smoke_test.py                 offline: fake translator, fake judges
  python tests/smoke_test.py --real-model    real NLLB checkpoint (large download)
  python tests/smoke_test.py --keep DIR      keep the SYNTHETIC work directory

Everything is written to a temporary directory, never to ./data or ./results.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from p4 import analysis, calibration, data, judge_core, judge_run, manual, metrics, providers  # noqa: E402
from p4 import story, translate  # noqa: E402
from p4.config import Config  # noqa: E402
from p4.io_utils import PipelineError, read_json, read_jsonl, setup_logging  # noqa: E402

CHECKS: list[str] = []


def check(condition: bool, name: str) -> None:
    CHECKS.append(name)
    if not condition:
        raise AssertionError(name)


def expect_stop(function, name: str) -> None:
    try:
        function()
    except PipelineError:
        check(True, name)
        return
    check(False, name)


class FakeTranslator:
    """Deterministic stand-in. Output text depends on the target language and input."""
    device = "fake"

    def describe(self) -> dict:
        return {"device": "fake", "dtype": "none"}

    def translate(self, text, src, tgt, item_id):
        marker = "eng" if tgt == "eng_Latn" else ("tek" if src == "jpn_Jpan" else "iki")
        return translate.Generation(f"{marker} {item_id.split('-', 1)[1]} {len(text)}", 5, 5, False)


def make_config(work: Path, **extra) -> Config:
    (work / "data").mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "tests" / "fixtures" / "flores_plus", work / "data" / "flores_plus",
                    dirs_exist_ok=True)
    shutil.copy(ROOT / "tests" / "fixtures" / "anime_subtitles.jsonl", work / "data")
    settings = dict(project_dir=work, expected_main_count=5, judge_n=4, reviewer_n=3,
                    batch_size=3, requests_per_minute=100000, bootstrap_samples=100,
                    jev_calibration_n=3, backoff_base_seconds=0.0)
    settings.update(extra)
    return Config(**settings)


def run(work: Path, real_model: bool) -> None:
    cfg = make_config(work)
    setup_logging(cfg.results_dir)

    data.freeze_main(cfg)
    first = cfg.frozen_main.read_bytes()
    data.freeze_main(cfg)
    check(cfg.frozen_main.read_bytes() == first, "freeze is idempotent")
    cfg.frozen_main.write_bytes(first + b"\n")
    expect_stop(lambda: data.verify_frozen(cfg), "changed frozen file is detected")
    cfg.frozen_main.write_bytes(first)

    translator = translate.NllbTranslator(cfg) if real_model else FakeTranslator()
    translate.run_translation(cfg, translator)
    translate.run_translation(cfg, translator)
    check(len(read_jsonl(cfg.outputs_file("main"))) == 5, "one output per item, no duplicates")
    if real_model:
        rows = read_jsonl(cfg.outputs_file("main"))
        check(all(not r["flags"] for r in rows), "real model: no unfinished or empty output")
        long_text = "これは長い文です。" * 400
        expect_stop(lambda: translator.translate(long_text, "jpn_Jpan", "tur_Latn", "main-long"),
                    "real model: over-long input stops instead of being cut")
        short = make_config(work, max_new_tokens=3)
        translator.cfg = short
        out = translator.translate(rows[0]["source"], "jpn_Jpan", "tur_Latn", "main-x")
        check(out.hit_limit, "real model: output at the limit is flagged")
        translator.cfg = cfg

    metrics.run_metrics(cfg)
    report = read_json(cfg.results_dir / "metrics.json")
    check("significance" in report["main"], "paired bootstrap ran")
    check("bleu" not in report["anime"]["scores"]["direct"], "no BLEU on the anime set")

    # API-mode path with a fake judge: one rate limit, one unparsable answer, then resume.
    calls = {"n": 0}

    def fake_judge(prompt, config):
        calls["n"] += 1
        if calls["n"] == 2:
            raise providers.ProviderError("rate_limit", "fake 429")
        if calls["n"] == 4:
            return "I think A is better"
        for word in ("direct", "pivot"):
            check(word not in prompt.lower(), "prompt carries no system name")
        return '{"verdict": "%s"}' % ("A", "B", "tie", "review")[calls["n"] % 4]

    judge_run.run_rounds(cfg, judge_fn=fake_judge, require_key=False)
    before = calls["n"]
    judge_run.run_rounds(cfg, judge_fn=fake_judge, require_key=False)
    check(calls["n"] == before, "resume does not re-judge finished items")
    check(read_jsonl(cfg.results_dir / "judge_failures.jsonl") != [], "parse failure logged")
    check(len(read_jsonl(cfg.round_file(1))) == 7, "4 main + 3 anime judged")

    for bad, label in (('{"verdict":"C"}', "invalid label"), ('{"verdict":"A","x":1}', "extra key"),
                       ("A", "bare letter")):
        try:
            judge_core.parse_single(bad)
            check(False, f"strict parser rejects {label}")
        except ValueError:
            check(True, f"strict parser rejects {label}")

    # Daily limit: finished items survive and the run stops with a message.
    other = make_config(work / "limit")
    data.freeze_main(other)
    translate.run_translation(other, FakeTranslator())
    count = {"n": 0}

    def limited(prompt, config):
        count["n"] += 1
        if count["n"] > 3:
            raise providers.ProviderError("rate_limit", "fake daily limit")
        return '{"verdict": "A"}'

    other.max_retries = 1
    expect_stop(lambda: judge_run.run_rounds(other, judge_fn=limited, require_key=False),
                "daily limit stops the run")
    check(len(read_jsonl(other.round_file(1))) == 3, "finished items are kept")
    expect_stop(lambda: analysis.summarise(other), "incomplete judging stays blind")

    # Manual mode as a second judge.
    manual.export_batches(cfg, "claude")
    folder = cfg.export_dir / "claude"
    texts = [p.read_text(encoding="utf-8") for p in folder.glob("*.txt")]
    check(len(texts) == 9, "3 rounds x 3 batches")
    check(all(w not in t.lower() for t in texts for w in ("direct", "pivot", "gemini")),
          "export has no system or judge names")
    manifest = read_json(folder / "manifest.json")
    for name, keys in manifest.items():
        answers = [{"id": k, "verdict": "A" if i % 2 else "B"} for i, k in enumerate(keys)]
        (cfg.import_dir / "claude" / f"{name}.json").write_text(json.dumps(answers), encoding="utf-8")
    name, keys = next(iter(manifest.items()))
    broken = [{"id": keys[0], "verdict": "A"}, {"id": keys[0], "verdict": "B"},
              {"id": "nope", "verdict": "A"}, {"id": keys[1], "verdict": "maybe"}]
    accepted, problems = manual.validate_answers(json.dumps(broken), keys)
    check(not accepted and problems["duplicate"] == [keys[0]] and problems["unknown"] == ["nope"]
          and problems["invalid_verdict"] == [keys[1]] and problems["missing"] == [keys[2]],
          "importer reports duplicate, unknown, invalid and missing ids")
    manual.import_answers(cfg, "claude", "SYNTHETIC")
    check(len(read_jsonl(cfg.round_file(1))) == 14, "both judges stored in one file")

    # A subtitle line added later: old files stay, new batches appear.
    old_files = {p.name: p.read_bytes() for p in folder.glob("*.txt")}
    manual.export_batches(cfg, "claude")
    check({p.name: p.read_bytes() for p in folder.glob("*.txt")} == old_files, "re-export is idempotent")
    with open(cfg.anime_file, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"id": "syn-a4", "ja": "SYNTHETIC: また明日。",
                                 "tr_reference": "SYNTHETIC: Yarın görüşürüz.", "note": ""},
                                ensure_ascii=False) + "\n")
    translate.run_translation(cfg, translator)
    manual.export_batches(cfg, "claude")
    check(all((folder / n).read_bytes() == b for n, b in old_files.items()), "old batch files unchanged")
    manifest = read_json(folder / "manifest.json")
    fresh = {n: k for n, k in manifest.items() if f"{n}.txt" not in old_files}
    check(sorted(fresh) == [f"round{r}_batch4" for r in (1, 2, 3)]
          and all(k == ["anime-syn-a4"] for k in fresh.values()), "only the new line is exported")
    for name, keys in fresh.items():
        (cfg.import_dir / "claude" / f"{name}.json").write_text(
            json.dumps([{"id": keys[0], "verdict": "tie"}]), encoding="utf-8")
    manual.import_answers(cfg, "claude", "SYNTHETIC")
    judge_run.run_rounds(cfg, judge_fn=fake_judge, require_key=False)
    check(len(read_jsonl(cfg.round_file(1))) == 16, "new line judged by both judges")

    # Jev path with a fake endpoint; threshold chosen on the dev fixture first.
    def fake_jev(state, instructions, config):
        top = {"A": 0.8, "B": 0.1, "tie": 0.1} if len(state["translation_A"]) % 2 else \
              {"A": 0.1, "B": 0.8, "tie": 0.1}
        return {"model": "fake", "answers": {"verdict": {"probabilities": top}}}

    jev_cfg = make_config(work / "jev", provider="jev")
    data.freeze_main(jev_cfg)
    translate.run_translation(jev_cfg, FakeTranslator())
    judge_run.choose_jev_threshold(jev_cfg, FakeTranslator(), fake_jev, require_key=False)
    judge_run.run_rounds(jev_cfg, jev_fn=fake_jev, require_key=False)
    record = read_jsonl(jev_cfg.round_file(1))[0]
    check(set(record["probabilities"]) == {"A", "B", "tie"}, "jev stores the probability vector")
    check(judge_run.jev_verdict({"A": 0.4, "B": 0.35, "tie": 0.25}, 0.5) == "review",
          "low jev probability becomes review")

    analysis.summarise(cfg)
    analysis.run_panel(cfg)
    panel = read_json(cfg.results_dir / "panel.json")
    check("thin" in panel["note"], "two-judge panel is called thin")
    check(analysis.council_verdict(["direct", "pivot"]) == "review"
          and analysis.council_verdict(["pivot", "pivot", "direct"]) == "pivot", "council rule")

    mapping = {"x": "direct"}
    check(judge_core.to_system("A", "x", 1, mapping) == "direct"
          and judge_core.to_system("A", "x", 2, mapping) == "pivot", "round 2 swaps A and B")

    calibration.export_sheet(cfg)
    sheet = calibration.sheet_path(cfg).read_text(encoding="utf-8-sig")
    check(all(w not in sheet.lower() for w in ("direct", "pivot", "gemini", "claude")),
          "reviewer sheet is blind")
    rows = list(csv.DictReader(io.StringIO(sheet)))
    check(all(not r["verdict"] for r in rows) and len(rows) == 7, "3 main + 4 anime, empty verdicts")
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=calibration.COLUMNS, delimiter=";", lineterminator="\n")
    writer.writeheader()
    for i, row in enumerate(rows):
        row["verdict"] = ("A", "B", "tie", "review", "a", "B", "A")[i]
        writer.writerow(row)
    calibration.filled_path(cfg).write_text(out.getvalue(), encoding="utf-8-sig")
    calibration.run_kappa(cfg)
    kappa = read_json(cfg.results_dir / "kappa.json")
    check(set(kappa["judges"]) == {"gemini", "claude"}, "kappa per judge")
    story.build_story(cfg)
    check((cfg.results_dir / "story_candidates.md").exists(), "story candidates written")

    reverse = make_config(work, src_code="tur_Latn", tgt_code="jpn_Jpan")
    translate.run_translation(reverse, FakeTranslator())
    check(reverse.results_dir != cfg.results_dir and reverse.outputs_file("main").exists(),
          "reverse direction has its own results folder")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-model", action="store_true")
    parser.add_argument("--keep", help="directory for the SYNTHETIC work files")
    args = parser.parse_args()
    work = Path(args.keep) if args.keep else Path(tempfile.mkdtemp(prefix="p4_SYNTHETIC_"))
    if work.exists() and any(work.iterdir()):
        print(f"smoke: --keep directory must be empty or new: {work}")
        return 2
    work.mkdir(parents=True, exist_ok=True)
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log):
            run(work, args.real_model)
        status = 0
    except BaseException:
        status = 1
        raise
    finally:
        (work / "smoke_log.txt").write_text(log.getvalue(), encoding="utf-8")
        print(f"smoke (SYNTHETIC): checks_run={len(CHECKS)} log={work / 'smoke_log.txt'}")
        if CHECKS:
            print(f"last check: {CHECKS[-1]}")
    print("smoke: PASSED")
    return status


if __name__ == "__main__":
    sys.exit(main())

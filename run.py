"""Command line entry point:  python run.py <step> [options]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from p4 import analysis, calibration, data, judge_run, manual, metrics, providers, story, translate
from p4.config import DEFAULT_SRC, DEFAULT_TGT, Config
from p4.io_utils import PipelineError, say, setup_logging

STEPS = ["check-data", "freeze", "translate", "metrics", "jev-threshold", "judge",
         "export-manual", "import-manual", "analyze", "panel", "reviewer-export", "kappa", "story"]


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("--project-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--src", default=DEFAULT_SRC)
    parser.add_argument("--tgt", default=DEFAULT_TGT)
    parser.add_argument("--provider", choices=["gemini", "jev"], default="gemini")
    parser.add_argument("--judge-name", help="for export-manual / import-manual, e.g. claude")
    parser.add_argument("--judge-n", type=int, help="main-set items judged (default 150 API, 60 manual)")
    parser.add_argument("--model", help="Gemini model name")
    parser.add_argument("--model-label", default="not recorded",
                        help="import-manual: which chat model you used")
    parser.add_argument("--rpm", type=float, help="judge requests per minute")
    parser.add_argument("--review-threshold", type=float, help="Jev threshold set by hand")
    parser.add_argument("--score-unfinished", action="store_true",
                        help="score/judge outputs that hit the length limit or are empty, as they are")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="analyse complete judges even if another judge is unfinished")
    parser.add_argument("--force", action="store_true", help="export-manual: rebuild the export")
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> Config:
    cfg = Config(project_dir=Path(args.project_dir), src_code=args.src, tgt_code=args.tgt,
                 provider=args.provider, judge_n=args.judge_n,
                 review_threshold=args.review_threshold, score_unfinished=args.score_unfinished)
    if args.model:
        cfg.gemini_model = args.model
    if args.rpm:
        cfg.requests_per_minute = args.rpm
    return cfg


def run_judge(cfg: Config) -> None:
    if judge_run.run_rounds(cfg):
        return
    if cfg.provider == "gemini":
        say("judge: falling back to MANUAL mode (prompts are written to disk)")
        manual.export_batches(cfg, "gemini")
    else:
        say("judge: Jev skipped")


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = build_config(args)
    setup_logging(cfg.results_dir)
    needs_name = args.step in ("export-manual", "import-manual")
    try:
        if needs_name and not args.judge_name:
            raise PipelineError(f"{args.step} needs --judge-name (e.g. claude or gemini)")
        actions = {
            "check-data": lambda: data.check_data(cfg),
            "freeze": lambda: data.freeze_main(cfg),
            "translate": lambda: translate.run_translation(cfg),
            "metrics": lambda: metrics.run_metrics(cfg),
            "jev-threshold": lambda: judge_run.choose_jev_threshold(cfg),
            "judge": lambda: run_judge(cfg),
            "export-manual": lambda: manual.export_batches(cfg, args.judge_name, args.force),
            "import-manual": lambda: manual.import_answers(cfg, args.judge_name, args.model_label),
            "analyze": lambda: analysis.summarise(cfg, args.allow_incomplete),
            "panel": lambda: analysis.run_panel(cfg, args.allow_incomplete),
            "reviewer-export": lambda: calibration.export_sheet(cfg),
            "kappa": lambda: calibration.run_kappa(cfg, args.allow_incomplete),
            "story": lambda: story.build_story(cfg, args.allow_incomplete),
        }
        actions[args.step]()
    except PipelineError as exc:
        say(f"STOP: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

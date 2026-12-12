"""Generate project4_ja_tr.ipynb. The notebook embeds the p4/ modules verbatim.

  python tools/build_notebook.py          (re-run after editing anything in p4/)
  python tools/build_notebook.py --check  (fail if the committed notebook is stale)
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "project4_ja_tr.ipynb"
MODULES = ["__init__", "config", "io_utils", "data", "translate", "metrics", "judge_core",
           "manual", "providers", "judge_run", "analysis", "calibration", "story"]


def _lines(text: str) -> list[str]:
    return text.strip("\n").splitlines(keepends=True)


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": _lines(text)}


INTRO = """
# Project 4: Japanese → Turkish, direct vs. pivot through English

**This notebook has not been run on a real Colab T4.** Run the cells from top to bottom. Every cell is safe to re-run.

Before you start:
1. *Runtime → Change runtime type → T4 GPU*.
2. *Secrets* (key icon on the left): add `GEMINI_API_KEY` (and optionally `TYPESAFE_API_KEY`), and switch on *Notebook access*.
3. Accept the terms at https://huggingface.co/datasets/openlanguagedata/flores_plus and download `devtest/jpn_Jpan.jsonl` and `devtest/tur_Latn.jsonl` (for Jev also the two files under `dev/`). Upload them to `PROJECT_DIR/data/flores_plus/devtest/` (and `.../dev/`) on Drive.
4. Optional: upload your `anime_subtitles.jsonl` to `PROJECT_DIR/data/`.
"""

CELL0 = """
ALLOW_CPU = False  # True = run without a GPU (the full main set is then very slow)

import importlib.metadata as md_
import torch

print("cuda_available:", torch.cuda.is_available())
print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
for name in ["torch", "transformers", "sacrebleu", "scikit-learn", "google-genai"]:
    try:
        print(name, md_.version(name))
    except md_.PackageNotFoundError:
        print(name, "not installed")
if not torch.cuda.is_available() and not ALLOW_CPU:
    raise SystemExit("No GPU. Choose Runtime > Change runtime type > T4 GPU, or set ALLOW_CPU = True.")
print("cell 0 done: runtime checked")
"""

CELL1 = """
import importlib.metadata as md_
import subprocess
import sys


def major(package):
    try:
        return int(md_.version(package).split(".")[0])
    except md_.PackageNotFoundError:
        return None


wanted = []
if major("transformers") is None:
    wanted.append("transformers")
if major("sacrebleu") is None:
    wanted.append("sacrebleu==2.6.0")
if major("scikit-learn") is None:
    wanted.append("scikit-learn")
if (major("google-genai") or 0) < 3:  # the judge uses the Interactions API of google-genai 3.x
    wanted.append("google-genai>=3.9,<4")
if wanted:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *wanted], check=True)
print("cell 1 done: installed", len(wanted), "packages", " ".join(wanted))
"""

CELL2 = """
import os
import sys
from pathlib import Path

from google.colab import drive

drive.mount("/content/drive")
PROJECT_DIR = Path("/content/drive/MyDrive/nlp_project4")  # all inputs and outputs live here
CODE_DIR = PROJECT_DIR / "code"
(CODE_DIR / "p4").mkdir(parents=True, exist_ok=True)
for sub in ["data/flores_plus/devtest", "data/flores_plus/dev", "results"]:
    (PROJECT_DIR / sub).mkdir(parents=True, exist_ok=True)
os.chdir(CODE_DIR)
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
print("cell 2 done: PROJECT_DIR =", PROJECT_DIR)
"""

CELL2C = """
import importlib

for name in [m for m in list(sys.modules) if m == "p4" or m.startswith("p4.")]:
    del sys.modules[name]  # pick up the files written above
importlib.invalidate_caches()

from p4 import analysis, calibration, data, judge_run, manual, metrics, providers, story, translate
from p4.config import Config
from p4.io_utils import PipelineError, setup_logging

# ---- settings -------------------------------------------------------------
SRC, TGT = "jpn_Jpan", "tur_Latn"  # swap for the reverse direction
cfg = Config(project_dir=PROJECT_DIR, src_code=SRC, tgt_code=TGT)
cfg.score_unfinished = False  # see the message from cell 6 before changing this
setup_logging(cfg.results_dir)
print("cell 2c done: pipeline imported, direction", SRC, "->", TGT)
"""

CELL3 = """
data.check_data(cfg)
print("cell 3 done: input files checked")
"""

CELL4 = """
checksum = data.freeze_main(cfg)
print("cell 4 done: frozen_main sha256", checksum)
"""

CELL5 = """
translate.run_translation(cfg)  # resumes: items already in outputs.jsonl are skipped
print("cell 5 done: translations in", cfg.results_dir)
"""

CELL6 = """
report = metrics.run_metrics(cfg)
print("cell 6 done: metrics in", cfg.results_dir / "metrics.json")
"""

CELL7 = """
import os
from google.colab import userdata

for name in ["GEMINI_API_KEY", "TYPESAFE_API_KEY"]:
    try:
        value = userdata.get(name)
        if value:
            os.environ[name] = value
    except Exception as error:  # secret missing or notebook access off
        print(name, "not available:", type(error).__name__)

cfg.requests_per_minute = 5.0   # set to your free-tier limit (shown in Google AI Studio)
cfg.gemini_model = "gemini-3.6-flash"  # do not change once judging has started
cfg.judge_n = None              # None = 150 main items by API, 60 in manual mode
RUN_JEV = True                  # skipped automatically without TYPESAFE_API_KEY
# "manual": no Gemini API calls (the free tier allowed only 20 requests per day).
# Decide before the first Gemini step: it fixes the subset (150 by API, 60 manual).
GEMINI_MODE = "manual"          # or "api"
MANUAL_JUDGES = ["claude"] + (["gemini"] if GEMINI_MODE == "manual" else [])
# Which chat model you actually used; stored with the imported verdicts.
MODEL_LABELS = {"claude": "Claude Sonnet 5.5 (manual chat)", "gemini": "Gemini 4 Hydrogen (manual chat)"}


def attempt(label, function):
    try:
        return function()
    except PipelineError as error:
        print("STOP", label, "-", error)


# The Jev threshold must be fixed before any devtest judgment exists.
if RUN_JEV and providers.has_key("jev"):
    attempt("jev threshold", lambda: judge_run.choose_jev_threshold(cfg))

cfg.provider = "gemini"
if GEMINI_MODE == "api":
    if not attempt("gemini", lambda: judge_run.run_rounds(cfg)) and not providers.has_key("gemini"):
        print("no GEMINI_API_KEY: falling back to MANUAL mode for gemini")
        MANUAL_JUDGES.append("gemini")

if RUN_JEV and providers.has_key("jev") and (cfg.results_dir / "jev_threshold.json").exists():
    cfg.provider = "jev"
    attempt("jev", lambda: judge_run.run_rounds(cfg))
    cfg.provider = "gemini"
elif RUN_JEV:
    print("Jev skipped (no key or no threshold)")

for judge_name in MANUAL_JUDGES:
    attempt("export " + judge_name, lambda: manual.export_batches(cfg, judge_name))
    answers = list((cfg.import_dir / judge_name).glob("*.json"))
    if answers:
        attempt("import " + judge_name, lambda: manual.import_answers(cfg, judge_name, MODEL_LABELS.get(judge_name, "not recorded")))
    else:
        print("no pasted answers yet in", cfg.import_dir / judge_name)
print("cell 7 done: judge records in", cfg.results_dir)
"""

CELL8A = """
calibration.export_sheet(cfg)  # never overwrites an existing sheet
print("cell 8a done: give", calibration.sheet_path(cfg), "to the bilingual reviewer;")
print("save the filled copy as", calibration.filled_path(cfg))
"""

CELL8B = """
for label, step in [("analyze", analysis.summarise), ("panel", analysis.run_panel),
                    ("kappa", calibration.run_kappa), ("story", story.build_story)]:
    try:
        step(cfg)
    except PipelineError as error:
        print("STOP", label, "-", error)
print("cell 8b done: results in", cfg.results_dir)
"""


def build() -> None:
    cells = [md(INTRO), md("## 0. Runtime check"), code(CELL0), md("## 1. Install what is missing"),
             code(CELL1), md("## 2. Google Drive and PROJECT_DIR"), code(CELL2),
             md("## 2b. Pipeline code\nThe same files as in the repository, written to "
                "`PROJECT_DIR/code`. Just run these cells.")]
    for name in MODULES:
        source = (ROOT / "p4" / f"{name}.py").read_text(encoding="utf-8")
        cells.append(code(f"%%writefile p4/{name}.py\n{source}"))
    cells += [md("## 2c. Import and settings"), code(CELL2C),
              md("## 3. Data: check files and checksums"), code(CELL3),
              md("## 4. Freeze the main test set (kept if it exists)"), code(CELL4),
              md("## 5. Direct and pivot translation (NLLB, fp32, 4 beams)"), code(CELL5),
              md("## 6. BLEU and chrF++"), code(CELL6),
              md("## 7. Judge rounds 1–3\nResumable. Manual-mode caveat: items in one batch share "
                 "the chat context. Open a **new** (private/incognito) chat for every file."),
              code(CELL7), md("## 8. Reviewer sheet"), code(CELL8A),
              md("## 8 (continued). Analysis and kappa from the filled sheet"), code(CELL8B)]
    for index, cell in enumerate(cells):
        cell["id"] = f"cell-{index:02d}"
    notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
                "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                             "kernelspec": {"name": "python3", "display_name": "Python 3"},
                             "language_info": {"name": "python"}}}
    OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"notebook: cells={len(cells)} file={OUT}")


def check() -> int:
    """Fail if the committed notebook is stale or invalid. Does not modify it."""
    global OUT
    committed = OUT
    with tempfile.TemporaryDirectory() as folder:
        OUT = Path(folder) / committed.name
        build()
        fresh = json.loads(OUT.read_text(encoding="utf-8"))
        OUT = committed
    nbformat.validate(nbformat.read(committed, as_version=4))
    if json.loads(committed.read_text(encoding="utf-8")) != fresh:
        print(f"stale: {committed} ; run: python tools/build_notebook.py")
        return 1
    print(f"in sync: {committed} cells={len(fresh['cells'])}")
    return 0


if __name__ == "__main__":
    if "--check" in sys.argv[1:]:
        sys.exit(check())
    build()

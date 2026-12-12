"""All settings and all file locations live here."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_SRC = "jpn_Jpan"
DEFAULT_TGT = "tur_Latn"
LANGUAGE_NAMES = {"jpn_Jpan": "Japanese", "tur_Latn": "Turkish", "eng_Latn": "English"}


@dataclass
class Config:
    project_dir: Path = Path(".")
    src_code: str = DEFAULT_SRC
    tgt_code: str = DEFAULT_TGT
    pivot_code: str = "eng_Latn"

    # --- translation (fixed by the course) ---
    model_name: str = "facebook/nllb-200-distilled-600M"
    # Official main-branch commit, pinned. Without it transformers 5 can fetch weights
    # from an unmerged auto-conversion pull request instead.
    model_revision: str | None = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
    num_beams: int = 4
    seed: int = 42
    # NLLB has 1024 positions. This is a ceiling, not a target: an output that
    # reaches it is flagged as unfinished (see translate.py).
    max_new_tokens: int = 1000
    # If True, unfinished/empty outputs are scored and judged as they are (never
    # dropped). If False (default), metrics and judging stop and list their ids.
    score_unfinished: bool = False

    # --- test data ---
    expected_main_count: int = 1012

    # --- judge ---
    # None -> 150 in API mode, 60 in MANUAL mode. Set a number to force it.
    judge_n: int | None = None
    judge_n_api_default: int = 150
    judge_n_manual_default: int = 60
    provider: str = "gemini"  # "gemini" or "jev"
    gemini_model: str = "gemini-3.6-flash"
    # Free-tier limits are shown only in Google AI Studio. Set this to yours.
    requests_per_minute: float = 5.0
    judge_max_output_tokens: int = 16384  # thinking tokens count against this
    max_retries: int = 6
    backoff_base_seconds: float = 5.0
    backoff_max_seconds: float = 300.0
    request_timeout_seconds: float = 300.0
    batch_size: int = 15  # items per MANUAL-mode chat

    # --- Jev (optional third judge) ---
    jev_model: str = "jev-1.14.0"
    jev_url: str = "https://api.typesafe.ai/v1/systemone"
    review_threshold: float | None = None  # None -> chosen on FLORES dev
    jev_calibration_n: int = 20
    jev_target_consistency: float = 0.9

    # --- analysis ---
    reviewer_n: int = 40
    redundancy_agreement: float = 0.95
    bootstrap_samples: int = 1000

    # ------------------------------------------------------------------ paths
    @property
    def is_default_direction(self) -> bool:
        return (self.src_code, self.tgt_code) == (DEFAULT_SRC, DEFAULT_TGT)

    def _per_direction(self, base: str) -> Path:
        root = Path(self.project_dir) / base
        if self.is_default_direction:
            return root
        return root / f"{self.src_code}__{self.tgt_code}"

    @property
    def data_dir(self) -> Path:
        return Path(self.project_dir) / "data"

    @property
    def flores_dir(self) -> Path:
        return self.data_dir / "flores_plus"

    @property
    def frozen_main(self) -> Path:
        # One file holds both languages, so both directions share the same items.
        return self.data_dir / "frozen_main.jsonl"

    @property
    def anime_file(self) -> Path:
        return self.data_dir / "anime_subtitles.jsonl"

    @property
    def results_dir(self) -> Path:
        return self._per_direction("results")

    @property
    def export_dir(self) -> Path:
        return self._per_direction("judge_export")

    @property
    def import_dir(self) -> Path:
        return self._per_direction("judge_import")

    @property
    def reviewer_dir(self) -> Path:
        return self._per_direction("reviewer")

    def outputs_file(self, set_name: str) -> Path:
        name = "outputs.jsonl" if set_name == "main" else f"outputs_{set_name}.jsonl"
        return self.results_dir / name

    def round_file(self, round_no: int) -> Path:
        return self.results_dir / f"judge_round{round_no}.jsonl"

    def language_name(self, code: str) -> str:
        return LANGUAGE_NAMES.get(code, code)

    def as_record(self) -> dict:
        record = asdict(self)
        record["project_dir"] = str(self.project_dir)
        return record

"""Direct and pivot translation with one NLLB checkpoint.

No truncation anywhere: inputs longer than the model's positions stop the run,
and outputs that reach the generation ceiling are flagged, not accepted.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .config import Config
from .data import load_sets
from .io_utils import (PipelineError, append_jsonl, now_iso, read_json, read_jsonl, say,
                       sha256_file, update_run_record)

TRAINING_LENGTH_TOKENS = 512  # model card: trained on inputs up to this length


@dataclass
class Generation:
    text: str
    input_tokens: int
    output_tokens: int
    hit_limit: bool


class NllbTranslator:
    def __init__(self, cfg: Config) -> None:
        import torch
        import transformers
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)

        self.cfg = cfg
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, revision=cfg.model_revision)
        # transformers 5 names the argument "dtype"; 4.x names it "torch_dtype".
        major = int(transformers.__version__.split(".")[0])
        dtype_argument = "dtype" if major >= 5 else "torch_dtype"
        model = AutoModelForSeq2SeqLM.from_pretrained(
            cfg.model_name, revision=cfg.model_revision, use_safetensors=False,
            **{dtype_argument: torch.float32})
        self.model = model.to(self.device).eval()
        # The checkpoint ships max_length=200. We use max_new_tokens instead, and
        # forced EOS must stay off or a cut output would look finished.
        self.model.generation_config.max_length = None
        self.model.generation_config.forced_eos_token_id = None
        self.max_input = int(self.model.config.max_position_embeddings)
        if cfg.max_new_tokens >= self.max_input:
            raise PipelineError(f"max_new_tokens={cfg.max_new_tokens} must be < {self.max_input}")
        self.eos = self.model.config.eos_token_id

    def language_id(self, code: str) -> int:
        token_id = self.tokenizer.convert_tokens_to_ids(code)
        if token_id is None or token_id == self.tokenizer.unk_token_id:
            raise PipelineError(f"unknown NLLB language code: {code}")
        return token_id

    def describe(self) -> dict:
        generation = self.model.generation_config.to_dict()
        return {
            "device": self.device,
            "gpu": self.torch.cuda.get_device_name(0) if self.device == "cuda" else None,
            "dtype": str(next(self.model.parameters()).dtype),
            "model_commit": self.cfg.model_revision,
            "max_input_tokens": self.max_input,
            "generation_config": generation,
            "generate_arguments": {"num_beams": self.cfg.num_beams, "do_sample": False,
                                   "max_new_tokens": self.cfg.max_new_tokens},
            "language_token_ids": {c: self.language_id(c) for c in
                                   (self.cfg.src_code, self.cfg.pivot_code, self.cfg.tgt_code)},
        }

    def translate(self, text: str, src: str, tgt: str, item_id: str) -> Generation:
        self.tokenizer.src_lang = src
        encoded = self.tokenizer(text, return_tensors="pt")  # no truncation, no max_length
        n_input = int(encoded["input_ids"].shape[1])
        if n_input > self.max_input:
            raise PipelineError(f"input too long, not cut: id={item_id} step={src}->{tgt} "
                                f"tokens={n_input} model_max={self.max_input}")
        encoded = encoded.to(self.device)
        with self.torch.inference_mode():
            sequences = self.model.generate(
                **encoded,
                forced_bos_token_id=self.language_id(tgt),
                num_beams=self.cfg.num_beams,
                do_sample=False,
                max_new_tokens=self.cfg.max_new_tokens,
            )
        # Batch size 1. Position 0 is the decoder start token (same id as EOS in
        # NLLB), so a finished output is one whose LAST token is EOS.
        generated = sequences[0].tolist()[1:]
        hit = len(generated) >= self.cfg.max_new_tokens or not generated or generated[-1] != self.eos
        decoded = self.tokenizer.decode(sequences[0], skip_special_tokens=True)
        return Generation(decoded, n_input, len(generated), hit)


def _translate_item(translator, cfg: Config, set_name: str, item: dict) -> dict:
    key = f"{set_name}-{item['id']}"
    direct = translator.translate(item["source"], cfg.src_code, cfg.tgt_code, key)
    english = translator.translate(item["source"], cfg.src_code, cfg.pivot_code, key)
    if english.text.strip():
        final = translator.translate(english.text, cfg.pivot_code, cfg.tgt_code, key)
    else:
        final = Generation("", 0, 0, False)
    steps = {"direct": direct, "english_pivot_intermediate": english, "pivot_final": final}
    return {
        "id": item["id"],
        "source": item["source"],
        "reference": item["reference"],
        "direct": direct.text,
        "english_pivot_intermediate": english.text,
        "pivot_final": final.text,
        "flags": [f"hit_limit:{n}" for n, g in steps.items() if g.hit_limit]
                 + [f"empty:{n}" for n, g in steps.items() if not g.text.strip()],
        "tokens": {n: [g.input_tokens, g.output_tokens] for n, g in steps.items()},
        "device": translator.device,
    }


def settings_key(cfg: Config) -> dict:
    """Settings that must not change between two runs that share an output file."""
    return {"model_name": cfg.model_name, "model_revision": cfg.model_revision,
            "num_beams": cfg.num_beams, "seed": cfg.seed, "max_new_tokens": cfg.max_new_tokens,
            "dtype": "float32", "src_code": cfg.src_code, "pivot_code": cfg.pivot_code,
            "tgt_code": cfg.tgt_code}


def _pending(cfg: Config, set_name: str, items: list[dict]) -> list[dict]:
    done = {row["id"]: row for row in read_jsonl(cfg.outputs_file(set_name))}
    changed = [i["id"] for i in items if i["id"] in done and
               (done[i["id"]]["source"], done[i["id"]]["reference"]) != (i["source"], i["reference"])]
    if changed:
        raise PipelineError(f"{set_name}: input text changed after translation for ids {changed}; "
                            f"move {cfg.outputs_file(set_name)} away to redo them")
    unknown = sorted(set(done) - {i["id"] for i in items})
    if unknown:
        raise PipelineError(f"{cfg.outputs_file(set_name)} has ids not in the input: {unknown}")
    return [i for i in items if i["id"] not in done]


def run_translation(cfg: Config, translator=None) -> None:
    sets = load_sets(cfg)
    previous = read_json(cfg.results_dir / "run_record.json").get("translation", {})
    has_outputs = any(cfg.outputs_file(name).exists() for name in sets)
    if has_outputs and previous and previous.get("settings") != settings_key(cfg):
        raise PipelineError("translation settings differ from the ones that produced the existing "
                            f"outputs; see {cfg.results_dir / 'run_record.json'}")
    pending = {name: _pending(cfg, name, items) for name, items in sets.items()}
    total = sum(len(v) for v in pending.values())
    if total:
        translator = translator or NllbTranslator(cfg)
        info = {"settings": settings_key(cfg), "started": previous.get("started", now_iso()),
                "runs": previous.get("runs", []) + [{"at": now_iso(), "items_to_do": total,
                                                     **translator.describe()}],
                **translator.describe()}
        update_run_record(cfg.results_dir, "translation", info)

    failures: list[str] = []
    for set_name, items in pending.items():
        for position, item in enumerate(items, start=1):
            try:
                row = _translate_item(translator, cfg, set_name, item)
            except PipelineError:
                raise
            except Exception as exc:  # logged with its id; retried on the next run
                failures.append(f"{set_name}-{item['id']}")
                append_jsonl(cfg.results_dir / "translation_failures.jsonl",
                             {"set": set_name, "id": item["id"], "error": repr(exc), "at": now_iso()})
                continue
            append_jsonl(cfg.outputs_file(set_name), row)
            if position % 25 == 0 or position == len(items):
                say(f"translate {set_name}: {position}/{len(items)}")

    for set_name, items in sets.items():
        rows = read_jsonl(cfg.outputs_file(set_name))
        flagged = [f"{r['id']}[{','.join(r['flags'])}]" for r in rows if r["flags"]]
        long_ids = [r["id"] for r in rows
                    if max(v[0] for v in r["tokens"].values()) > TRAINING_LENGTH_TOKENS]
        say(f"translate {set_name}: done={len(rows)}/{len(items)} flagged={len(flagged)} "
            f"inputs_over_{TRAINING_LENGTH_TOKENS}={len(long_ids)} file={cfg.outputs_file(set_name)}")
        if flagged:
            say(f"  unfinished or empty: {' '.join(flagged)}")
        if long_ids:
            say(f"  over training length (not cut): {' '.join(long_ids)}")
    update_run_record(cfg.results_dir, "output_checksums",
                      {name: sha256_file(cfg.outputs_file(name))
                       for name in sets if cfg.outputs_file(name).exists()})
    if failures:
        raise PipelineError(f"{len(failures)} items failed (re-run to retry): {' '.join(failures)}")


def load_outputs(cfg: Config, set_name: str, items: list[dict]) -> list[dict]:
    """All outputs of one set in input order; stops if any item is missing or unfinished."""
    rows = {r["id"]: r for r in read_jsonl(cfg.outputs_file(set_name))}
    missing = [i["id"] for i in items if i["id"] not in rows]
    if missing:
        raise PipelineError(f"{set_name}: {len(missing)} items not translated yet: {missing}")
    stale = [i["id"] for i in items if rows[i["id"]]["source"] != i["source"]
             or rows[i["id"]]["reference"] != i["reference"]]
    if stale:
        raise PipelineError(f"{set_name}: outputs do not match the input text for ids {stale}")
    ordered = [rows[i["id"]] for i in items]
    flagged = [r["id"] for r in ordered if r["flags"]]
    if flagged and not cfg.score_unfinished:
        raise PipelineError(
            f"{set_name}: {len(flagged)} items have unfinished or empty outputs: {flagged}. "
            "Inspect them in the outputs file. To score them as they are (nothing is dropped), "
            "re-run with --score-unfinished.")
    return ordered

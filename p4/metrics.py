"""Corpus BLEU (the floor), chrF++, per-item chrF++ and a paired bootstrap test."""
from __future__ import annotations

from .config import Config
from .data import load_sets
from .io_utils import say, sha256_file, update_run_record, write_json, write_jsonl
from .translate import load_outputs

ROUTES = {"direct": "direct", "pivot": "pivot_final"}


def _metrics() -> dict:
    from sacrebleu.metrics import BLEU, CHRF
    # BLEU: sacrebleu default (13a tokenizer, case-sensitive). chrF++ = word_order 2.
    return {"bleu": BLEU(), "chrf++": CHRF(word_order=2)}


def corpus_scores(rows: list[dict], names: tuple[str, ...]) -> dict:
    references = [[r["reference"] for r in rows]]
    out: dict = {}
    for route, field in ROUTES.items():
        hypotheses = [r[field] for r in rows]
        out[route] = {}
        for name, metric in _metrics().items():
            if name not in names:
                continue
            score = metric.corpus_score(hypotheses, references)
            out[route][name] = {"score": score.score, "printed": str(score),
                                "signature": str(metric.get_signature())}
    return out


def paired_bootstrap(rows: list[dict], n_samples: int) -> dict:
    """sacrebleu paired bootstrap; 'direct' is the baseline."""
    from sacrebleu.significance import PairedTest

    systems = [(route, [r[field] for r in rows]) for route, field in ROUTES.items()]
    test = PairedTest(systems, _metrics(), [[r["reference"] for r in rows]],
                      test_type="bs", n_samples=n_samples)
    _, scores = test()
    names = [key for key in scores if key != "System"]
    out = {}
    for printed_name in names:
        results = scores[printed_name]
        key = "bleu" if printed_name.upper().startswith("BLEU") else "chrf++"
        out[key] = {  # sacrebleu returns numpy floats
            "p_value": float(results[1].p_value),
            "direct": {"mean": float(results[0].mean), "ci95_half_width": float(results[0].ci)},
            "pivot": {"mean": float(results[1].mean), "ci95_half_width": float(results[1].ci)},
        }
    out["n_samples"] = n_samples
    out["test"] = "sacrebleu PairedTest, paired bootstrap (bs)"
    return out


def per_item_chrf(rows: list[dict]) -> list[dict]:
    chrf = _metrics()["chrf++"]
    result = []
    for row in rows:
        scores = {route: chrf.sentence_score(row[field], [row["reference"]]).score
                  for route, field in ROUTES.items()}
        result.append({"id": row["id"], "chrf++_direct": scores["direct"],
                       "chrf++_pivot": scores["pivot"],
                       "gap_direct_minus_pivot": scores["direct"] - scores["pivot"]})
    return result


def run_metrics(cfg: Config) -> dict:
    sets = load_sets(cfg)
    report: dict = {"direction": f"{cfg.src_code}->{cfg.tgt_code}"}
    for set_name, items in sets.items():
        rows = load_outputs(cfg, set_name, items)
        # The anime set is too small for BLEU to mean anything; chrF++ only.
        names = ("bleu", "chrf++") if set_name == "main" else ("chrf++",)
        block = {"n": len(rows), "ids_unfinished_or_empty": [r["id"] for r in rows if r["flags"]],
                 "scores": corpus_scores(rows, names)}
        if set_name == "main":
            block["significance"] = paired_bootstrap(rows, cfg.bootstrap_samples)
        else:
            block["note"] = "too small for a headline number; BLEU not computed"
        report[set_name] = block
        item_file = cfg.results_dir / f"per_item_chrf{'' if set_name == 'main' else '_' + set_name}.jsonl"
        write_jsonl(item_file, per_item_chrf(rows))
        for route, scores in block["scores"].items():
            for name, entry in scores.items():
                say(f"metrics {set_name} {route} {name}={entry['score']:.4f} n={len(rows)} "
                    f"signature={entry['signature']}")
        say(f"metrics {set_name}: per-item file {item_file}")
    write_json(cfg.results_dir / "metrics.json", report)
    update_run_record(cfg.results_dir, "metrics",
                      {"sha256": sha256_file(cfg.results_dir / "metrics.json"),
                       "bootstrap_samples": cfg.bootstrap_samples,
                       "sacrebleu_seed": "SACREBLEU_SEED env var, default 12345"})
    say(f"metrics: wrote {cfg.results_dir / 'metrics.json'}")
    return report

"""API judge rounds with rate limiting, backoff and resume; Jev threshold choice."""
from __future__ import annotations

import time

from . import judge_core as core
from . import providers
from .config import Config
from .data import load_parallel
from .io_utils import (PipelineError, append_jsonl, now_iso, read_json, read_jsonl, redact, say,
                       update_run_record, write_json)

MAX_CONSECUTIVE_FAILURES = 5
PARSE_ATTEMPTS = 2


class Pacer:
    def __init__(self, requests_per_minute: float) -> None:
        self.interval = 60.0 / requests_per_minute
        self.last = 0.0

    def wait(self) -> None:
        delay = self.last + self.interval - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self.last = time.monotonic()


def call_with_backoff(cfg: Config, pacer: Pacer, call, label: str):
    for attempt in range(cfg.max_retries + 1):
        pacer.wait()
        try:
            return call()
        except providers.ProviderError as exc:
            if exc.kind not in ("rate_limit", "transient") or attempt == cfg.max_retries:
                raise
            delay = min(cfg.backoff_max_seconds, cfg.backoff_base_seconds * 2 ** attempt)
            delay = max(delay, exc.retry_after or 0)
            say(f"judge {label}: {exc.kind}, retry {attempt + 1}/{cfg.max_retries} in {delay:.0f}s")
            time.sleep(delay)


def judge_name_for(cfg: Config) -> str:
    return cfg.provider


def model_for(cfg: Config) -> str:
    return cfg.gemini_model if cfg.provider == "gemini" else cfg.jev_model


# ---------------------------------------------------------------- one item

def _jev_state(cfg: Config, item: dict, round_no: int, mapping: dict) -> dict:
    a, b = core.shown_candidates(item, round_no, mapping)
    state = {"source_language": cfg.language_name(cfg.src_code),
             "target_language": cfg.language_name(cfg.tgt_code),
             "source": item["source"], "translation_A": a, "translation_B": b}
    if round_no == 3:
        state["reference"] = item["reference"]
    return state


def _judge_gemini(cfg: Config, pacer: Pacer, item: dict, round_no: int, mapping: dict, judge_fn):
    prompt = core.single_prompt(cfg, item, round_no, mapping)
    label = f"round{round_no} {item['key']}"
    for attempt in range(1, PARSE_ATTEMPTS + 1):
        raw = call_with_backoff(cfg, pacer, lambda: judge_fn(prompt, cfg), label)
        try:
            verdict = core.parse_single(raw)
        except ValueError as exc:
            append_jsonl(cfg.results_dir / "judge_failures.jsonl",
                         {"judge_name": "gemini", "round": round_no, "key": item["key"],
                          "problem": f"parse failure (attempt {attempt}): {exc}", "raw": raw,
                          "at": now_iso()})
            say(f"judge {label}: parse failure attempt {attempt}")
            continue
        return core.make_record(item, round_no, "gemini", verdict, "api", cfg.gemini_model, raw)
    return None


def jev_verdict(probabilities: dict[str, float], threshold: float) -> str:
    top = max(probabilities, key=probabilities.get)
    return top if probabilities[top] >= threshold else "review"


def _judge_jev(cfg: Config, pacer: Pacer, item: dict, round_no: int, mapping: dict, threshold: float,
               jev_fn):
    state = _jev_state(cfg, item, round_no, mapping)
    response = call_with_backoff(
        cfg, pacer, lambda: jev_fn(state, core.instructions(cfg, round_no), cfg),
        f"round{round_no} {item['key']}")
    probabilities = providers.parse_jev(response)
    return core.make_record(
        item, round_no, "jev", jev_verdict(probabilities, threshold), "api",
        response.get("model", cfg.jev_model), raw=str(response.get("answers")),
        probabilities=probabilities, top_probability=max(probabilities.values()),
        review_threshold=threshold)


# ---------------------------------------------------------------- rounds

def run_rounds(cfg: Config, judge_fn=providers.judge, jev_fn=providers.jev_choice,
               require_key: bool = True) -> bool:
    """Run all three rounds for cfg.provider. Returns False if there is no key."""
    name = judge_name_for(cfg)
    if require_key and not providers.has_key(name):
        say(f"judge {name}: {providers.KEY_VARS[name]} is not set")
        return False
    items = core.load_items(cfg)
    if name == "gemini":  # one judge name = one model, also across resumed runs
        used = {r["model"] for n in core.ROUNDS for r in read_jsonl(cfg.round_file(n))
                if r["judge_name"] == name and r["mode"] == "api"}
        if used - {cfg.gemini_model}:
            raise PipelineError(f"gemini already judged with {sorted(used)}; keep that model "
                                f"(--model) or move the judge_round files away")
    keys = core.judge_subset(cfg, name, "api", items)
    mapping = core.ab_mapping(cfg, items)
    threshold = jev_threshold(cfg) if name == "jev" else None
    pacer = Pacer(cfg.requests_per_minute)
    failed: list[str] = []
    consecutive = 0
    update_run_record(cfg.results_dir, f"judge_{name}_api",
                      {"model": model_for(cfg), "requests_per_minute": cfg.requests_per_minute,
                       "max_output_tokens": cfg.judge_max_output_tokens if name == "gemini" else None,
                       "review_threshold": threshold, "items": len(keys), "seed": cfg.seed})
    for round_no in core.ROUNDS:
        records = core.load_records(cfg, round_no)
        pending = [k for k in keys if (name, k) not in records]
        say(f"judge {name} round{round_no}: total={len(keys)} already={len(keys) - len(pending)} "
            f"to_do={len(pending)}")
        for position, key in enumerate(pending, start=1):
            try:
                if name == "gemini":
                    record = _judge_gemini(cfg, pacer, items[key], round_no, mapping, judge_fn)
                else:
                    record = _judge_jev(cfg, pacer, items[key], round_no, mapping, threshold, jev_fn)
            except providers.ProviderError as exc:
                append_jsonl(cfg.results_dir / "judge_failures.jsonl",
                             {"judge_name": name, "round": round_no, "key": key,
                              "problem": redact(str(exc)), "kind": exc.kind, "at": now_iso()})
                if exc.kind == "too_long":
                    raise PipelineError(f"input too long for {name}, not cut: id={key}")
                if exc.kind in ("rate_limit", "auth"):
                    raise PipelineError(
                        f"judge {name} stopped ({exc.kind}) at round{round_no} {key}. Finished items "
                        "are saved; run again later to resume, or use manual mode. Details: "
                        f"{cfg.results_dir / 'judge_failures.jsonl'}")
                record = None
            except (ValueError, KeyError, TypeError) as exc:
                append_jsonl(cfg.results_dir / "judge_failures.jsonl",
                             {"judge_name": name, "round": round_no, "key": key,
                              "problem": f"bad response: {exc!r}", "at": now_iso()})
                record = None
            if record is None:
                failed.append(f"r{round_no}:{key}")
                consecutive += 1
                if consecutive >= MAX_CONSECUTIVE_FAILURES:
                    raise PipelineError(f"judge {name}: {consecutive} failures in a row: "
                                        f"{' '.join(failed)}")
                continue
            consecutive = 0
            core.save_records(cfg, round_no, [record])
            if position % 10 == 0 or position == len(pending):
                say(f"judge {name} round{round_no}: {position}/{len(pending)}")
    if failed:
        say(f"judge {name}: failed={len(failed)} (re-run to retry): {' '.join(failed)}")
    else:
        say(f"judge {name}: complete, rounds in {cfg.results_dir}")
    return True


# ---------------------------------------------------------------- Jev threshold

def calibration_file(cfg: Config):
    return cfg.results_dir / "jev_threshold.json"


def jev_threshold(cfg: Config) -> float:
    stored = read_json(calibration_file(cfg)).get("review_threshold")
    if cfg.review_threshold is not None:
        if stored is not None and stored != cfg.review_threshold:
            raise PipelineError(f"review_threshold={cfg.review_threshold} differs from the recorded "
                                f"{stored} in {calibration_file(cfg)}")
        if stored is None:
            write_json(calibration_file(cfg), {"review_threshold": cfg.review_threshold,
                                               "source": "set by hand in config", "at": now_iso()})
        return cfg.review_threshold
    if stored is None:
        raise PipelineError("no REVIEW_THRESHOLD yet; run the jev-threshold step first")
    return stored


def pick_threshold(pairs: list[tuple[dict, dict]], target: float) -> tuple[float, list[dict]]:
    """pairs: probabilities for (A/B order, swapped order) of each dev item.

    Rule fixed in advance: the smallest t in 0.40..0.90 such that, among dev
    items whose top probability is >= t in both orders, the two orders name the
    same translation in at least `target` of cases. If none, 0.90.
    """
    swap = {"A": "B", "B": "A", "tie": "tie"}
    table = []
    for step in range(40, 95, 5):
        t = step / 100
        confident = [(max(p, key=p.get), max(q, key=q.get)) for p, q in pairs
                     if max(p.values()) >= t and max(q.values()) >= t]
        agree = sum(first == swap[second] for first, second in confident)
        rate = agree / len(confident) if confident else None
        table.append({"threshold": t, "confident_items": len(confident), "consistency": rate})
    for row in table:
        if row["consistency"] is not None and row["consistency"] >= target:
            return row["threshold"], table
    return 0.90, table


def choose_jev_threshold(cfg: Config, translator=None, jev_fn=providers.jev_choice,
                         require_key: bool = True) -> None:
    """Uses a few FLORES *dev* items only, before any devtest judgment exists."""
    if calibration_file(cfg).exists():
        say(f"jev threshold: exists, kept: {calibration_file(cfg)} "
            f"value={read_json(calibration_file(cfg))['review_threshold']}")
        return
    if cfg.review_threshold is not None:
        jev_threshold(cfg)
        say(f"jev threshold: from config value={cfg.review_threshold}")
        return
    if require_key and not providers.has_key("jev"):
        say("jev: TYPESAFE_API_KEY is not set, skipping Jev (nothing else depends on it)")
        return
    seen = [str(cfg.round_file(r)) for r in core.ROUNDS if read_jsonl(cfg.round_file(r))]
    if seen:
        raise PipelineError("devtest judgments already exist, so the Jev threshold can no longer be "
                            f"chosen blind: {seen}. Either skip Jev, or set review_threshold in the "
                            "config by hand and say so in your report.")
    from .translate import NllbTranslator

    rows = {r["id"]: r for r in load_parallel(cfg, "dev")}
    ids = core.seeded_order(cfg, "jev-dev", list(rows))[:cfg.jev_calibration_n]  # dev only
    translator = translator or NllbTranslator(cfg)
    pacer = Pacer(cfg.requests_per_minute)
    pairs, details = [], []
    for item_id in ids:
        source = rows[item_id][cfg.src_code]
        key = f"dev-{item_id}"
        direct = translator.translate(source, cfg.src_code, cfg.tgt_code, key)
        english = translator.translate(source, cfg.src_code, cfg.pivot_code, key)
        pivot = translator.translate(english.text, cfg.pivot_code, cfg.tgt_code, key)
        if direct.hit_limit or english.hit_limit or pivot.hit_limit:
            raise PipelineError(f"dev calibration: unfinished output for id={key}")
        item = {"key": key, "source": source, "direct": direct.text, "pivot": pivot.text}
        both = []
        for round_no in (1, 2):
            state = _jev_state(cfg, item, round_no, {key: "direct"})
            response = call_with_backoff(
                cfg, pacer, lambda: jev_fn(state, core.instructions(cfg, round_no), cfg), key)
            both.append(providers.parse_jev(response))
        pairs.append((both[0], both[1]))
        details.append({"id": item_id, "order_1": both[0], "order_2": both[1]})
    threshold, table = pick_threshold(pairs, cfg.jev_target_consistency)
    write_json(calibration_file(cfg), {
        "review_threshold": threshold, "source": "FLORES dev split", "dev_ids": ids,
        "target_consistency": cfg.jev_target_consistency, "model": cfg.jev_model,
        "table": table, "items": details, "at": now_iso()})
    update_run_record(cfg.results_dir, "jev_threshold",
                      {"review_threshold": threshold, "dev_ids": ids})
    say(f"jev threshold: value={threshold} dev_items={len(ids)} file={calibration_file(cfg)}")

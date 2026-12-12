"""Facts as a graph: extract entities and relations from the SOURCE, then check the translations.

  python tools/graph_check.py export            # writes graph_export/graph_batch.txt (paste into ONE new chat)
  python tools/graph_check.py check             # reads graph_import/graph.json, writes results/graph_check.*

The chat sees only the Japanese source (no translation, no system names). Each entity carries its
standard English and Turkish spelling. `check` counts, per route, how many entities appear in the
output with one of those spellings (case-insensitive substring, so Turkish suffixes do not matter).
Relations are kept in the file for reading; they are not scored automatically.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "results" / "outputs.jsonl"
EXPORT = ROOT / "graph_export" / "graph_batch.txt"
IMPORT = ROOT / "graph_import" / "graph.json"
KATAKANA = re.compile(r"[\u30A0-\u30FF]{3,}")
N = 30
SEED = "graph-42"

PROMPT = """You are building a small fact graph from Japanese sentences. Work from the Japanese only.
For EACH sentence return one object. Reply with a JSON list only, no other text.

Fields:
  "id": the id given
  "entities": list of {"ja": text as in the sentence, "type": person|place|organisation|event|other,
                       "en": standard English spelling, "tr": standard Turkish spelling}
              only named things (people, places, organisations, events, titles of works, brands); no common nouns
  "relations": list of {"subject": ..., "predicate": ..., "object": ...} using the entity "en" names or plain facts
               (dates, numbers, roles, causes)

If you are unsure of a spelling, give your best standard spelling and add "unsure": true to that entity.
Do not invent entities that are not in the sentence.

Sentences:
"""


def rows():
    return [json.loads(l) for l in OUTPUTS.read_text(encoding="utf-8").splitlines() if l.strip()]


def chosen():
    pool = [r for r in rows() if KATAKANA.search(r["source"])]
    pool.sort(key=lambda r: hashlib.sha256(f"{SEED}:{r['id']}".encode()).hexdigest())
    return pool[:N], len(pool)


def export():
    items, size = chosen()
    EXPORT.parent.mkdir(exist_ok=True)
    EXPORT.write_text(PROMPT + "\n".join(f"{r['id']}\t{r['source']}" for r in items) + "\n", encoding="utf-8")
    print(f"pool={size} chosen={len(items)} file={EXPORT}")


def norm(s: str) -> str:
    return s.lower().replace("’", "'").replace("ı", "i").replace("İ", "i")


def check():
    if not IMPORT.exists():
        sys.exit(f"missing {IMPORT}")
    graph = json.loads(IMPORT.read_text(encoding="utf-8"))
    ids = {r["id"] for r in chosen()[0]}
    by_id = {str(g["id"]): g for g in graph}
    problems = {"missing_ids": sorted(ids - set(by_id)), "unknown_ids": sorted(set(by_id) - ids)}
    outs = {r["id"]: r for r in rows()}
    total, hit, detail = 0, {"direct": 0, "pivot_final": 0}, []
    for key in sorted(ids & set(by_id), key=int):
        for ent in by_id[key].get("entities", []):
            forms = [norm(ent[f]) for f in ("en", "tr") if ent.get(f)]
            if not forms:
                continue
            total += 1
            row = {"id": key, "ja": ent.get("ja"), "forms": forms, "unsure": bool(ent.get("unsure"))}
            for system in hit:
                ok = any(f in norm(outs[key][system]) for f in forms)
                hit[system] += ok
                row[system] = ok
            detail.append(row)
    result = {"entities": total, "found": hit, "sentences": len(ids & set(by_id)), **problems, "detail": detail}
    out = ROOT / "results" / "graph_check.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# Graph entity check: entities not found in an output", ""]
    for row in detail:
        miss = [s for s in hit if not row[s]]
        if miss:
            lines.append(f"- id {row['id']} `{row['ja']}` expected {row['forms']}: missing in {', '.join(miss)}"
                         + (" (spelling unsure)" if row["unsure"] else ""))
    (ROOT / "results" / "graph_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"sentences={result['sentences']} entities={total} direct_found={hit['direct']} pivot_found={hit['pivot_final']}"
          f" missing_ids={len(problems['missing_ids'])} unknown_ids={len(problems['unknown_ids'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["export", "check"])
    {"export": export, "check": check}[parser.parse_args().step]()

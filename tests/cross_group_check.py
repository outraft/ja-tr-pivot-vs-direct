"""Cross-group check: does a translation keep what must survive any language pair?

Works on any pair. Input: a JSONL file, one object per line, with the source text and
one or more system outputs. Default field names match results/outputs.jsonl.

  python tests/cross_group_check.py results/outputs.jsonl --out check.jsonl
  python tests/cross_group_check.py mine.jsonl --source src --fields sys_a sys_b

Checks (all per item, per system):
  empty    the output is empty
  numbers  every number in the source also appears in the output
           (numbers of 3+ digits only, written as digits; separators such as 6,387 / 6.387 are ignored;
           numbers written out as words in the output will be flagged: read the list)
  latin    every Latin-script word (names, brands, acronyms) in a NON-Latin source
           appears in the output unchanged (skipped when the source is Latin script)
  ratio    output length vs source length (characters) is within 0.3x-6x for a
           Latin-script target. Skipped for a Latin source, because lengths between scripts differ.

The console shows only counts. Item ids and details go to --out.
"""
import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

NUM = re.compile(r"\d[\d.,]*")
LATIN = re.compile(r"[A-Za-z][A-Za-z0-9\-]+")


def numbers(text: str) -> set[str]:
    text = unicodedata.normalize("NFKC", text)
    found = {re.sub(r"[.,]", "", m).strip() for m in NUM.findall(text)}
    # One- and two-digit numbers are often written out as words ("4" -> "dört"), so they are ignored.
    return {n for n in found if len(n) >= 3}


def mostly_latin(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum("LATIN" in unicodedata.name(c, "") for c in letters) / len(letters) > 0.8


def check(source: str, output: str, latin_source: bool) -> list[str]:
    problems = []
    if not output.strip():
        return ["empty"]
    if numbers(source) - numbers(output):
        problems.append("numbers")
    if not latin_source:
        low = output.lower()
        if any(w.lower() not in low for w in LATIN.findall(source)):
            problems.append("latin")
    if not latin_source and mostly_latin(output):
        ratio = len(output) / max(1, len(source))
        if not 0.3 <= ratio <= 6:
            problems.append("ratio")
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file")
    parser.add_argument("--source", default="source", help="field holding the source text")
    parser.add_argument("--fields", nargs="+", default=["direct", "pivot_final"], help="output fields to check")
    parser.add_argument("--out", help="write failing items here (JSONL)")
    args = parser.parse_args(argv)
    rows = [json.loads(line) for line in Path(args.file).read_text(encoding="utf-8").splitlines() if line.strip()]
    counts = {f: {} for f in args.fields}
    failing = []
    for row in rows:
        src = row[args.source]
        latin_source = mostly_latin(src)
        for field in args.fields:
            for problem in check(src, row[field], latin_source):
                counts[field][problem] = counts[field].get(problem, 0) + 1
                failing.append({"id": row.get("id"), "system": field, "check": problem})
    print(f"items={len(rows)}")
    for field, found in counts.items():
        print(f"{field}: " + (" ".join(f"{k}={v}" for k, v in sorted(found.items())) or "no failures"))
    if args.out:
        Path(args.out).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in failing) + "\n", encoding="utf-8")
        print(f"details: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

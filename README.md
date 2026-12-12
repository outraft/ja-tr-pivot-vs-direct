# Japanese → Turkish: direct translation vs. pivot through English

University NLP course project (Project 4): a small, reproducible evaluation pipeline for a pair with two non-English endpoints.

**Contents:** [Question](#question) · [Pipeline](#pipeline) · [Results](#results) · [Method](#method) · [Setup](#setup) · [Data](#data) · [Colab](#run-on-colab) · [Local](#run-locally) · [Manual judging](#manual-judging) · [Reviewer](#bilingual-reviewer) · [Repository](#repository) · [Tests and CI](#tests-and-ci) · [Status](#status) · [Limitations](#limitations) · [Decisions](#design-decisions-and-assumptions) · [Risks](#risks-to-a-fair-comparison) · [Compliance](#compliance) · [Not run](#not-run-not-tested-not-completed) · [Troubleshooting](#troubleshooting)

## Question

Does one direct Japanese → Turkish call do better than going through English, with the same model on the same inputs? The pivot is the realistic baseline because direct Japanese–Turkish data is scarce.

| Route | Calls | Path |
|---|---|---|
| **direct** | 1 | `jpn_Jpan → tur_Latn` |
| **pivot** | 2 | `jpn_Jpan → eng_Latn → tur_Latn` (the English string is saved for every item) |

## Pipeline

```
FLORES+ devtest (1012) ──► freeze ──► translate (direct + pivot) ──► BLEU, chrF++, paired bootstrap
subtitle lines (optional) ──────────────┘          │
                                                   ├──► LLM judges: 3 blind rounds ──► panel
                                                   └──► blind reviewer sheet ──► Cohen's kappa
                                                                         results/
```

## Results

Aggregates from the run of 2026-12-10 to 2026-12-12 (Colab T4 for translation, manual judge chats, one reviewer). The `results/` folder itself is not committed because it holds FLORES+ text; rerun the pipeline to regenerate it (see [Run locally](#run-locally)). The raw numbers behind this table (metrics, judge summaries, panel, kappa, graph check) are in [`results_summary.json`](results_summary.json): aggregates only, no sentences or item ids. Where two numbers are shown they are `gemini / claude`.

| Main set (gemini / claude) | Direct | Pivot |
|---|---|---|
| BLEU (±95% CI) | 9.43 ±0.75 | 10.44 ±0.73 |
| chrF++ (±95% CI) | 38.44 ±0.77 | 39.95 ±0.74 |
| R1 blind: judge wins | 21 / 18 | 29 / 35 |
| R2 swapped: judge wins | 21 / 18 | 35 / 34 |
| R3 with reference: judge wins | 19 / 17 | 29 / 35 |
| gemini: tie/review R1·R2·R3 | 10/0 · 4/0 · 12/0 | |
| claude: tie/review R1·R2·R3 | 6/1 · 8/0 · 7/1 | |
| Position consistency R1↔R2 | 71.7% / 81.7% | |
| Round 3 conflicts (items) | 21 / 18 | |
| κ judge↔judge, R1 · R2 · R3 | 0.47 · 0.70 · 0.53 | |
| κ judge R1↔human, review=class | 0.42 / 0.33 | |
| κ ↔human, 'review' excluded | 0.51 / 0.40 | |
| Items reviewed by human | 40 (35 without 'review') | |

### Findings

- **The pivot is ahead.** It scores about 1 point higher on BLEU and 1.5 on chrF++. Both gaps are significant under the paired bootstrap, and small.
- **Per sentence it is not one-sided:** chrF++ is higher for the pivot on 551 items, for direct on 455, equal on 6.
- **Both LLM judges point the same way** on 60 items, in all three rounds. The judge margins were not significance-tested by the pipeline, and `gemini`'s is the narrower one.
- **The judges are only moderately consistent:** position consistency 72% and 82%; kappa between them 0.47 to 0.70.
- **Two direct outputs never finished** (ids 512 and 778, 1000-token ceiling). They are scored as they are; leaving them out does not change which route leads.
- **The human check agrees only moderately.** One bilingual reviewer labelled 40 blind items (no blank, invalid or missing rows): direct 12, pivot 15, tie 8, review 5. Kappa against the judges in round 1 is 0.42 (gemini) and 0.33 (claude) with `review` as a class, 0.51 and 0.40 without it; rounds 2 and 3 give 0.30–0.54. The reviewer's pivot lead (15 vs 12) is narrower than the judges' on their 60 items. With 40 items and one reviewer the kappa is uncertain (see [Limitations](#limitations)); details in `results/kappa_disagreements.md`.

## Method

### Model and decoding

| Setting | Value |
|---|---|
| Checkpoint | `facebook/nllb-200-distilled-600M`, commit `f8d333a098d19b4fd9a8b18f94170487ad3f821d`, same for both routes |
| Language control | `src_lang` on the tokenizer, target code as `forced_bos_token_id` |
| Decoding | beam search, `num_beams=4`, no sampling, batch size 1 |
| Precision, seed | float32, 42 |
| Output ceiling | `max_new_tokens=1000`; an output that reaches it is flagged, not accepted |

The commit is pinned and the weights come from its `pytorch_model.bin`, because transformers 5 otherwise fetched them from an unmerged conversion pull request.

### Test sets

- **Main:** all 1012 FLORES+ devtest sentences, paired by id (and checked by source URL), written once to `data/frozen_main.jsonl` with a SHA-256 that is verified on every load.
- **Subtitles (optional):** 20–30 lines written by hand, reported separately, no BLEU.

### Automatic metrics

- **Corpus BLEU** (sacrebleu, 13a tokenizer) as the floor.
- **chrF++** as well, because Turkish is morphologically rich and BLEU counts any suffix difference as a whole-word miss.
- Paired bootstrap resampling for significance, and per-item chrF++ to find where the routes disagree most.

### LLM judge

Three rounds per item, each without shared history between rounds. Possible answers: `A`, `B`, `tie`, `review` (low confidence, a human must check).

| Round | What the judge sees | Purpose |
|---|---|---|
| 1 | source, two anonymous candidates (random A/B per item) | blind preference |
| 2 | the same with A and B swapped | position bias → position-consistency rate |
| 3 | round 1 order plus the human reference | conflicts with rounds 1 or 2 go to bilingual review |

| Judge | How it runs | Status of the choice |
|---|---|---|
| `gemini` | manual chats (Gemini 4 Hydrogen) | manual because the free API tier allowed 20 requests per day for `gemini-3.6-flash` (observed 2026-12-10). API mode remains available |
| `claude` | manual chats (Claude Sonnet 5.5) | second vendor |
| `jev` (TypeSafe AI) | API, optional, **not run** | typed A/B/tie question with probabilities; `review` below a threshold chosen on FLORES **dev** before any devtest judgment |

Manual mode judges 60 seeded main-set items plus every subtitle line; API mode defaults to 150. The 60 are contained in the 150.

**Panel:** Cohen's kappa and agreement for every judge pair per round; majority vote, otherwise `review`. Two judges make a thin panel (any disagreement becomes `review`).

**Calibration:** a bilingual reviewer labels 40 blind items. Kappa is reported with `review` as its own class and with those items excluded, with the confusion matrix and the disagreements.

### Guarantees built into the code

- **No truncation.** Inputs are never cut; one longer than the model limit stops the run with its id.
- **No silent drops.** Failures, parse errors and invalid answers are logged with ids.
- **Blinding.** Prompts and the reviewer sheet carry no system names; the A/B mapping is a separate file; names are attached only after judging is complete.
- **Resume.** Translation and judging skip finished items.
- **Secrets.** API keys are read only from environment variables and never written.

## Setup

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.12. On Windows set `PYTHONUTF8=1` (`$env:PYTHONUTF8=1` in PowerShell). The console shows only counts, ids and paths; full text is in the files.

## Data

FLORES+ is gated, so it is downloaded by hand.

1. Log in and accept the terms: https://huggingface.co/datasets/openlanguagedata/flores_plus
2. Place the files:

```
data/
├── flores_plus/
│   ├── devtest/jpn_Jpan.jsonl
│   ├── devtest/tur_Latn.jsonl
│   └── dev/…                      only for Jev
└── anime_subtitles.jsonl          optional
```

Subtitle file, UTF-8, one JSON object per line:

```
{"id": "s01", "ja": "...", "tr_reference": "...", "note": "..."}
```

Lines can be added later; do not edit or delete a line that was already translated.

## Run on Colab

The intended runtime (free T4). Translation, metrics, judge export and import, and the reviewer export ran there. Kappa was computed locally on a scratch copy (the frozen file was rebuilt from FLORES+ and its checksum matches the Colab run).

1. Upload `project4_ja_tr.ipynb`; choose a T4 GPU runtime.
2. Run cells 0–2. This creates `MyDrive/nlp_project4/`.
3. Upload the data files into its `data/` folder with the layout above.
4. Run the remaining cells in order. All are safe to re-run.

Secrets are needed only for API judging (`GEMINI_API_KEY` with `GEMINI_MODE = "api"`, `TYPESAFE_API_KEY` for Jev). After editing `p4/`, rebuild with `python tools/build_notebook.py`.

## Run locally

CPU works but the full set is very slow.

```
python run.py check-data          # which inputs exist, with checksums
python run.py freeze              # once; never overwritten
python run.py translate           # resumes
python run.py metrics
python run.py jev-threshold       # optional; BEFORE any judging
python run.py export-manual --judge-name gemini
python run.py export-manual --judge-name claude
#   ... manual judging, see below ...
python run.py import-manual --judge-name gemini --model-label "<model used>"
python run.py import-manual --judge-name claude --model-label "<model used>"
python run.py reviewer-export
#   ... reviewer fills the sheet ...
python run.py analyze
python run.py panel
python run.py kappa
python run.py story
```

| Option | Effect |
|---|---|
| `judge [--rpm N] [--model NAME]` | API judging with Gemini instead of manual; `--provider jev` for Jev. Do not change the model after the first verdict |
| `--judge-n N` | number of main-set items to judge (fixed at a judge's first step) |
| `--score-unfinished` | score and judge outputs that hit the limit or are empty, as they are; needed on `metrics` and every later step if `metrics` lists such ids |
| `--src tur_Latn --tgt jpn_Jpan` | reverse direction; results in `results/tur_Latn__jpn_Jpan/` |
| `--allow-incomplete` | analyse the complete judges even if another is unfinished |

## Manual judging

`export-manual` writes `judge_export/<judge>/round{1,2,3}_batch{k}.txt`, 15 items per file.

1. Open a **new chat for every file** (private/temporary where available), without history, project, memory or custom instructions. Use one model for all files of a judge.
2. Paste the whole file.
3. Save only the returned JSON list as `judge_import/<judge>/round{r}_batch{k}.json`.
4. Import. Missing, duplicate and unknown ids and invalid verdicts are reported; fix and import again.

| Case | Files per judge |
|---|---|
| main set only | 12 |
| with 20–30 subtitle lines | 18 |

**Caveat (batch effect):** items in one file share the chat context, so verdicts can influence each other. API mode judges one item per call.

## Bilingual reviewer

Give the reviewer only `reviewer/reviewer_sheet.csv` (UTF-8). They enter `A`, `B`, `tie` or `review` in the `verdict` column; save the filled copy as `reviewer/reviewer_sheet_filled.csv`. The sheet holds 40 main items plus all subtitle lines, with no reference, judge answers or system names. It is never overwritten.

## Repository

| Path | Content |
|---|---|
| `run.py` | command line entry point |
| `p4/config.py` | every setting and path |
| `p4/data.py`, `translate.py`, `metrics.py` | loading and freezing, NLLB, scores |
| `p4/judge_core.py`, `judge_run.py`, `providers.py`, `manual.py` | prompts and A/B mapping, API rounds, Gemini and Jev, manual mode |
| `p4/analysis.py`, `calibration.py`, `story.py` | summaries and panel, reviewer kappa, example candidates |
| `tools/build_notebook.py` | builds the notebook (`--check` verifies it) |
| `tools/graph_check.py` | facts-as-graph: export sentences, check entities in the outputs |
| `tests/` | smoke test, SYNTHETIC fixture, cross-group check |
| `project4_ja_tr.ipynb` | Colab notebook, generated from `p4/` |

### Output files

| Path | Content |
|---|---|
| `results/run_record.json` | settings, seed, versions, date, checksums, device, dtype |
| `results/outputs.jsonl`, `outputs_anime.jsonl` | id, source, reference, direct, english_pivot_intermediate, pivot_final, flags, token counts |
| `results/metrics.json`, `per_item_chrf*.jsonl` | BLEU, chrF++, signatures, paired bootstrap |
| `results/judge_round{1,2,3}.jsonl` | verdicts as shown, judge_name, mode, model, raw answer |
| `results/ab_mapping.json`, `judge_ids.json` | A/B assignment, judged ids |
| `results/judge_failures.jsonl` | parse failures, API errors, bad manual files |
| `results/judge_summary.json`, `round3_conflicts.jsonl`, `panel.json` | judge analysis |
| `results/kappa.json`, `kappa_disagreements.md` | reviewer calibration |
| `results/story_candidates.md` | rule-picked examples, to be interpreted by hand |

## Tests and CI

```
python tests/smoke_test.py                # offline, fake translator and judges
python tests/smoke_test.py --real-model   # real NLLB, large download
```

Both use only invented SYNTHETIC sentences in a temporary folder; none of their numbers are results.

### Facts as a graph

`tools/graph_check.py export` writes `graph_export/graph_batch.txt`: 30 Japanese sentences with katakana names (seeded pick, source only). One fresh chat turns them into entities with standard spellings and relations; save its JSON as `graph_import/graph.json`. `tools/graph_check.py check` counts how many entities appear in the direct and pivot outputs (`results/graph_check.json`, `.md`). Run: 47 entities, direct 30, pivot 34 found. It is a lower bound (Turkish forms like Hawai do not match the stored spelling), the spellings come from one chat, and the graph checks the translation; it does not drive it.

### Cross-group check

`tests/cross_group_check.py` runs on any language pair, with no dependencies: one JSONL file with the source text and one or more outputs. It reports empty outputs, numbers (3+ digits) missing from the output, Latin-script words of a non-Latin source that were not kept, and implausible length ratios. Counts go to the console, ids to `--out`. Its flags are candidates to read, not an error rate (a number written out as a word is flagged too).

```
python tests/cross_group_check.py results/outputs.jsonl --out check.jsonl
python tests/cross_group_check.py theirs.jsonl --source src --fields sys_a sys_b
```

On our 1012 items: direct 25 names / 13 numbers / 5 length flags, pivot 30 / 14 / 2.

`.github/workflows/ci.yml` checks that no dataset or result files are committed, runs the offline smoke test, checks that the notebook matches `p4/`, and publishes the notebook as an artifact (built without data). It passed on GitHub on 2026-12-12 (Ubuntu runner, `master`).

## Status

| Part | State |
|---|---|
| Pipeline code, smoke tests | done, passing on synthetic data |
| Real FLORES+ files | validated: 1012 aligned pairs |
| Translation and metrics on the real set | done on a Colab T4 (1012 items; direct output unfinished for ids 512 and 778, scored as they are) |
| Judging | done: `gemini` and `claude`, 60 items × 3 rounds each, manual chats, batch size 15; models: Gemini 4 Hydrogen and Claude Sonnet 5.5 |
| Judge panel | done (two judges, so a thin panel): kappa between judges 0.47 / 0.70 / 0.53 in rounds 1 / 2 / 3 |
| Reviewer, kappa | done: 40 items, one reviewer; kappa 0.42 (gemini) / 0.33 (claude) in round 1 |
| Subtitle set | not written (optional) |

## Limitations

- NLLB and FLORES come from the same project, so scores may be optimistic.
- FLORES is Wikipedia-style prose, not dialogue; the subtitle set is small and by one author.
- One reference per sentence, one small model, one human reviewer on 40 items.
- An LLM judge is a proxy: position bias, preference for fluency, possible familiarity with FLORES.
- Content sent to free AI services may be used to improve them, while FLORES+ asks not to be used as training data.

The full list is under [Risks](#risks-to-a-fair-comparison).

## Design decisions and assumptions

Choices made where the project brief was silent.

**Model and data**
- Model pinned to Hub commit `f8d333a098d19b4fd9a8b18f94170487ad3f821d` and loaded from its `pytorch_model.bin` (`use_safetensors=False`). Without this, transformers 5.27 fetched weights from an unmerged conversion pull request (`refs/pr/45`). Outputs on the synthetic items were identical both ways.
- Seed 42; batch size 1; `do_sample=False`; length penalty and early stopping at library defaults.
- Data source: `openlanguagedata/flores_plus` (JSONL, fields `id`, `text`, `url`). Alignment also requires the same `url` per id.
- `frozen_main.jsonl` stores both languages, in Japanese file order, so both directions share it.
- Empty or limit-hitting outputs stop scoring unless you pass `--score-unfinished` (then they are scored as they are).

**Metrics**
- sacrebleu defaults for BLEU (13a, case-sensitive); chrF++ = `CHRF(word_order=2)`; per-item score is sentence chrF++.
- Paired bootstrap, 1000 samples, direct as baseline, seed from sacrebleu's default.
- No BLEU for the subtitle set.

**Judge**
- The real run used manual chats (Gemini 4 Hydrogen and Claude Sonnet 5.5). The API default is `gemini-3.6-flash` (free tier; answered during testing while `gemini-4-hydrogen` and `gemini-3.8-flash` returned 503). Change with `--model` before the first verdict only.
- API default is 5 requests per minute, an unverified conservative value; check AI Studio.
- No temperature sent (current models ignore it). `store=False`. SDK retries disabled so only the pipeline's backoff runs.
- Main-set judge items are the first N of one seeded permutation, so the 60 manual items are inside the 150 API items. All subtitle lines are added.
- Round 3 uses the round 1 A/B order. "Conflict" = round 3 differs from round 1 or from round 2 (including tie/review differences).
- Position consistency counts equal verdicts including tie and review; a rate excluding review is also stored.
- Judge win rate = wins / judged main items; ties and review count for neither route.
- Kappa and agreement are computed on direct/pivot/tie/review, not on A/B (randomised A/B labels would inflate kappa).
- System names are attached only when every judge that has started is complete (`--allow-incomplete` overrides).
- Redundant judge pair: agreement of at least 0.95.
- Jev: raw HTTP to `/v1/systemone`, model `jev-1.14.0`, no SDK. Threshold = smallest of 0.40, 0.45, … 0.90 at which confident dev items agree after an A/B swap in at least 90% of cases, else 0.90. No OpenRouter route is documented in the pages read.

**Reviewer**
- The reviewer sheet also contains all subtitle lines; their kappa is reported separately. The reviewer sees the round 1 A/B order and no reference.
- Problem bullets come from `results/problems.md`.
- The notebook embeds the `p4/` files with `%%writefile`.

### Where the rules and the brief conflicted

1. Rule 2 allows no slicing or capping "except the one explicit seeded sample of the main set", but the brief also asks for these. I implemented them as asked; none removes data from any result file or score:
   - reviewer subset of 40 (a second seeded sample, taken from the judged items);
   - "a few" FLORES dev items for the Jev threshold (20);
   - top 10 story candidates (the full list is also written, `story_candidates_all.jsonl`);
2. Your later instruction ("terminal: only numbers, ids, paths") overrides printing text. Full text, including kappa disagreements, goes to files. Nothing is shortened in the files.

## Risks to a fair comparison

- **Free-tier data use:** the Gemini pricing page marks free-tier content as used to improve Google's products. The judge sends FLORES devtest sentences. The FLORES+ card says it should not be used as training data and asks to keep it away from scrapers. Check with your instructor; manual chats raise the same question.
- NLLB and FLORES-200 come from the same project: FLORES dev was used during NLLB development, and the training data and benchmark design are related. Scores may be optimistic for NLLB.
- Distilled NLLB was built from a larger model; I have not verified how much direct ja–tr data either saw.
- FLORES is Wikipedia-style prose, not dialogue. Results say little about subtitles; the subtitle set is too small and written by one person.
- The pivot gets two decoding passes and two chances to lose information (gender, subject, honorifics); English may also add pronouns that Japanese omits.
- BLEU punishes Turkish suffix differences as whole-word errors; 13a tokenisation does not split suffixes.
- Single reference per sentence.
- Inputs are short (max 86 Japanese tokens), so nothing here tests long input.
- CPU and GPU runs can differ slightly. Do not mix devices within one run (each output row records its device).
- Judge: position bias (measured by round 2), preference for fluent over accurate output, possible familiarity with FLORES, and anchoring on the reference in round 3.
- Manual mode: batch effect (up to 15 items share a context). Comparing it with one-item API calls is not like for like.
- One human reviewer on 40 items: kappa has a wide uncertainty and no inter-human baseline.
- Judge margins (60 items) have no significance test in the pipeline.
- Jev's probabilities are used with a threshold chosen on only 20 dev items without human labels.

## Not sure about in current library versions

- Gemini Interactions API: `status`, `store` and `response_format` were exercised with `google-genai` 3.9.0; the docs pages describe no finish reason. I treat any status other than `completed` as failed.
- Free-tier model availability, limits and pricing, especially after 2026-12-31.
- Whether Gemini errors (rather than cuts) on over-long input: not tested. Prompts are tiny relative to its 1,048,576-token limit.
- How a Gemini daily limit looks on the wire: handled as a 429 that persists through all retries; not observed.
- Jev request and response shape, error body and retry header: from the docs only; their SDK pages are inconsistent.
- Colab's preinstalled `transformers` and `google-genai` versions. The code handles transformers 4 and 5; 5.27.0 (local) and 5.24.1 (Colab) were run.
- `use_safetensors=False` needs torch 2.6 or newer for `.bin` weights.

## Compliance

**Git and remotes:** nothing was pushed, committed or configured by the assistant: no remote, no credentials. After the repository owner ran `git init`, only read-only git commands were run.

**Secrets:** the Gemini key was read only from `GEMINI_API_KEY`; it was not printed or written. `TYPESAFE_API_KEY` was not set.

**What left the machine:** SYNTHETIC sentences to the Gemini API (connectivity probes and the end-to-end check, which used up that day's `gemini-3.6-flash` free quota); model and package downloads; documentation lookups. The reviewer (a friend) received only the blind sheet. During manual judging the user pasted the 60 judged FLORES devtest sentences, their translations and (round 3) references into Gemini and Claude chats.

**Every length limit, slice or truncation-like setting in the code**

| Where | Value | Why it cannot cut data |
|---|---|---|
| `p4/config.py` `max_new_tokens` (used in `translate.py`) | 1000 | An output reaching it, or not ending in EOS, is flagged and blocks scoring |
| `p4/translate.py` `generation_config.max_length` | None | Removes the checkpoint's default of 200 |
| `p4/translate.py` `forced_eos_token_id` | None | A cut output cannot be made to look finished |
| `p4/translate.py` tokenizer call | no `truncation`, no `max_length` | Longer than 1024 tokens stops with the item id (tested) |
| `p4/translate.py` `tolist()[1:]` | drop position 0 | Only used to test for EOS; the text is decoded from the full sequence |
| `p4/config.py` `judge_max_output_tokens` | 16384 | A non-`completed` response is logged as failed, never parsed |
| `p4/judge_core.py` `[:n]` | 150 / 60 | The explicit seeded judge sample; ids recorded |
| `p4/judge_core.py` `[:8]` | hex digits of a hash | Picks the A/B bit |
| `p4/calibration.py` `[:min(sizes)]`, `[:cfg.reviewer_n]` | 60, 40 | Reviewer sample (conflict 1); ids recorded; a shortfall is printed |
| `p4/calibration.py` `text[:1]` | 1 character | Looks at the first character; adds a space, removes nothing |
| `p4/judge_run.py` `[:cfg.jev_calibration_n]` | 20 | Dev items for the Jev threshold; ids recorded |
| `p4/story.py` `TOP_N`, `queue.pop(0)` | 10 | Short list only; full list written alongside |
| `p4/manual.py` batch slicing | 15 | Partitions all items; an assertion checks none is lost or duplicated |
| `tests/smoke_test.py` `max_new_tokens=3` | 3 | Deliberately triggers the limit flag on synthetic text |

Outside the deliverables, diagnostic commands filtered console output and shortened some error strings, and the web-fetch tool cut some long documentation pages. No result was affected.

**Test numbers:** every number produced during testing came from SYNTHETIC sentences in a scratch folder and is not a result.

**Local post-processing:** `judge_summary.json`, `round3_conflicts.jsonl` and `story_candidates*` were regenerated locally from the downloaded verdicts, and the chat model names (reported by the user afterwards) were written into the local verdict files and run record. The copies on Drive still say `not recorded` unless cell 7 is re-run with `MODEL_LABELS` set.

## Not run, not tested, not completed

| id | Item | State on 2026-12-12 |
|---|---|---|
| N1 | Colab notebook on a real T4 | cells 0–8 used up to judge import and reviewer export; Jev cells not run; kappa computed locally, not on Colab |
| N2 | `freeze`, translation, metrics on the 1012 real items | done (Tesla T4, Python 3.13.18, torch 2.14.1, transformers 5.24.1; 0 mismatches against the FLORES files) |
| N3 | Judge run on real data | done, manual mode |
| N4 | Real Jev API; threshold selection on the real dev split | **not run** (no key; dev files not downloaded) |
| N5 | A real manual-mode chat | done (Gemini 4 Hydrogen, Claude Sonnet 5.5, as reported by the user) |
| N6 | A real human reviewer and kappa | **done:** a friend labelled 40 items (`reviewer_sheet_export.csv` from Drive); kappa in `results/kappa.json` |
| N7 | Reverse direction with the real model | **not run** (tested with the fake translator only) |
| N9 | Runtime estimate for the T4 and a full CPU run | **not measured** |
| N10 | Subtitle file | **not written**; story heuristics tested on synthetic lines only |
| N12 | Real Gemini API end to end | **not completed:** round 1 returned 4 of 4 and round 2 returned 2 of 4 synthetic items, then the daily limit stopped it (resume worked). Round 3 and analysis of API verdicts never ran |
| N13 | `.github/workflows/ci.yml` on GitHub | **passed** on 2026-12-12 (Ubuntu runner, `master`, first push) |

## Troubleshooting

### Gemini free-tier daily limit

Observed on 2026-12-10 for `gemini-3.6-flash`: **20 requests per day** (HTTP 429). API mode needs 450 requests for 150 items (plus 3 per subtitle line). Either check the per-day limits at https://aistudio.google.com/rate-limit and pick a model with at least about 550 (`gemini-3.5-flash-lite` answered a test call; its limit is not verified), or use manual mode as this run did. The first judge step fixes the judged subset (150 by API, 60 manual).

### If the notebook fails, check these three first

1. **Files on Drive:** `MyDrive/nlp_project4/data/flores_plus/devtest/{jpn_Jpan,tur_Latn}.jsonl`, exact names.
2. **Versions and GPU:** cell 0 output. torch must be 2.6 or newer, `google-genai` 3.x after cell 1 (restart the runtime if an older one was already imported).
3. **Judge access:** secret `GEMINI_API_KEY` with notebook access on; the error text in `results/judge_failures.jsonl` (404 = model name, 429 = quota, 503 = overload; run cell 7 again).

## Data and model terms

FLORES+ is CC BY-SA 4.0 and asks not to be redistributed where scrapers can reach it. NLLB-200 is released under CC BY-NC 4.0 (non-commercial). Check both pages before publishing anything.

### What is not in the repository

`.gitignore` keeps these out. A fresh clone therefore holds code and documentation only; the numbers in the results table above are aggregates.

| Not committed | Why | How to get it |
|---|---|---|
| `data/` | FLORES+ text, and your own subtitle lines | download as described under [Data](#data) |
| `results/`, `judge_export/`, `judge_import/`, `graph_export/`, `graph_import/` | contain test sentences, translations and judge answers | run the pipeline |
| `reviewer/` | test sentences and another person's judgments | `run.py reviewer-export` |
| `.env`, key files | secrets | environment variables or Colab Secrets |
| model weights and caches | size and licence | downloaded from the Hugging Face Hub |
| `.claude/` | local settings | not needed to run the project |

CI fails if data or result files are committed. If one ever was, removing it in a later commit is not enough: it stays in the history.

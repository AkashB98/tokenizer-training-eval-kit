# tokenizer-training-eval-kit

**A byte-level BPE tokenizer trained from scratch — merge learning implemented by hand in pure Python (standard library only) — evaluated on compression, byte-fallback, and a downstream classifier, with a morphology test set where subwords should help and a control set where they should not.**

This is a personal, open-source learning project on synthetic data only, built to develop real tokenizer-training skill: how merges are learned, what vocabulary size buys you, and when subword tokenization actually changes a downstream result. It is **not** professional or production training experience, and the numbers are toy-scale by design — see the honest limits below.

> **Synthetic data only.** Every sentence is generated from templates and word lists by a seeded generator in `tokenizer_kit/corpus.py`. No real text, no user data, no downloads, no network, no API keys.

*How this differs from `tiny-lm-from-scratch-kit`: that kit trains a tiny language model over a fixed 43-token vocabulary and never trains a tokenizer; this kit trains the tokenizer itself and does not train a language model.*

## Headline results (seeded, reproducible, from `evals/eval_report.json`)

Vocabulary sizes are pinned at **288 / 384 / 512** (256 byte tokens + 32 / 128 / 256 learned merges), trained on 1,200 synthetic sentences and measured on a 300-sentence held-out split.

### Compression and fallback

| tokenizer | tokens / word (held-out) | byte-fallback rate | unseen / unknown rate |
|---|---|---|---|
| char baseline | 4.2943 | — | — |
| BPE vocab 288 | 2.5743 | 0.6018 | 0.0 unknown |
| BPE vocab 384 | 1.7043 | 0.3112 | 0.0 unknown |
| BPE vocab 512 | 1.1342 | 0.0828 | 0.0 unknown |
| whitespace baseline | 1.0 (trivial) | — | 0.2857 unseen on morphology set |

Two reporting choices are deliberate:

- **Byte-level BPE has no unknown tokens** — any word encodes, falling back to single bytes for whatever no merge covers. So the honest "unknown" metric for BPE is the **byte-fallback rate** above, while the whitespace baseline is reported with its **unseen-word rate**. Reporting an UNK rate for byte-level BPE would be a meaningless 0.
- **Compression is not headlined against whitespace.** Whitespace is trivially 1 token/word; beating it is impossible and comparing against it is meaningless. Compression is reported across BPE vocabulary sizes and against the character-level baseline (4.2943 tokens/word) instead.

### Downstream: bag-of-tokens logistic regression (from scratch)

One logistic-regression classifier (hand-written, full-batch gradient descent, zero init — deterministic) is trained per tokenizer variant on 120 labelled synthetic sentences (sports vs home stems, base / -s / -ed forms only) and tested on three 40-document sets:

| tokenizer | in-distribution | morphology (should HELP) | control (should NOT help) |
|---|---|---|---|
| whitespace | 0.925 | 0.35 | 0.45 |
| char | 0.65 | 0.575 | 0.55 |
| BPE 288 | 0.775 | 0.775 | 0.65 |
| BPE 384 | 1.0 | 1.0 | 0.5 |
| **BPE 512** | **0.975** | **1.0** | **0.6** |

- **Morphology (HELP) set:** held-out **-ing** forms of known stems (`playing`, `cooking`, …). The whole word never appears in training, but the stem and the suffix do — BPE composes them (`playing → play + ing`, verified in the CLI demo), so BPE-512 scores **1.0 vs whitespace's 0.35** (Δ +0.65). Whitespace has no token for the unseen word at all.
- **Control (NO-HELP) set:** -ing forms of wholly novel stems (`surfing`, `dusting`, …) whose labels are generator-assigned. No tokenizer has ever seen the stem, so none should recover the label — and none does well: BPE-512 scores **0.6**, near the 0.5 chance level (Δ +0.15 vs whitespace, on 40 documents — noise-sized, reported as such, not as a win).

## How it works

- **Merge learning** (`tokenizer_kit/bpe.py`): words start as UTF-8 byte sequences; the most frequent adjacent pair (ties broken deterministically by the pair itself) is merged, repeatedly, until the target vocabulary size is reached. Encoding applies merges in learned rank order. Pre-tokenization is by whitespace — stated plainly, this is byte-level BPE *within words*, not a full pre-tokenizer pipeline.
- **Corpus design** (`tokenizer_kit/corpus.py`): filler verbs appear in all forms (so `-ing` is learnable); classification stems appear only in base / -s / -ed forms (so their -ing forms are genuinely held out); control stems appear nowhere in training.
- **Classifier** (`tokenizer_kit/classifier.py`): bag-of-tokens counts → binary logistic regression, hand-written gradient descent. The tokenizer is the only thing that changes between downstream rows.

## Quickstart

```bash
python3 demo.py                                  # headline tables, seconds
python3 cli.py "the kid is playing" --vocab-size 384   # per-word token pieces
python3 evals/run_evals.py                       # -> evals/eval_report.json
python3 -m pytest tests/ -q                      # 18 tests
```

No dependencies: Python 3.10+ standard library only (pytest is used to *run* the tests, not by the code).

## Layout

- `tokenizer_kit/bpe.py` — byte-level BPE: merge learning, encode/decode, byte-fallback metric.
- `tokenizer_kit/baselines.py` — whitespace and character tokenizers, tokens-per-word metric.
- `tokenizer_kit/corpus.py` — the seeded synthetic generator and the train / eval / morphology / control splits.
- `tokenizer_kit/classifier.py` — bag-of-tokens logistic regression from scratch.
- `tokenizer_kit/experiment.py` — the full experiment; returns the report dict.
- `cli.py` / `demo.py` — tokenize a sentence / print the whole story.
- `evals/run_evals.py` — writes deterministic `evals/eval_report.json` (sorted keys, rounded floats, no timestamps; md5-identical across 3 runs, verified).
- `tests/` — 18 pytest tests: merge determinism, exact vocab sizes, roundtrip on unseen words, held-out-form leakage checks, compression/fallback ordering, morphology-help and control-hardness assertions.

## Honest limits

- **CPU / smoke scale only:** 1,200 training sentences, vocabularies under 512, a 120-document classifier. Everything runs in seconds on a small shared VM. Nothing here says how BPE behaves at real corpus scale.
- **Synthetic morphology is regular by construction** (suffixes simply append: `play + ing`). Real morphology — doubling (`run → running`), e-dropping (`make → making`), irregulars — is exactly what this corpus leaves out, and it would make the morphology result messier.
- **Test sets are small** (40 documents each): a 0.1 accuracy difference is four documents. The morphology gap (+0.65) is far larger than that noise floor; the control gap (+0.15) is not, and is reported as a null result.
- This is a learning project that builds tokenizer-training skill on public/synthetic data. It is not production tokenizer work and should not be read as professional training experience.

## License

MIT — see `LICENSE`.

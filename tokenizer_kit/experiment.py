"""The full experiment: train 3 BPE tokenizers, measure, classify."""
from . import VOCAB_SIZES
from .baselines import CharTokenizer, WhitespaceTokenizer, tokens_per_word
from .bpe import ByteBPE
from .classifier import train_and_evaluate
from . import corpus


def _r(x):
    return round(float(x), 4)


def run_experiment():
    train_texts = corpus.generate_tokenizer_corpus()
    eval_texts = corpus.generate_eval_text()
    clf_train_docs, clf_train_labels = corpus.classifier_train()
    test_sets = {
        "id": corpus.classifier_id_test(),
        "morphology_help": corpus.morphology_test(),
        "control_no_help": corpus.control_test(),
    }

    char = CharTokenizer()
    whitespace = WhitespaceTokenizer(train_texts + clf_train_docs)

    report = {
        "vocab_sizes": list(VOCAB_SIZES),
        "train_sentences": len(train_texts),
        "eval_sentences": len(eval_texts),
        "classifier_train_docs": len(clf_train_docs),
        "test_set_sizes": {k: len(v[0]) for k, v in test_sets.items()},
        "baselines": {
            "char": {
                "tokens_per_word_eval": _r(tokens_per_word(char.encode_words, eval_texts)),
            },
            "whitespace": {
                "tokens_per_word_eval": 1.0,
                "vocab_size": whitespace.vocab_size,
                "unseen_word_rate_eval": _r(whitespace.unseen_word_rate(eval_texts)),
                "unseen_word_rate_morphology": _r(
                    whitespace.unseen_word_rate(test_sets["morphology_help"][0])),
                "unseen_word_rate_control": _r(
                    whitespace.unseen_word_rate(test_sets["control_no_help"][0])),
            },
        },
        "bpe": {},
        "downstream_accuracy": {},
    }

    # Whitespace and char downstream baselines.
    for name, enc in (("whitespace", whitespace.encode), ("char", char.encode)):
        _, accs = train_and_evaluate(enc, clf_train_docs, clf_train_labels, test_sets)
        report["downstream_accuracy"][name] = {k: _r(v) for k, v in accs.items()}

    for vocab_size in VOCAB_SIZES:
        tok = ByteBPE().train(train_texts, vocab_size)
        key = f"bpe_{vocab_size}"
        report["bpe"][key] = {
            "vocab_size": tok.vocab_size,
            "merges_learned": len(tok.merges),
            "tokens_per_word_eval": _r(tokens_per_word(tok.encode_words, eval_texts)),
            "byte_fallback_rate_eval": _r(tok.byte_fallback_rate(eval_texts)),
            "byte_fallback_rate_morphology": _r(
                tok.byte_fallback_rate(test_sets["morphology_help"][0])),
            "byte_fallback_rate_control": _r(
                tok.byte_fallback_rate(test_sets["control_no_help"][0])),
            # Byte-level BPE has no unknown token by construction.
            "unknown_token_rate": 0.0,
        }
        _, accs = train_and_evaluate(tok.encode, clf_train_docs, clf_train_labels, test_sets)
        report["downstream_accuracy"][key] = {k: _r(v) for k, v in accs.items()}

    ws = report["downstream_accuracy"]["whitespace"]
    # Headline comparisons use the pinned largest vocab (512) -- no
    # cherry-picking the best variant after the fact.
    headline = report["downstream_accuracy"][f"bpe_{VOCAB_SIZES[-1]}"]
    best_bpe_morph = headline["morphology_help"]
    best_bpe_control = headline["control_no_help"]
    report["checks"] = {
        "compression_improves_with_vocab": (
            report["bpe"]["bpe_288"]["tokens_per_word_eval"]
            > report["bpe"]["bpe_384"]["tokens_per_word_eval"]
            > report["bpe"]["bpe_512"]["tokens_per_word_eval"]),
        "bpe_compresses_better_than_char": all(
            report["bpe"][f"bpe_{v}"]["tokens_per_word_eval"]
            < report["baselines"]["char"]["tokens_per_word_eval"] for v in VOCAB_SIZES),
        "byte_fallback_falls_with_vocab": (
            report["bpe"]["bpe_288"]["byte_fallback_rate_eval"]
            > report["bpe"]["bpe_512"]["byte_fallback_rate_eval"]),
        "bpe_beats_whitespace_on_morphology": best_bpe_morph > ws["morphology_help"],
        "control_is_harder_than_morphology_for_bpe512": best_bpe_control < best_bpe_morph,
    }
    report["summary"] = {
        "headline_variant": f"bpe_{VOCAB_SIZES[-1]}",
        "morphology_help_delta_bpe512_vs_whitespace": _r(best_bpe_morph - ws["morphology_help"]),
        "control_delta_bpe512_vs_whitespace": _r(best_bpe_control - ws["control_no_help"]),
    }
    return report

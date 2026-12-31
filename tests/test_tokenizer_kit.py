"""Tests for tokenizer-training-eval-kit (pytest, stdlib-only code under test)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tokenizer_kit import VOCAB_SIZES
from tokenizer_kit.baselines import CharTokenizer, WhitespaceTokenizer, tokens_per_word
from tokenizer_kit.bpe import ByteBPE
from tokenizer_kit.classifier import LogisticRegression, train_and_evaluate
from tokenizer_kit import corpus


def trained(vocab_size=288):
    return ByteBPE().train(corpus.generate_tokenizer_corpus(400), vocab_size)


# -- corpus ---------------------------------------------------------------
def test_vocab_sizes_pinned():
    assert VOCAB_SIZES == (288, 384, 512)


def test_held_out_ing_forms_absent_from_training():
    train_vocab = corpus.training_vocabulary(corpus.generate_tokenizer_corpus())
    for stem in corpus.CLASS_STEMS:
        assert corpus.forms(stem)["ing"] not in train_vocab
        assert corpus.forms(stem)["base"] in train_vocab
        assert corpus.forms(stem)["ed"] in train_vocab


def test_control_stems_absent_everywhere_in_training():
    train_vocab = corpus.training_vocabulary(
        corpus.generate_tokenizer_corpus() + corpus.classifier_train()[0])
    for stem in corpus.CONTROL_STEMS:
        for form in corpus.forms(stem).values():
            assert form not in train_vocab


def test_classifier_sets_balanced():
    for docs, labels in (corpus.classifier_train(), corpus.morphology_test(),
                         corpus.control_test()):
        assert len(docs) == len(labels)
        assert sum(labels) == len(labels) // 2


def test_corpus_deterministic():
    assert corpus.generate_tokenizer_corpus(50) == corpus.generate_tokenizer_corpus(50)
    assert corpus.generate_tokenizer_corpus(50) != corpus.generate_eval_text(50)


# -- BPE --------------------------------------------------------------------
def test_bpe_vocab_sizes_exact():
    texts = corpus.generate_tokenizer_corpus(400)
    for v in VOCAB_SIZES:
        tok = ByteBPE().train(texts, v)
        assert tok.vocab_size == v
        assert len(tok.merges) == v - 256


def test_bpe_training_deterministic():
    texts = corpus.generate_tokenizer_corpus(200)
    a = ByteBPE().train(texts, 288)
    b = ByteBPE().train(texts, 288)
    assert a.merges == b.merges


def test_bpe_roundtrip_known_and_unknown_words():
    tok = trained()
    for word in ["playing", "cook", "zebra", "unseenword", "playing"]:
        assert tok.decode(tok.encode_word(word)) == word
    assert tok.decode_words("the kid is playing") == "the kid is playing"


def test_bpe_has_no_unknown_token():
    tok = trained()
    ids = tok.encode("zzzqqq never-seen-word")
    assert ids  # encodable purely via byte fallback
    assert all(0 <= i < tok.vocab_size for i in ids)


def test_bpe_merges_are_real_pairs():
    tok = trained()
    for a, b in tok.merges:
        assert a < tok.vocab_size and b < tok.vocab_size
    # first merges should be frequent letter pairs, not arbitrary bytes
    first = tok.token_bytes[256]
    assert len(first) == 2


def test_compression_improves_with_vocab_size():
    texts = corpus.generate_tokenizer_corpus()
    eval_texts = corpus.generate_eval_text(150)
    rates = []
    for v in VOCAB_SIZES:
        tok = ByteBPE().train(texts, v)
        rates.append(tokens_per_word(tok.encode_words, eval_texts))
    assert rates[0] > rates[1] > rates[2]


def test_bpe_beats_char_on_compression():
    texts = corpus.generate_tokenizer_corpus()
    eval_texts = corpus.generate_eval_text(150)
    tok = ByteBPE().train(texts, 512)
    assert tokens_per_word(tok.encode_words, eval_texts) < tokens_per_word(
        CharTokenizer().encode_words, eval_texts)


def test_byte_fallback_falls_with_vocab_size():
    texts = corpus.generate_tokenizer_corpus()
    eval_texts = corpus.generate_eval_text(150)
    small = ByteBPE().train(texts, 288)
    large = ByteBPE().train(texts, 512)
    assert large.byte_fallback_rate(eval_texts) < small.byte_fallback_rate(eval_texts)


# -- baselines ----------------------------------------------------------------
def test_whitespace_unseen_rate_on_morphology():
    ws = WhitespaceTokenizer(corpus.generate_tokenizer_corpus() + corpus.classifier_train()[0])
    docs, _ = corpus.morphology_test()
    # every morphology doc contains exactly one unseen word (the -ing form)
    assert ws.unseen_word_rate(docs) > 0.0
    id_docs, _ = corpus.classifier_id_test()
    assert ws.unseen_word_rate(id_docs) == 0.0


def test_whitespace_is_one_token_per_word():
    ws = WhitespaceTokenizer(corpus.generate_tokenizer_corpus())
    assert tokens_per_word(lambda t: [[w] for w in t.split()],
                           corpus.generate_eval_text(50)) == 1.0
    assert ws.encode("the kid") is not None


# -- classifier ---------------------------------------------------------------
def test_logreg_loss_decreases():
    docs, labels = corpus.classifier_train()
    ws = WhitespaceTokenizer(docs)
    from tokenizer_kit.classifier import build_feature_vocab, vectorize
    tok_docs = [ws.encode(d) for d in docs]
    vocab = build_feature_vocab(tok_docs)
    rows = vectorize(tok_docs, vocab)
    model = LogisticRegression(len(vocab))
    before = model.loss(rows, labels)
    model.fit(rows, labels, epochs=50)
    assert model.loss(rows, labels) < before


def test_bpe_helps_on_morphology_vs_whitespace():
    train_docs, labels = corpus.classifier_train()
    tests = {"morphology_help": corpus.morphology_test()}
    ws = WhitespaceTokenizer(corpus.generate_tokenizer_corpus() + train_docs)
    _, ws_acc = train_and_evaluate(ws.encode, train_docs, labels, tests)
    tok = ByteBPE().train(corpus.generate_tokenizer_corpus(), 512)
    _, bpe_acc = train_and_evaluate(tok.encode, train_docs, labels, tests)
    assert bpe_acc["morphology_help"] > ws_acc["morphology_help"]


def test_control_set_is_hard_for_bpe():
    train_docs, labels = corpus.classifier_train()
    tests = {"morphology_help": corpus.morphology_test(),
             "control_no_help": corpus.control_test()}
    tok = ByteBPE().train(corpus.generate_tokenizer_corpus(), 512)
    _, acc = train_and_evaluate(tok.encode, train_docs, labels, tests)
    assert acc["control_no_help"] < acc["morphology_help"]
    assert acc["control_no_help"] <= 0.75

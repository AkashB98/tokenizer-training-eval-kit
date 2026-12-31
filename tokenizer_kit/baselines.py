"""Baseline tokenizers: whitespace and character-level."""


class WhitespaceTokenizer:
    """One token per word. Trivially 1.0 tokens/word, so it is never a
    compression comparator -- its honest weakness is the unseen-word
    rate: a word absent from the training vocabulary has no token."""

    name = "whitespace"

    def __init__(self, train_texts):
        self.vocab = {}
        for text in train_texts:
            for word in text.split():
                if word not in self.vocab:
                    self.vocab[word] = len(self.vocab)

    @property
    def vocab_size(self):
        return len(self.vocab)

    def encode(self, text):
        return [self.vocab[w] for w in text.split() if w in self.vocab]

    def unseen_word_rate(self, texts):
        total = unseen = 0
        for text in texts:
            for word in text.split():
                total += 1
                if word not in self.vocab:
                    unseen += 1
        return unseen / total if total else 0.0


class CharTokenizer:
    """One token per character (the compression comparator for BPE)."""

    name = "char"

    def encode(self, text):
        return [ord(c) for c in text.replace(" ", "")]

    def encode_words(self, text):
        return [[ord(c) for c in w] for w in text.split()]


def tokens_per_word(tokenizer_encode_words, texts):
    total_tokens = total_words = 0
    for text in texts:
        words = tokenizer_encode_words(text)
        total_words += len(words)
        total_tokens += sum(len(w) for w in words)
    return total_tokens / total_words if total_words else 0.0

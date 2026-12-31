"""Byte-level BPE trained from scratch (stdlib only).

Pre-tokenization is by whitespace; inside each word the sequence starts
as raw UTF-8 byte ids (0-255) and learned merges are applied in rank
order. Because the base vocabulary is every byte, there is NO unknown
token: any word can be encoded, falling back to single bytes for the
parts no merge covers. The honest "unknown" metric for this tokenizer
is therefore the byte-fallback rate, not an UNK rate.
"""
from collections import Counter

BASE_VOCAB_SIZE = 256


class ByteBPE:
    def __init__(self):
        self.merges = []          # list[(a, b)] in learned rank order
        self.merge_rank = {}      # (a, b) -> rank
        self.token_bytes = {i: bytes([i]) for i in range(BASE_VOCAB_SIZE)}

    @property
    def vocab_size(self):
        return BASE_VOCAB_SIZE + len(self.merges)

    # -- training: merge learning implemented here, no library ---------
    def train(self, texts, target_vocab_size):
        if target_vocab_size <= BASE_VOCAB_SIZE:
            raise ValueError("target vocab size must exceed 256")
        word_counts = Counter()
        for text in texts:
            for word in text.split():
                word_counts[word] += 1
        # Each distinct word as a tuple of byte ids, with its frequency.
        seqs = {tuple(w.encode("utf-8")): c for w, c in word_counts.items()}
        n_merges = target_vocab_size - BASE_VOCAB_SIZE
        for _ in range(n_merges):
            pair_counts = Counter()
            for seq, count in seqs.items():
                for a, b in zip(seq, seq[1:]):
                    pair_counts[(a, b)] += count
            if not pair_counts:
                break
            # Deterministic: highest count, ties broken by the pair itself.
            best = min(pair_counts, key=lambda p: (-pair_counts[p], p))
            new_id = BASE_VOCAB_SIZE + len(self.merges)
            self.merges.append(best)
            self.merge_rank[best] = len(self.merges) - 1
            self.token_bytes[new_id] = self.token_bytes[best[0]] + self.token_bytes[best[1]]
            new_seqs = {}
            for seq, count in seqs.items():
                merged = []
                i = 0
                while i < len(seq):
                    if i < len(seq) - 1 and (seq[i], seq[i + 1]) == best:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(seq[i])
                        i += 1
                new_seqs[tuple(merged)] = count
            seqs = new_seqs
        return self

    # -- encoding -------------------------------------------------------
    def encode_word(self, word):
        seq = list(word.encode("utf-8"))
        while len(seq) > 1:
            best_pair, best_rank = None, None
            for a, b in zip(seq, seq[1:]):
                rank = self.merge_rank.get((a, b))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_pair, best_rank = (a, b), rank
            if best_pair is None:
                break
            new_id = BASE_VOCAB_SIZE + best_rank
            merged, i = [], 0
            while i < len(seq):
                if i < len(seq) - 1 and (seq[i], seq[i + 1]) == best_pair:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(seq[i])
                    i += 1
            seq = merged
        return seq

    def encode(self, text):
        ids = []
        for word in text.split():
            ids.extend(self.encode_word(word))
        return ids

    def encode_words(self, text):
        """Per-word token lists (used for tokens-per-word metrics)."""
        return [self.encode_word(w) for w in text.split()]

    def decode(self, ids):
        return b"".join(self.token_bytes[i] for i in ids).decode("utf-8")

    def decode_words(self, text):
        return " ".join(self.decode(self.encode_word(w)) for w in text.split())

    # -- metrics ----------------------------------------------------------
    def byte_fallback_rate(self, texts):
        """Fraction of emitted tokens that are single raw bytes."""
        total = fallback = 0
        for text in texts:
            for ids in self.encode_words(text):
                total += len(ids)
                fallback += sum(1 for i in ids if i < BASE_VOCAB_SIZE)
        return fallback / total if total else 0.0

#!/usr/bin/env python3
"""CLI: tokenize a sentence with a freshly trained BPE, or run the demo."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from tokenizer_kit import VOCAB_SIZES
from tokenizer_kit.bpe import ByteBPE
from tokenizer_kit import corpus


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train byte-level BPE from scratch and tokenize text.")
    parser.add_argument("text", nargs="?", default="the kid is playing at the park",
                        help="text to tokenize")
    parser.add_argument("--vocab-size", type=int, default=512, choices=list(VOCAB_SIZES),
                        help="target BPE vocabulary size")
    args = parser.parse_args(argv)
    tok = ByteBPE().train(corpus.generate_tokenizer_corpus(), args.vocab_size)
    for word in args.text.split():
        ids = tok.encode_word(word)
        pieces = [tok.token_bytes[i].decode("utf-8", errors="replace") for i in ids]
        print(f"{word!r:14} -> {pieces}  ids={ids}")
    print(f"roundtrip ok: {tok.decode_words(args.text) == args.text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

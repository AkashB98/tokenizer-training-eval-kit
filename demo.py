#!/usr/bin/env python3
"""Demo: train 3 byte-level BPE tokenizers from scratch and show the story."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from tokenizer_kit.experiment import run_experiment


def main():
    print("Byte-level BPE tokenizer trained from scratch (stdlib only)")
    print("Synthetic corpus, train/eval split, 3 vocab sizes.\n")
    r = run_experiment()
    print(f"train sentences={r['train_sentences']}  eval sentences={r['eval_sentences']}")
    print(f"char baseline: {r['baselines']['char']['tokens_per_word_eval']} tokens/word")
    ws = r["baselines"]["whitespace"]
    print(f"whitespace: 1.0 tokens/word (trivial), unseen-word rate on eval = "
          f"{ws['unseen_word_rate_eval']}, on morphology set = {ws['unseen_word_rate_morphology']}")
    print("\nBPE variants:")
    for key, row in r["bpe"].items():
        acc = r["downstream_accuracy"][key]
        print(f"  {key}: vocab={row['vocab_size']} merges={row['merges_learned']} "
              f"tokens/word={row['tokens_per_word_eval']} "
              f"byte-fallback={row['byte_fallback_rate_eval']} unk={row['unknown_token_rate']}")
        print(f"      downstream acc  id={acc['id']}  morphology(help)={acc['morphology_help']}  "
              f"control(no-help)={acc['control_no_help']}")
    for name in ("whitespace", "char"):
        acc = r["downstream_accuracy"][name]
        print(f"  {name}: downstream acc  id={acc['id']}  morphology={acc['morphology_help']}  "
              f"control={acc['control_no_help']}")
    print(f"\nsummary: {r['summary']}")
    print(f"checks: {r['checks']}")
    print("\nDemo OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

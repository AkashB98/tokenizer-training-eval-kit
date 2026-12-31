"""Synthetic corpus generation (seeded, stdlib only, no real text).

Design that makes the headline experiment honest:

* The tokenizer is trained on an *unlabelled* corpus. Classification stems
  appear there only in their base / -s / -ed forms; their -ing forms never
  appear anywhere in training. Filler verbs appear in all four forms, so
  the ``-ing`` pattern itself is learnable.
* The downstream classifier is trained on labelled sentences using only
  base / -s / -ed forms of the classification stems.
* The morphology test set uses the held-out -ing forms of those same
  stems: the stem is known, the suffix is known, the whole word is not.
  A subword tokenizer can compose it; a whitespace tokenizer cannot.
* The control test set uses -ing forms of wholly novel stems whose class
  labels are assigned by the generator. No tokenizer can recover a stem
  it has never seen, so no tokenizer should beat chance there by much.
"""
import random

SEED = 20261230

# Filler verbs: every form appears in the tokenizer corpus.
FILLER_STEMS = [
    "walk", "talk", "sing", "read", "call", "ask", "work", "help",
    "look", "wait", "start", "turn", "move", "show", "try", "keep",
    "bring", "think", "grow", "learn", "build", "write", "drive", "plant",
]

# Classification stems, by (synthetic, generator-assigned) class.
SPORTS_STEMS = ["play", "jump", "kick", "climb", "lift"]
HOME_STEMS = ["cook", "clean", "paint", "wash", "watch"]
CLASS_STEMS = SPORTS_STEMS + HOME_STEMS

# Wholly novel stems used only in the control test set.
CONTROL_SPORTS_STEMS = ["surf", "golf", "fish", "hunt", "camp"]
CONTROL_HOME_STEMS = ["dust", "iron", "fold", "sweep", "scrub"]
CONTROL_STEMS = CONTROL_SPORTS_STEMS + CONTROL_HOME_STEMS

NOUNS = [
    "kid", "cat", "dog", "bird", "team", "cook", "guard", "artist",
    "runner", "teacher", "farmer", "singer", "worker", "friend", "player",
    "doctor", "driver", "writer", "builder", "painter", "student", "visitor",
    "manager", "engineer", "designer", "captain", "officer", "scholar", "traveler",
]
PLACES = ["park", "home", "garden", "field", "kitchen", "yard", "market", "school",
          "library", "station", "village", "harbor", "museum", "theater", "bakery", "clinic"]
TIMES = ["today", "daily", "often", "now", "early", "late"]
ADJECTIVES = [
    "happy", "quick", "bright", "gentle", "clever", "brave", "calm", "eager",
    "proud", "busy", "young", "strong", "kind", "careful", "cheerful", "honest",
]


def forms(stem):
    """Regular synthetic morphology: simple suffix appending only."""
    return {
        "base": stem,
        "s": stem + "s",
        "ed": stem + "ed",
        "ing": stem + "ing",
    }


def _sentence(rng, verb_word):
    noun = rng.choice(NOUNS)
    place = rng.choice(PLACES)
    time = rng.choice(TIMES)
    template = rng.randrange(5)
    if template == 0:
        return f"the {noun} {verb_word} at the {place} {time}"
    if template == 1:
        return f"a {noun} {verb_word} in the {place} {time}"
    if template == 2:
        return f"the {noun} and the {noun} {verb_word} {time}"
    if template == 3:
        adj = rng.choice(ADJECTIVES)
        return f"the {adj} {noun} {verb_word} at the {place} {time}"
    return f"{time} the {noun} {verb_word} at the {place}"


def _present_sentence(rng, ing_word):
    noun = rng.choice(NOUNS)
    place = rng.choice(PLACES)
    return f"the {noun} is {ing_word} at the {place}"


def generate_tokenizer_corpus(n_sentences=1200, seed=SEED):
    """Unlabelled sentences for tokenizer training (train split)."""
    rng = random.Random(seed)
    sentences = []
    all_stems = FILLER_STEMS + CLASS_STEMS
    for _ in range(n_sentences):
        stem = rng.choice(all_stems)
        form_names = ["base", "s", "ed", "ing"] if stem in FILLER_STEMS else ["base", "s", "ed"]
        word = forms(stem)[rng.choice(form_names)]
        sentences.append(_sentence(rng, word))
    return sentences


def generate_eval_text(n_sentences=300, seed=SEED + 1):
    """Held-out text for compression / fallback metrics (eval split).

    Same generator, different seed; includes -ing forms of filler verbs
    and base/-s/-ed forms of classification stems, mirroring training.
    """
    return generate_tokenizer_corpus(n_sentences, seed=seed)


def _labelled(stems_with_labels, form_name, seed, reps=4):
    rng = random.Random(seed)
    docs, labels = [], []
    for stem, label in stems_with_labels:
        word = forms(stem)[form_name]
        for _ in range(reps):
            if form_name == "ing":
                docs.append(_present_sentence(rng, word))
            else:
                docs.append(_sentence(rng, word))
            labels.append(label)
    order = list(range(len(docs)))
    rng.shuffle(order)
    return [docs[i] for i in order], [labels[i] for i in order]


def classifier_train(seed=SEED + 2):
    """Labelled train docs: base/-s/-ed forms only, both classes."""
    pairs = [(s, 1) for s in SPORTS_STEMS] + [(s, 0) for s in HOME_STEMS]
    docs, labels = [], []
    for form_name, form_seed in (("base", seed), ("s", seed + 10), ("ed", seed + 20)):
        d, y = _labelled(pairs, form_name, form_seed, reps=4)
        docs += d
        labels += y
    rng = random.Random(seed + 99)
    order = list(range(len(docs)))
    rng.shuffle(order)
    return [docs[i] for i in order], [labels[i] for i in order]


def classifier_id_test(seed=SEED + 3):
    """In-distribution test: same forms as training, fresh sentences."""
    pairs = [(s, 1) for s in SPORTS_STEMS] + [(s, 0) for s in HOME_STEMS]
    return _labelled(pairs, "ed", seed, reps=4)


def morphology_test(seed=SEED + 4):
    """HELP set: held-out -ing forms of known stems (shared stem+suffix)."""
    pairs = [(s, 1) for s in SPORTS_STEMS] + [(s, 0) for s in HOME_STEMS]
    return _labelled(pairs, "ing", seed, reps=4)


def control_test(seed=SEED + 5):
    """CONTROL set: -ing forms of wholly novel stems. Should NOT help."""
    pairs = [(s, 1) for s in CONTROL_SPORTS_STEMS] + [(s, 0) for s in CONTROL_HOME_STEMS]
    return _labelled(pairs, "ing", seed, reps=4)


def training_vocabulary(sentences):
    vocab = set()
    for s in sentences:
        vocab.update(s.split())
    return vocab

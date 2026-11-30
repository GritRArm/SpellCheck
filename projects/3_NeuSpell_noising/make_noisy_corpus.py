"""Build a synthetic spelling-correction corpus (noisy -> clean pairs) with the
three NeuSpell noising strategies: RANDOM, WORD, PROB (+ PROB+WORD).

The noising algorithms themselves are NeuSpell's original code (MIT licence),
loaded straight from code/neuspell/neuspell/noising/ so the heavy `neuspell`
package (torch, transformers, ...) is never imported. Needs only numpy + tqdm.

Usage:
    python -I make_noisy_corpus.py --input clean.txt --out_dir corpus_out
    python -I make_noisy_corpus.py --input clean.txt --methods random word --seed 1

Input: one clean sentence per line, tokens separated by spaces
       (NeuSpell tokenises with spaCy first, so punctuation is a separate token).
Output, for every method M:
    corpus_out/M.clean.txt   the clean sentences   (training target)
    corpus_out/M.noisy.txt   the noised sentences  (training input)
Line i of the two files is one aligned pair; both have the same token count.
"""
import argparse
import gzip
import importlib.util
import os
import random
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NOISING_DIR = os.path.join(HERE, "code", "neuspell", "neuspell", "noising")
RES_DIR = os.path.join(HERE, "code", "neuspell", "data", "noising_resources")


def _utf8_open(file, mode="r", *args, **kwargs):
    # NeuSpell calls open() without an encoding. On Windows that defaults to cp1252,
    # and the UTF-8 misspelling tables would then fail to load or load garbled.
    if "b" not in mode and "encoding" not in kwargs:
        kwargs["encoding"] = "utf-8"
    return open(file, mode, *args, **kwargs)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(NOISING_DIR, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.open = _utf8_open  # module-level name shadows the builtin inside that module only
    return mod


crn, wrn, pcrn = _load("crn_utils"), _load("wrn_utils"), _load("pcrn_utils")


def noise_random(lines, **_):
    """RANDOM: per word, P=0.1 each of swap / drop / add / keyboard-neighbour, 0.6 unchanged.
    Edits only touch internal characters; words of length <= 2 are never changed."""
    return crn.get_line_representation(lines)


def noise_word(lines, word_prob=0.20, **_):
    """WORD: replace a word with a real human misspelling of it from a lookup table
    (~18k correct words -> observed misspellings), aiming for `word_prob` of all tokens."""
    folder = os.path.join(RES_DIR, "en-word-replacement-noise")
    vocab = wrn._load_assorted_mistakes(os.path.join(folder, "combined_data_homophones_stats.tsv"))
    mappings = wrn._load_assorted_mistakes_mappings(os.path.join(folder, "combined_data_homophones.tsv"))
    return wrn.noisyfy_word_tokens(lines, vocab, mappings, expected_prob=word_prob)


_prob_cache = {}


def noise_prob(lines, **_):
    """PROB: character-level confusion statistics learnt from real misspellings,
    conditioned on 0-3 characters of left context (back-off weights 0.025/0.05/0.2/0.7),
    plus a 10% chance of swapping a word for a homophone (their <-> there)."""
    if not _prob_cache:
        folder = os.path.join(RES_DIR, "en-probchar-replacement-noise")
        homophones = {}
        with open(os.path.join(folder, "homophones.txt"), encoding="utf-8") as f:
            for line in f:
                w1, w2 = line.rstrip("\n").split("\t")
                homophones.setdefault(w1, []).append(w2)
        stats_json = os.path.join(folder, "moe_misspellings_train_ascii_stats_left_context.json")
        if not os.path.exists(stats_json):  # stored gzipped in git (76 MB -> 6 MB); unpack once
            print("unpacking PROB stats .json.gz (first run only)...", file=sys.stderr)
            with gzip.open(stats_json + ".gz", "rb") as src, open(stats_json, "wb") as dst:
                shutil.copyfileobj(src, dst)
        print("loading PROB stats (76 MB json)...", file=sys.stderr)
        _prob_cache["stats"] = pcrn.load_stats(stats_json)
        _prob_cache["homophones"] = homophones
    return pcrn.noisyfy_backoff_homophones(
        _prob_cache["stats"], lines, [0.025, 0.05, 0.2, 0.7], _prob_cache["homophones"], 0)


METHODS = {"random": noise_random, "word": noise_word, "prob": noise_prob}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="clean text, one sentence per line")
    ap.add_argument("--out_dir", default="corpus_out")
    ap.add_argument("--methods", nargs="+", default=["random", "word", "prob", "prob+word"],
                    choices=["random", "word", "prob", "prob+word"])
    ap.add_argument("--word_prob", type=float, default=0.20, help="WORD: target share of noised tokens")
    ap.add_argument("--seed", type=int, default=11690)
    args = ap.parse_args()

    with open(args.input, encoding="utf-8") as f:
        clean = [" ".join(l.split()) for l in f if l.strip()]
    os.makedirs(args.out_dir, exist_ok=True)

    for m in args.methods:
        random.seed(args.seed)
        np.random.seed(args.seed)
        if m == "prob+word":  # as in the paper: concatenate the PROB and WORD training sets
            noisy = noise_prob(clean) + noise_word(clean, word_prob=args.word_prob)
            tgt = clean + clean
        else:
            noisy = METHODS[m](clean, word_prob=args.word_prob)
            tgt = clean
        assert len(noisy) == len(tgt)
        changed = sum(a != b for n, c in zip(noisy, tgt) for a, b in zip(n.split(), c.split()))
        total = sum(len(c.split()) for c in tgt)
        for kind, data in (("clean", tgt), ("noisy", noisy)):
            with open(os.path.join(args.out_dir, f"{m}.{kind}.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(data) + "\n")
        print(f"[{m}] {len(tgt)} pairs, {changed}/{total} tokens noised ({100 * changed / max(total, 1):.1f}%)"
              f" -> {args.out_dir}/{m}.noisy.txt / .clean.txt")


if __name__ == "__main__":
    main()

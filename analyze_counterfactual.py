"""Counterfactual (output) invariance: does the transcript change when the accent does?

    python analyze_counterfactual.py --runs results --out results/summary_counterfactual.md

Uses saved predictions only. For a test sentence read by speakers i and j, the disagreement is
the word edit distance between the two *transcripts* divided by the number of reference words
(summed over sentences). The reference is used only for the denominator and to check that both
speakers were scored against the same words.
    cross-accent pairs  approximate counterfactuals: same words, different accent AND speaker
    same-accent pairs   same words, same accent, different speaker (speaker-only comparison)
Primary measure (held): a held-out-accent speaker vs a speaker of any other accent.
Deltas vs ERM are within fold and seed; 95% CIs resample speakers within accent.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

from analyze_robust import FIVE, MAIN, METHODS

SETS = {"test_seen_spk", "test_unseen_spk", "test_unseen_acc"}


def make_normalizer():
    try:
        from transformers import WhisperTokenizer
        t = WhisperTokenizer.from_pretrained("openai/whisper-base")
        return EnglishTextNormalizer(t.english_spelling_normalizer), True
    except Exception:
        return EnglishTextNormalizer({}), False


NORM, HAS_SPELLING = make_normalizer()


@lru_cache(maxsize=None)
def words(s):
    return tuple(NORM(s).split())


@lru_cache(maxsize=None)
def dist(a, b):
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def load(path: Path):
    """-> accent of each speaker, held-out speakers, num[i,j], den[i,j], same[i,j], cnt[i,j]."""
    f = path / "predictions.jsonl"
    if not f.exists():
        return None
    acc, held, by_sent, check = {}, set(), defaultdict(dict), [0, 0]
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        if r["set"] not in SETS:
            continue
        acc[r["speaker"]] = r["accent"]
        if r["set"] == "test_unseen_acc":
            held.add(r["speaker"])
        ref, hyp = words(r["ref"]), words(r["hyp"])
        check[0] += dist(ref, hyp) == r["errors"]
        check[1] += 1
        by_sent[r["sent_id"]][r["speaker"]] = (ref, hyp)
    spk = sorted(acc)
    ix = {s: k for k, s in enumerate(spk)}
    n = len(spk)
    num, den, same, cnt = (np.zeros((n, n)) for _ in range(4))
    for d in by_sent.values():
        items = sorted(d.items())
        for x in range(len(items)):
            for y in range(x + 1, len(items)):
                (si, (ri, hi)), (sj, (rj, hj)) = items[x], items[y]
                if ri != rj:
                    continue
                i, j = ix[si], ix[sj]
                a, b = (hi, hj) if hi <= hj else (hj, hi)
                for M, v in ((num, dist(a, b)), (den, len(ri)), (same, hi == hj), (cnt, 1)):
                    M[i, j] += v
                    M[j, i] += v
    return {"spk": spk, "acc": np.array([acc[s] for s in spk]), "held": np.array([s in held for s in spk]),
            "num": num, "den": den, "same": same, "cnt": cnt, "check": check}


def measures(r, w=None):
    """Disagreement (%) for each pair type; w = speaker multiplicities (bootstrap)."""
    n = len(r["spk"])
    W = np.ones((n, n)) if w is None else np.outer(w, w)
    W = W * ~np.eye(n, dtype=bool)
    same = r["acc"][:, None] == r["acc"][None, :]
    held1 = r["held"][:, None] & ~r["held"][None, :]
    out = {}
    for k, m in (("held", held1), ("cross", ~same), ("same", same)):
        out[k] = 100 * (W * m * r["num"]).sum() / (W * m * r["den"]).sum()
    out["ident"] = 100 * (W * held1 * r["same"]).sum() / (W * held1 * r["cnt"]).sum()
    out["gap"] = out["cross"] - out["same"]
    return out


def compare(base, other, n_boot=2000):
    """base/other: lists of runs matched by fold and seed. Mean over cells of the delta."""
    keys = ("held", "cross", "same", "gap", "ident")
    def delta(wmap):
        ds = []
        for a, b in zip(base, other):
            w = None if wmap is None else np.array([wmap.get(s, 0) for s in a["spk"]], float)
            ma, mb = measures(a, w), measures(b, w)
            ds.append([mb[k] - ma[k] for k in keys])
        return np.array(ds)
    cells = delta(None)
    groups = defaultdict(list)
    for s, a in zip(base[0]["spk"], base[0]["acc"]):
        groups[a].append(s)
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(n_boot):
        w = defaultdict(int)
        for g in groups.values():
            pick = rng.choice(g, len(g))
            while len(set(pick)) < 2:          # need one same-accent pair per accent
                pick = rng.choice(g, len(g))
            for s in pick:
                w[s] += 1
        boots.append(delta(w).mean(0))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return {k: (cells[:, i].mean(), lo[i], hi[i], int((cells[:, i] > 0).sum()), len(cells))
            for i, k in enumerate(keys)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    runs, lines = Path(args.runs), []
    emit = lambda s="": (print(s, flush=True), lines.append(s))
    cache = {}
    def get(name):
        if name not in cache:
            cache[name] = load(runs / name)
        return cache[name]

    emit("# Counterfactual disagreement (does the transcript change with the accent?)\n")
    emit("Word edit distance between two speakers' transcripts of the same test sentence, per reference word (%). "
         "held = held-out-accent speaker vs speaker of another accent; cross = all different-accent pairs; "
         "same = same-accent pairs (different speaker); identical = % of held pairs with the same transcript.\n")

    extra = [("pair-decoder-same", "Pair InfoNCE, decoder, same-accent pairs")]
    blocks = [
        ("whisper-base, 3 seeds x 3 folds", "", MAIN, [0, 1, 2], METHODS),
        ("whisper-base, seed 0, 5 folds", "", FIVE, [0], METHODS),
        ("whisper-base, seed 0, 3 folds (same-accent control)", "", MAIN, [0], METHODS[:1] + extra),
        ("whisper-small, seed 0, 3 folds", "small-", MAIN, [0], METHODS),
        ("whisper-small, seeds 0-1, 3 folds", "small-", MAIN, [0, 1], [METHODS[0], METHODS[-1]]),
    ]
    for title, pre, folds, seeds, methods in blocks:
        cells = [(f, s) for f in folds for s in seeds]
        emit(f"\n## {title}\n")
        emit("| method | held | cross | same | cross - same | identical % | Δheld vs ERM [95% CI], cells worse | "
             "Δcross | Δsame | Δ(cross - same) |")
        emit("|---|---|---|---|---|---|---|---|---|---|")
        erm = [get(f"{pre}erm_{f}_s{s}") for f, s in cells]
        for m, name in [("zeroshot", "Zero-shot")] + list(methods):
            xs = [get(f"{pre}{m}_{f}_s{s}") for f, s in cells]
            if any(x is None for x in xs):
                continue
            ms = [measures(x) for x in xs]
            av = {k: np.mean([q[k] for q in ms]) for k in ms[0]}
            row = f"| {name} | {av['held']:.2f} | {av['cross']:.2f} | {av['same']:.2f} | {av['gap']:.2f} | {av['ident']:.1f} | "
            if m == "erm":
                emit(row + "- | - | - | - |")
                continue
            c = compare(erm, xs)
            f_ = lambda k: f"{c[k][0]:+.2f} [{c[k][1]:+.2f}, {c[k][2]:+.2f}]"
            emit(row + f"{f_('held')}, {c['held'][3]}/{c['held'][4]} | {f_('cross')} | {f_('same')} | {f_('gap')} |")

    emit("\n## Strength of each loss (whisper-base, korean tuning fold, seed 0, 1 run each)\n")
    emit("| method | weight | accent probe (target layer) | speaker probe (final) | held-out WER | unseen WER | held disagreement |")
    emit("|---|---|---|---|---|---|---|")
    for name, wt, run, fin in [
            ("ERM", "-", "sweep1-erm", False),
            ("InfoNCE, encoder", "0.1", "sweep1-pair-enc_mid-lam0.1", False),
            ("InfoNCE, encoder", "1", "sweep1-pair-enc_mid-lam1.0", False),
            ("Accent-hard", "0.1", "diag-hard-lam0.1", False), ("Accent-hard", "1", "diag-hard-lam1", False),
            ("Cosine", "1", "diag-cos-lam1", False), ("Cosine", "10", "diag-cos-lam10", False),
            ("Adversarial (final layer; ERM 67.8)", "0.1", "sweep1-adv-w0.1", True),
            ("Adversarial (final layer; ERM 67.8)", "1", "sweep1-adv-w1.0", True)]:
        d = runs / f"{run}_korean_s0"
        res = json.loads((d / "results.json").read_text())
        pr = json.loads((d / "probe.json").read_text())["layers"]
        L = len(pr) - 1
        emit(f"| {name} | {wt} | {100 * pr[L if fin else L // 2]['accent_acc']:.1f} | {100 * pr[L]['speaker_acc']:.1f} | "
             f"{100 * res['held_out_accent_wer']:.2f} | {100 * res['unseen_speakers']['average_wer']:.2f} | "
             f"{measures(get(f'{run}_korean_s0'))['held']:.2f} |")

    ok, tot = np.sum([x["check"] for x in cache.values() if x], axis=0)
    emit(f"\nCheck: recomputed word errors match the saved ones for {ok}/{tot} utterances "
         f"({100 * ok / tot:.2f}%; spelling map loaded: {HAS_SPELLING}).")
    if args.out:
        Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Accent diversity (claim 3): 6 training speakers spread over k = 2, 3 or 5 accents.

    python analyze_diversity.py --runs results --folds hindi,spanish,vietnamese --out results/summary_diversity.md

Runs: div-encoder-k{k}-sub{s}_{fold}_s0 (encoder-only, 1 epoch, 2700 pairs, 6 speakers).
References: zeroshot-evalgeneral and scope-encoder (same recipe, all 15 training speakers).
Test sets are identical in every run (seed 0), so runs are compared speaker by speaker.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from l2arctic import SPEAKER_ACCENT

KS = [2, 3, 5]
METRICS = [
    ("held-out accent", lambda r: r["held_out_accent_wer"]),
    ("unseen speakers", lambda r: r["unseen_speakers"]["average_wer"]),
    ("worst group", lambda r: r["unseen_speakers"]["worst_group_wer"]),
    ("gap", lambda r: r["unseen_speakers"]["wer_gap"]),
    ("spontaneous L2", lambda r: r["sets"]["suitcase"]["wer"]),
    ("native (LibriSpeech)", lambda r: r["sets"]["librispeech"]["wer"]),
]


def load(d: Path):
    if not (d / "results.json").exists():
        return None
    res = json.loads((d / "results.json").read_text())
    spk = defaultdict(lambda: np.zeros(2))
    for line in open(d / "predictions.jsonl", encoding="utf-8"):
        r = json.loads(line)
        spk[r["set"], r["speaker"]] += (r["errors"], r["ref_words"])
    return res, spk


def paired(a, b, sets, n_boot=2000):
    """b - a in WER points; bootstrap over speakers."""
    keys = sorted(k for k in set(a) & set(b) if k[1] in sets)
    ea = np.array([a[k] for k in keys]); eb = np.array([b[k] for k in keys])
    idx = np.random.default_rng(0).integers(0, len(keys), (n_boot, len(keys)))
    boot = eb[idx, 0].sum(1) / eb[idx, 1].sum(1) - ea[idx, 0].sum(1) / ea[idx, 1].sum(1)
    d = eb[:, 0] / eb[:, 1] - ea[:, 0] / ea[:, 1]
    delta = eb[:, 0].sum() / eb[:, 1].sum() - ea[:, 0].sum() / ea[:, 1].sum()
    return (f"{100 * delta:+.2f} [{100 * np.percentile(boot, 2.5):+.2f}, {100 * np.percentile(boot, 97.5):+.2f}], "
            f"{int((d < 0).sum())}/{int((d > 0).sum())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results")
    ap.add_argument("--folds", default="hindi,spanish,vietnamese")
    ap.add_argument("--subsets", default="0,1,2")
    ap.add_argument("--scope", default="encoder")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    runs, folds = Path(args.runs), args.folds.split(",")
    subsets = [int(x) for x in args.subsets.split(",")]
    lines = []
    emit = lambda s="": (print(s), lines.append(s))

    div = {(k, s, f): x for k in KS for s in subsets for f in folds
           if (x := load(runs / f"div-{args.scope}-k{k}-sub{s}_{f}_s0"))}
    refs = {name: {f: x for f in folds if (x := load(runs / f"{cond}_{f}_s0"))}
            for name, cond in [("Zero-shot", "zeroshot-evalgeneral"),
                               (f"All 15 speakers, 5 accents ({args.scope} only)", f"scope-{args.scope}")]}
    emit(f"### Accent diversity at 6 training speakers ({len(div)} of {len(KS) * len(subsets) * len(folds)} runs)\n")
    emit("Mean over folds and accent subsets (± SD over the 3 subset means, each averaged over folds).\n")
    emit("| training data | runs | " + " | ".join(m for m, _ in METRICS) + " |")
    emit("|---|---|" + "---|" * len(METRICS))
    for name, xs in refs.items():
        if xs:
            emit(f"| {name} | {len(xs)} | " + " | ".join(
                f"{100 * np.mean([fn(x[0]) for x in xs.values()]):.2f}" for _, fn in METRICS) + " |")
    for k in KS:
        got = [s for s in subsets if all((k, s, f) in div for f in folds)]
        if not got:
            continue
        cells = []
        for _, fn in METRICS:
            per = [100 * np.mean([fn(div[(k, s, f)][0]) for f in folds]) for s in got]
            sd = np.std(per, ddof=1) if len(per) > 1 else 0.0
            cells.append(f"{np.mean(per):.2f} ± {sd:.2f}")
        emit(f"| 6 speakers, {k} accents | {len(got) * len(folds)} | " + " | ".join(cells) + " |")

    # Paired: errors summed per (fold, set, speaker) over subsets, so every k sees each
    # speaker's utterances the same number of times.
    def pooled(k):
        t = defaultdict(lambda: np.zeros(2))
        for s in subsets:
            for f in folds:
                if (k, s, f) in div:
                    for (set_, spk), v in div[(k, s, f)][1].items():
                        t[(f, set_, spk)] += v
        return t

    complete = [k for k in KS if all((k, s, f) in div for s in subsets for f in folds)]
    if len(complete) > 1:
        emit("\n### Paired by speaker, subsets pooled (WER points; negative = more accents is better; better/worse)\n")
        emit("| contrast | held-out accent | unseen speakers (all) | spontaneous L2 | native (LibriSpeech) |")
        emit("|---|---|---|---|---|")
        for a, b in [(2, 3), (2, 5), (3, 5)]:
            if a in complete and b in complete:
                pa, pb = pooled(a), pooled(b)
                cells = [paired(pa, pb, sets) for sets in
                         [{"test_unseen_acc"}, {"test_unseen_acc", "test_unseen_spk"}, {"suitcase"}, {"librispeech"}]]
                emit(f"| {b} vs {a} accents | " + " | ".join(cells) + " |")

    emit("\n### Held-out accent WER % by fold (mean over subsets)\n")
    emit("| training data | " + " | ".join(folds) + " |")
    emit("|---|" + "---|" * len(folds))
    for name, xs in refs.items():
        emit(f"| {name} | " + " | ".join(f"{100 * xs[f][0]['held_out_accent_wer']:.2f}" if f in xs else "-"
                                         for f in folds) + " |")
    for k in KS:
        vals = []
        for f in folds:
            v = [div[(k, s, f)][0]["held_out_accent_wer"] for s in subsets if (k, s, f) in div]
            vals.append(f"{100 * np.mean(v):.2f}" if v else "-")
        emit(f"| 6 speakers, {k} accents | " + " | ".join(vals) + " |")

    emit("\n### Every run: training accents and held-out-accent WER %\n")
    emit("| fold | k | subset | training accents | held-out accent | unseen speakers | LibriSpeech |")
    emit("|---|---|---|---|---|---|---|")
    for f in folds:
        for k in KS:
            for s in subsets:
                if (k, s, f) in div:
                    r = div[(k, s, f)][0]
                    accs = sorted({SPEAKER_ACCENT[sp] for sp in r.get("train_speakers", [])})
                    emit(f"| {f} | {k} | {s} | {', '.join(accs)} | {100 * r['held_out_accent_wer']:.2f} | "
                         f"{100 * r['unseen_speakers']['average_wer']:.2f} | {100 * r['sets']['librispeech']['wer']:.2f} |")

    if args.out:
        Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

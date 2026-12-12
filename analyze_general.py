"""General-performance experiment: which weights to fine-tune, and how hard.

    python analyze_general.py --runs results --folds hindi,spanish,vietnamese --out results/summary_general.md

Compares each fine-tuning variant with the standard recipe (full model, lr 1e-5) on
accented speech (held-out accent, unseen speakers, worst group, gap) and on general
performance (spontaneous L2 speech = suitcase; native English = LibriSpeech test-clean).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CONDS = [
    ("zeroshot-evalgeneral", "Zero-shot (no fine-tuning)"),
    ("erm-evalgeneral", "Full fine-tune, lr 1e-5 (standard)"),
    ("full-lr3e-6", "Full fine-tune, lr 3e-6"),
    ("scope-encoder", "Encoder only (decoder frozen)"),
    ("scope-decoder", "Decoder only (encoder frozen)"),
    ("lora-lr1e-4", "LoRA r=32, lr 1e-4"),
    ("lora-lr1e-3", "LoRA r=32, lr 1e-3"),
]
REF = "erm-evalgeneral"


def load(runs: Path, cond: str, fold: str, seed: int = 0):
    d = runs / f"{cond}_{fold}_s{seed}"
    if not (d / "results.json").exists():
        return None
    res = json.loads((d / "results.json").read_text())
    spk = defaultdict(lambda: np.zeros(2))
    for line in open(d / "predictions.jsonl", encoding="utf-8"):
        r = json.loads(line)
        spk[(r["set"], fold, r["speaker"])] += (r["errors"], r["ref_words"])
    probe = json.loads((d / "probe.json").read_text()) if (d / "probe.json").exists() else None
    rel = json.loads((d / "reliance.json").read_text()) if (d / "reliance.json").exists() else None
    return res, spk, probe, rel


def paired(a, b, sets, n_boot=2000):
    keys = sorted(k for k in set(a) & set(b) if k[0] in sets)
    ea = np.array([a[k] for k in keys]); eb = np.array([b[k] for k in keys])
    idx = np.random.default_rng(0).integers(0, len(keys), (n_boot, len(keys)))
    boot = eb[idx, 0].sum(1) / eb[idx, 1].sum(1) - ea[idx, 0].sum(1) / ea[idx, 1].sum(1)
    d = eb[:, 0] / eb[:, 1] - ea[:, 0] / ea[:, 1]
    delta = eb[:, 0].sum() / eb[:, 1].sum() - ea[:, 0].sum() / ea[:, 1].sum()
    return (f"{100 * delta:+.2f} [{100 * np.percentile(boot, 2.5):+.2f}, {100 * np.percentile(boot, 97.5):+.2f}]",
            f"{int((d < 0).sum())}/{int((d > 0).sum())}")


# Seed replication. A seed re-draws held-out speakers, sentence split and batch order, so
# methods are compared within a seed. Seed 0 of the standard recipe is the evaluation-only
# pass of the main-grid ERM model (it adds LibriSpeech); seeds 1+ are fresh `erm` runs.
SEED_CONDS = [
    ("standard", "Full fine-tune, lr 1e-5 (standard)"),
    ("full-lr3e-6", "Full fine-tune, lr 3e-6"),
    ("scope-encoder", "Encoder only, lr 1e-5"),
    ("scope-encoder-lr3e-6", "Encoder only, lr 3e-6"),
]


def run_name(cond: str, seed: int) -> str:
    if cond == "standard":
        return "erm-evalgeneral" if seed == 0 else "erm"
    return cond


def seed_section(runs: Path, folds, seeds, emit):
    metrics = [
        ("held-out accent", lambda r: r["held_out_accent_wer"]),
        ("unseen speakers", lambda r: r["unseen_speakers"]["average_wer"]),
        ("worst group", lambda r: r["unseen_speakers"]["worst_group_wer"]),
        ("gap", lambda r: r["unseen_speakers"]["wer_gap"]),
        ("spontaneous L2", lambda r: r["sets"]["suitcase"]["wer"]),
        ("native (LibriSpeech)", lambda r: r["sets"]["librispeech"]["wer"]),
    ]
    got = {}  # (cond, seed, fold) -> (results, speaker table)
    for c, _ in SEED_CONDS:
        for sd in seeds:
            for f in folds:
                x = load(runs, run_name(c, sd), f, sd)
                if x:
                    got[(c, sd, f)] = x
    complete = [sd for sd in seeds if all((c, sd, f) in got for c, _ in SEED_CONDS for f in folds)]
    emit(f"\n### Seed replication (seeds {','.join(map(str, complete))} complete; WER %)\n")
    if not complete:
        emit("no complete seeds yet")
        return
    emit("Mean over folds within a seed, then mean ± SD over seeds.\n")
    emit("| method | " + " | ".join(m for m, _ in metrics) + " |")
    emit("|---|" + "---|" * len(metrics))
    for c, name in SEED_CONDS:
        cells = []
        for _, fn in metrics:
            per_seed = [100 * np.mean([fn(got[(c, sd, f)][0]) for f in folds]) for sd in complete]
            cells.append(f"{np.mean(per_seed):.2f} ± {np.std(per_seed, ddof=1) if len(per_seed) > 1 else 0:.2f}")
        emit(f"| {name} | " + " | ".join(cells) + " |")

    emit("\nPer-seed values (mean over folds):\n")
    emit("| method | seed | " + " | ".join(m for m, _ in metrics) + " |")
    emit("|---|---|" + "---|" * len(metrics))
    for c, name in SEED_CONDS:
        for sd in complete:
            emit(f"| {name} | {sd} | " + " | ".join(
                f"{100 * np.mean([fn(got[(c, sd, f)][0]) for f in folds]):.2f}" for _, fn in metrics) + " |")

    # Paired vs standard: errors summed per (set, fold, speaker) over seeds (each speaker's
    # utterances from every seed it was tested in); bootstrap over speakers.
    def pooled(c):
        t = defaultdict(lambda: np.zeros(2))
        for sd in complete:
            for f in folds:
                for (set_, fold, spk_), v in got[(c, sd, f)][1].items():
                    t[(set_, fold, spk_)] += v
        return t
    ref = pooled("standard")
    emit("\n**Paired against the standard recipe, all complete seeds pooled** "
         "(WER points; negative = better; speakers better/worse)\n")
    emit("| method | held-out accent | unseen speakers (all) | spontaneous L2 | native (LibriSpeech) |")
    emit("|---|---|---|---|---|")
    for c, name in SEED_CONDS[1:]:
        t = pooled(c)
        cells = []
        for sets in [{"test_unseen_acc"}, {"test_unseen_acc", "test_unseen_spk"}, {"suitcase"}, {"librispeech"}]:
            d, wl = paired(ref, t, sets)
            cells.append(f"{d}, {wl}")
        emit(f"| {name} | " + " | ".join(cells) + " |")

    n = len(complete) * len(folds)
    emit(f"\n**Fold × seed cells where the method beats the standard recipe** (out of {n})\n")
    emit("| method | " + " | ".join(m + (" (lower)" if m != "gap" else " (smaller)") for m, _ in metrics) + " |")
    emit("|---|" + "---|" * len(metrics))
    for c, name in SEED_CONDS[1:]:
        cells = []
        for _, fn in metrics:
            wins = sum(fn(got[(c, sd, f)][0]) < fn(got[("standard", sd, f)][0]) for sd in complete for f in folds)
            cells.append(f"{wins}/{n}")
        emit(f"| {name} | " + " | ".join(cells) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results")
    ap.add_argument("--folds", default="hindi,spanish,vietnamese")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    folds = args.folds.split(",")
    runs = Path(args.runs)
    lines = []
    emit = lambda s="": (print(s), lines.append(s))

    data = {c: [x for f in folds if (x := load(runs, c, f))] for c, _ in CONDS}
    spk = {c: {k: v for x in data[c] for k, v in x[1].items()} for c, _ in CONDS}

    emit(f"### Accented vs general performance (WER %, mean over {len(folds)} folds)\n")
    emit("| method | folds | held-out accent | unseen speakers | worst group | gap | seen speakers | spontaneous L2 | native (LibriSpeech) | accent probe, final layer | memorization |")
    emit("|---|---|---|---|---|---|---|---|---|---|---|")
    for c, name in CONDS:
        xs = data[c]
        if not xs:
            continue
        m = lambda f: 100 * float(np.mean([f(x) for x in xs]))
        u = lambda x: x[0]["unseen_speakers"]
        probe = [x[2]["layers"][-1]["accent_acc"] for x in xs if x[2]]
        mem = [x[3]["memorization"] for x in xs if x[3]]
        emit(f"| {name} | {len(xs)} | {m(lambda x: x[0]['held_out_accent_wer']):.2f} | {m(lambda x: u(x)['average_wer']):.2f} | "
             f"{m(lambda x: u(x)['worst_group_wer']):.2f} | {m(lambda x: u(x)['wer_gap']):.2f} | "
             f"{m(lambda x: x[0]['sets']['test_seen_spk']['wer']):.2f} | {m(lambda x: x[0]['sets']['suitcase']['wer']):.2f} | "
             f"{m(lambda x: x[0]['sets']['librispeech']['wer']):.2f} | "
             f"{(f'{100 * np.mean(probe):.1f}' if probe else '-')} | {(f'{100 * np.mean(mem):+.1f}' if mem else '-')} |")

    emit("\n### Paired against the standard recipe (WER points, same speakers; negative = better; better/worse)\n")
    emit("| method | held-out accent | unseen speakers (all) | spontaneous L2 | native (LibriSpeech) |")
    emit("|---|---|---|---|---|")
    for c, name in CONDS:
        if c == REF or not spk[c]:
            continue
        cells = []
        for sets in [{"test_unseen_acc"}, {"test_unseen_acc", "test_unseen_spk"}, {"suitcase"}, {"librispeech"}]:
            d, wl = paired(spk[REF], spk[c], sets)
            cells.append(f"{d}, {wl}")
        emit(f"| {name} | " + " | ".join(cells) + " |")

    emit("\n### Held-out accent by fold (WER %)\n")
    emit("| method | " + " | ".join(folds) + " |")
    emit("|---|" + "---|" * len(folds))
    for c, name in CONDS:
        vals = []
        for f in folds:
            x = load(runs, c, f)
            vals.append(f"{100 * x[0]['held_out_accent_wer']:.2f}" if x else "-")
        emit(f"| {name} | " + " | ".join(vals) + " |")

    seeds = [int(x) for x in args.seeds.split(",")]
    if len(seeds) > 1:
        seed_section(runs, folds, seeds, emit)

    if args.out:
        Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

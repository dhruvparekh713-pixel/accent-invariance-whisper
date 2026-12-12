"""Accent-prompt experiment: compare prompt conditions per model, paired by speaker.

    python analyze_prompts.py --runs results --folds hindi,spanish,vietnamese

Models (per fold):  zeroshot-evalprompts, erm-evalprompts (ERM, no prompt training),
                    erm-prompts (ERM trained with accent prompts)
Prompts:            none, true, generic, wrong
Sets:               test_unseen_acc (held-out accent: "true" names an accent never trained on),
                    test_unseen_spk (unseen speakers of training accents), suitcase (spontaneous)
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

MODELS = ["zeroshot-evalprompts", "erm-evalprompts", "erm-prompts"]
LABEL = {"zeroshot-evalprompts": "Zero-shot", "erm-evalprompts": "ERM (no prompt training)",
         "erm-prompts": "ERM + prompt training"}
KINDS = ["none", "true", "generic", "wrong"]
SETS = {"test_unseen_acc": "held-out accent", "test_unseen_spk": "unseen spk, training accents",
        "suitcase": "spontaneous"}


def load(runs: Path, folds):
    """table[(model, kind, set)][(fold, speaker)] = [errors, words]"""
    table = defaultdict(lambda: defaultdict(lambda: np.zeros(2)))
    for model in MODELS:
        for fold in folds:
            f = runs / f"{model}_{fold}_s0" / "predictions.jsonl"
            if not f.exists():
                print(f"missing {f}")
                continue
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                name, _, kind = r["set"].partition("@")
                kind = kind or "none"
                table[(model, kind, name)][(fold, r["speaker"])] += (r["errors"], r["ref_words"])
    return table


def wer(cells) -> float:
    e = sum(v[0] for v in cells.values()); w = sum(v[1] for v in cells.values())
    return e / max(w, 1)


def paired(a, b, n_boot=2000, seed=0):
    """b - a in WER points, per-speaker pairing, bootstrap over speakers."""
    keys = sorted(set(a) & set(b))
    ea = np.array([a[k] for k in keys]); eb = np.array([b[k] for k in keys])
    d = eb[:, 0] / eb[:, 1] - ea[:, 0] / ea[:, 1]
    idx = np.random.default_rng(seed).integers(0, len(keys), (n_boot, len(keys)))
    boot = eb[idx, 0].sum(1) / eb[idx, 1].sum(1) - ea[idx, 0].sum(1) / ea[idx, 1].sum(1)
    delta = eb[:, 0].sum() / eb[:, 1].sum() - ea[:, 0].sum() / ea[:, 1].sum()
    return 100 * delta, 100 * np.percentile(boot, 2.5), 100 * np.percentile(boot, 97.5), int((d < 0).sum()), int((d > 0).sum()), len(keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results")
    ap.add_argument("--folds", default="hindi,spanish,vietnamese")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    folds = args.folds.split(",")
    t = load(Path(args.runs), folds)
    lines = []
    emit = lambda s="": (print(s), lines.append(s))

    emit("### WER % by model and prompt (pooled over folds)\n")
    for set_, desc in SETS.items():
        emit(f"**{desc}** (`{set_}`)\n")
        emit("| model | " + " | ".join(KINDS) + " |")
        emit("|---|" + "---|" * len(KINDS))
        for m in MODELS:
            emit(f"| {LABEL[m]} | " + " | ".join(f"{100 * wer(t[(m, k, set_)]):.2f}" if t[(m, k, set_)] else "-" for k in KINDS) + " |")
        emit()

    emit("### Prompt effect within each model: prompt − no prompt (WER points, paired by speaker)\n")
    emit("| model | set | prompt | ΔWER | 95% CI | better/worse |")
    emit("|---|---|---|---|---|---|")
    for m in MODELS:
        for set_, desc in SETS.items():
            for k in ["true", "generic", "wrong"]:
                a, b = t[(m, "none", set_)], t[(m, k, set_)]
                if a and b:
                    d, lo, hi, bt, wr, n = paired(a, b)
                    emit(f"| {LABEL[m]} | {desc} | {k} | {d:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {bt}/{wr} (n={n}) |")
    emit()

    emit("### Key contrasts (WER points, paired by speaker; negative = first is better)\n")
    emit("| contrast | set | ΔWER | 95% CI | better/worse |")
    emit("|---|---|---|---|---|")
    contrasts = [
        ("Prompt-trained, true prompt  vs  ERM, no prompt", ("erm-evalprompts", "none"), ("erm-prompts", "true")),
        ("Prompt-trained, no prompt    vs  ERM, no prompt", ("erm-evalprompts", "none"), ("erm-prompts", "none")),
        ("Prompt-trained, generic      vs  ERM, no prompt", ("erm-evalprompts", "none"), ("erm-prompts", "generic")),
        ("Prompt-trained: true vs wrong prompt", ("erm-prompts", "wrong"), ("erm-prompts", "true")),
    ]
    for name, (ma, ka), (mb, kb) in contrasts:
        for set_, desc in SETS.items():
            a, b = t[(ma, ka, set_)], t[(mb, kb, set_)]
            if a and b:
                d, lo, hi, bt, wr, n = paired(a, b)
                emit(f"| {name} | {desc} | {d:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {bt}/{wr} (n={n}) |")

    emit("\n### Held-out accent by fold (WER %)\n")
    emit("| model, prompt | " + " | ".join(folds) + " |")
    emit("|---|" + "---|" * len(folds))
    for m in MODELS:
        for k in KINDS:
            cells = t[(m, k, "test_unseen_acc")]
            vals = []
            for f in folds:
                sub = {key: v for key, v in cells.items() if key[0] == f}
                vals.append(f"{100 * wer(sub):.2f}" if sub else "-")
            emit(f"| {LABEL[m]}, {k} | " + " | ".join(vals) + " |")

    if args.out:
        Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

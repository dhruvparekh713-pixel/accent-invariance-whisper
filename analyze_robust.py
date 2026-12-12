"""Robustness of the main comparison: seeds, more folds, and a larger model.

    python analyze_robust.py --runs results --out results/summary_robust.md --fig results/fig_probe_vs_wer.png

1. Seeds 0-2 on the main folds (hindi, spanish, vietnamese): every method vs ERM, compared
   within a seed (a seed re-draws held-out speakers, sentence split and batch order).
2. Seed 0 on five folds (adds arabic, mandarin).
3. whisper-small on the main folds (seed 0).
4. Dose-response: accent information removed at the middle encoder layer (probe accuracy vs ERM)
   against the change in held-out WER, one point per run, for both model sizes.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

METHODS = [
    ("erm", "ERM"),
    ("group_dro", "Group-DRO"),
    ("pair-enc_mid-cross", "Pair InfoNCE, encoder (original)"),
    ("pair-decoder-cross", "Pair InfoNCE, decoder (original)"),
    ("adversarial", "Adversarial (accent labels)"),
    ("pair-enc_mid-cos-lam10", "Pair cosine, λ=10"),
    ("pair-enc_mid-hard-lam1", "Pair accent-hard InfoNCE, λ=1"),
]
MAIN = ["hindi", "spanish", "vietnamese"]
FIVE = MAIN + ["arabic", "mandarin"]
SETS_HELD = {"test_unseen_acc"}
SETS_ALL = {"test_unseen_acc", "test_unseen_spk"}


def load(runs: Path, name: str):
    d = runs / name
    if not (d / "results.json").exists():
        return None
    res = json.loads((d / "results.json").read_text())
    spk = defaultdict(lambda: np.zeros(2))
    for line in open(d / "predictions.jsonl", encoding="utf-8"):
        r = json.loads(line)
        spk[r["set"], r["speaker"]] += (r["errors"], r["ref_words"])
    probe = json.loads((d / "probe.json").read_text()) if (d / "probe.json").exists() else None
    mid = fin = None
    if probe:
        L = len(probe["layers"]) - 1
        mid = probe["layers"][L // 2]["accent_acc"]
        fin = probe["layers"][L]["accent_acc"]
    return {"res": res, "spk": spk, "probe_mid": mid, "probe_final": fin}


def paired(a, b, sets, n_boot=2000):
    keys = sorted(k for k in set(a) & set(b) if k[1] in sets)
    if not keys:
        return None
    ea = np.array([a[k] for k in keys]); eb = np.array([b[k] for k in keys])
    idx = np.random.default_rng(0).integers(0, len(keys), (n_boot, len(keys)))
    boot = eb[idx, 0].sum(1) / eb[idx, 1].sum(1) - ea[idx, 0].sum(1) / ea[idx, 1].sum(1)
    d = eb[:, 0] / eb[:, 1] - ea[:, 0] / ea[:, 1]
    delta = eb[:, 0].sum() / eb[:, 1].sum() - ea[:, 0].sum() / ea[:, 1].sum()
    # sign test (two-sided) on speakers
    from math import comb
    n_b, n_w = int((d < 0).sum()), int((d > 0).sum())
    n = n_b + n_w
    k = min(n_b, n_w)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return (f"{100 * delta:+.2f} [{100 * np.percentile(boot, 2.5):+.2f}, {100 * np.percentile(boot, 97.5):+.2f}]",
            f"{n_b}/{n_w}", p, len(keys))


def pooled(xs):
    """errors summed per (fold, set, speaker) over the given runs [(fold, run)]."""
    t = defaultdict(lambda: np.zeros(2))
    for fold, x in xs:
        for (set_, spk), v in x["spk"].items():
            t[(fold, set_, spk)] += v
    return t


def pk(t):  # re-key pooled tables so paired() sees (key, set) with set at index 1
    return {((k[0], k[2]), k[1]): v for k, v in t.items()}


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fig", default=None)
    args = ap.parse_args()
    runs = Path(args.runs)
    lines = []
    emit = lambda s="": (print(s), lines.append(s))
    zs = lambda f, s: load(runs, f"zeroshot_{f}_s{s}")

    # ---------------------------------------------------------------- 1. seeds
    seeds = [0, 1, 2]
    got = {(m, f, s): x for m, _ in METHODS for f in MAIN for s in seeds
           if (x := load(runs, f"{m}_{f}_s{s}"))}
    emit("## 1. Three seeds on the main folds (hindi, spanish, vietnamese)\n")
    emit("Mean over folds within a seed, then mean ± SD over seeds. Probe = accent-probe accuracy at the "
         "middle encoder layer (chance 16.7%).\n")
    emit("| method | runs | held-out accent | unseen speakers | worst group | gap | accent probe (mid) |")
    emit("|---|---|---|---|---|---|---|")
    zrow = [x for f in MAIN for s in seeds if (x := zs(f, s))]
    rows = [("Zero-shot", {(f, s): x for f in MAIN for s in seeds if (x := zs(f, s))})] + \
           [(name, {(f, s): got[(m, f, s)] for f in MAIN for s in seeds if (m, f, s) in got}) for m, name in METHODS]
    for name, xs in rows:
        full = [s for s in seeds if all((f, s) in xs for f in MAIN)]
        if not full:
            continue
        def ms(fn):
            per = [100 * np.mean([fn(xs[(f, s)]) for f in MAIN]) for s in full]
            return f"{np.mean(per):.2f} ± {np.std(per, ddof=1) if len(per) > 1 else 0:.2f}"
        pr = [xs[(f, s)]["probe_mid"] for f in MAIN for s in full if xs[(f, s)]["probe_mid"] is not None]
        emit(f"| {name} | {len(full) * len(MAIN)} | {ms(lambda x: x['res']['held_out_accent_wer'])} | "
             f"{ms(lambda x: x['res']['unseen_speakers']['average_wer'])} | "
             f"{ms(lambda x: x['res']['unseen_speakers']['worst_group_wer'])} | "
             f"{ms(lambda x: x['res']['unseen_speakers']['wer_gap'])} | "
             f"{(f'{100 * np.mean(pr):.1f}' if pr else '-')} |")

    emit("\n**Paired against ERM within each seed, seeds pooled** (WER points; negative = better than ERM; "
         "95% bootstrap CI over speakers; speakers better/worse; two-sided sign test)\n")
    emit("| method | seeds | held-out accent | p | all unseen speakers | p | fold×seed cells worse than ERM (held-out) |")
    emit("|---|---|---|---|---|---|---|")
    for m, name in METHODS[1:]:
        full = [s for s in seeds if all((m, f, s) in got and ("erm", f, s) in got for f in MAIN)]
        if not full:
            continue
        a = pk(pooled([(f, got[("erm", f, s)]) for f in MAIN for s in full]))
        b = pk(pooled([(f, got[(m, f, s)]) for f in MAIN for s in full]))
        h = paired(a, b, SETS_HELD); u = paired(a, b, SETS_ALL)
        worse = sum(got[(m, f, s)]["res"]["held_out_accent_wer"] > got[("erm", f, s)]["res"]["held_out_accent_wer"]
                    for f in MAIN for s in full)
        emit(f"| {name} | {','.join(map(str, full))} | {h[0]}, {h[1]} | {fmt_p(h[2])} | {u[0]}, {u[1]} | {fmt_p(u[2])} | "
             f"{worse}/{len(full) * len(MAIN)} |")

    # ---------------------------------------------------------------- 2. five folds
    emit("\n## 2. Five folds, seed 0 (adds arabic and mandarin)\n")
    five = {(m, f): x for m, _ in METHODS for f in FIVE if (x := load(runs, f"{m}_{f}_s0"))}
    emit("| method | " + " | ".join(FIVE) + " | mean | paired vs ERM, held-out (all folds) | p |")
    emit("|---|" + "---|" * (len(FIVE) + 3))
    zrow = {f: x for f in FIVE if (x := zs(f, 0))}
    emit("| Zero-shot | " + " | ".join(f"{100 * zrow[f]['res']['held_out_accent_wer']:.2f}" if f in zrow else "-" for f in FIVE)
         + f" | {100 * np.mean([zrow[f]['res']['held_out_accent_wer'] for f in zrow]):.2f} | | |")
    for m, name in METHODS:
        fs = [f for f in FIVE if (m, f) in five]
        if not fs:
            continue
        cells = " | ".join(f"{100 * five[(m, f)]['res']['held_out_accent_wer']:.2f}" if (m, f) in five else "-" for f in FIVE)
        mean = f"{100 * np.mean([five[(m, f)]['res']['held_out_accent_wer'] for f in fs]):.2f}" if len(fs) == len(FIVE) else "-"
        pc, pp = "", ""
        common = [f for f in fs if ("erm", f) in five]
        if m != "erm" and common:
            r = paired(pk(pooled([(f, five[("erm", f)]) for f in common])),
                       pk(pooled([(f, five[(m, f)]) for f in common])), SETS_HELD)
            pc, pp = f"{r[0]}, {r[1]} (n={r[3]})", fmt_p(r[2])
        emit(f"| {name} | {cells} | {mean} | {pc} | {pp} |")

    # ---------------------------------------------------------------- 3. whisper-small
    emit("\n## 3. whisper-small (244M parameters; seed 0, main folds)\n")
    small = {(m, f): x for m in ["zeroshot", "erm", "adversarial", "pair-enc_mid-cos-lam10", "pair-enc_mid-hard-lam1"]
             for f in MAIN if (x := load(runs, f"small-{m}_{f}_s0"))}
    names = dict(METHODS) | {"zeroshot": "Zero-shot"}
    emit("| method | folds | held-out accent | unseen speakers | worst group | gap | spontaneous L2 | native (LibriSpeech) | accent probe (mid) | paired vs ERM, held-out | p | paired vs ERM, all unseen | p |")
    emit("|" + "---|" * 13)
    for m in ["zeroshot", "erm", "adversarial", "pair-enc_mid-cos-lam10", "pair-enc_mid-hard-lam1"]:
        fs = [f for f in MAIN if (m, f) in small]
        if not fs:
            continue
        mean = lambda fn: f"{100 * np.mean([fn(small[(m, f)]['res']) for f in fs]):.2f}"
        pr = [small[(m, f)]["probe_mid"] for f in fs if small[(m, f)]["probe_mid"] is not None]
        cells = [str(len(fs)), mean(lambda r: r["held_out_accent_wer"]), mean(lambda r: r["unseen_speakers"]["average_wer"]),
                 mean(lambda r: r["unseen_speakers"]["worst_group_wer"]), mean(lambda r: r["unseen_speakers"]["wer_gap"]),
                 mean(lambda r: r["sets"]["suitcase"]["wer"]),
                 mean(lambda r: r["sets"]["librispeech"]["wer"]) if all("librispeech" in small[(m, f)]["res"]["sets"] for f in fs) else "-",
                 f"{100 * np.mean(pr):.1f}" if pr else "-"]
        common = [f for f in fs if ("erm", f) in small]
        if m not in ("erm",) and common:
            a = pk(pooled([(f, small[("erm", f)]) for f in common])); b = pk(pooled([(f, small[(m, f)]) for f in common]))
            h = paired(a, b, SETS_HELD); u = paired(a, b, SETS_ALL)
            cells += [f"{h[0]}, {h[1]}", fmt_p(h[2]), f"{u[0]}, {u[1]}", fmt_p(u[2])]
        else:
            cells += ["", "", "", ""]
        emit(f"| {names[m]} | " + " | ".join(cells) + " |")

    # ---------------------------------------------------------------- 3b. whisper-small seeds
    sm_seeds = {(m, f, s): x for m in ["erm", "pair-enc_mid-hard-lam1", "adversarial", "pair-enc_mid-cos-lam10"]
                for f in MAIN for s in [0, 1, 2] if (x := load(runs, f"small-{m}_{f}_s{s}"))}
    for m in ["pair-enc_mid-hard-lam1", "adversarial", "pair-enc_mid-cos-lam10"]:
        full = [s for s in [0, 1, 2] if all((m, f, s) in sm_seeds and ("erm", f, s) in sm_seeds for f in MAIN)]
        if len(full) < 2:
            continue
        if m == "pair-enc_mid-hard-lam1" or len(full) >= 2:
            a = pk(pooled([(f, sm_seeds[("erm", f, s)]) for f in MAIN for s in full]))
            b = pk(pooled([(f, sm_seeds[(m, f, s)]) for f in MAIN for s in full]))
            h = paired(a, b, SETS_HELD); u = paired(a, b, SETS_ALL)
            worse = sum(sm_seeds[(m, f, s)]["res"]["held_out_accent_wer"] > sm_seeds[("erm", f, s)]["res"]["held_out_accent_wer"]
                        for f in MAIN for s in full)
            mean = lambda c: np.mean([100 * sm_seeds[(c, f, s)]["res"]["held_out_accent_wer"] for f in MAIN for s in full])
            emit(f"\n**whisper-small, seeds {','.join(map(str, full))} pooled: {names[m]} vs ERM** — held-out "
                 f"{mean(m):.2f} vs {mean('erm'):.2f}; paired held-out {h[0]}, {h[1]} (p={fmt_p(h[2])}); "
                 f"all unseen {u[0]}, {u[1]} (p={fmt_p(u[2])}); fold×seed cells worse: {worse}/{len(full) * len(MAIN)}")

    # ---------------------------------------------------------------- 4. dose-response
    pts = []  # (model, method, d_probe, d_heldout_wer, d_unseen_wer)

    def add(model, m, x, e):
        """Δprobe at the layer the method targets (final for the adversary, middle otherwise)."""
        key = "probe_final" if m == "adversarial" else "probe_mid"
        if m in ("erm", "zeroshot") or not (x and e) or x[key] is None or e[key] is None:
            return
        pts.append((model, m, 100 * (x[key] - e[key]),
                    100 * (x["res"]["held_out_accent_wer"] - e["res"]["held_out_accent_wer"]),
                    100 * (x["res"]["unseen_speakers"]["average_wer"] - e["res"]["unseen_speakers"]["average_wer"])))

    for (m, f, s), x in got.items():
        add("base", m, x, got.get(("erm", f, s)))
    for f in ["arabic", "mandarin"]:
        for m, _ in METHODS[1:]:
            add("base", m, five.get((m, f)), five.get(("erm", f)))
    for (m, f), x in small.items():
        add("small", m, x, small.get(("erm", f)))
    for (m, f, s), x in sm_seeds.items():  # extra whisper-small seeds (seed 0 is above)
        if s > 0:
            add("small", m, x, sm_seeds.get(("erm", f, s)))
    if pts:
        rem = [p for p in pts if p[2] <= -10]; keep = [p for p in pts if p[2] > -10]
        emit(f"\nRuns that cut the targeted-layer probe by >10 points: {len(rem)}; worse than ERM on unseen speakers: "
             f"{sum(p[4] > 0 for p in rem)}, on held-out accent: {sum(p[3] > 0 for p in rem)} "
             f"(smallest unseen increase {min(p[4] for p in rem):+.2f}). Other runs: {len(keep)}, mean Δunseen "
             f"{np.mean([p[4] for p in keep]):+.2f}, Δprobe range [{min(p[2] for p in keep):.1f}, {max(p[2] for p in keep):.1f}].")
    if pts:
        emit("\n## 4. Dose-response: accent information removed vs WER change (one point per run, vs ERM of the same fold and seed)\n")
        emit("| model | runs | Spearman ρ (Δprobe, Δheld-out WER) | Spearman ρ (Δprobe, Δunseen WER) |")
        emit("|---|---|---|---|")
        from scipy.stats import spearmanr
        for model in ["base", "small", "all"]:
            P = [p for p in pts if model == "all" or p[0] == model]
            if len(P) >= 4:
                a = spearmanr([p[2] for p in P], [p[3] for p in P]); b = spearmanr([p[2] for p in P], [p[4] for p in P])
                emit(f"| {model} | {len(P)} | {a.statistic:+.2f} (p={fmt_p(a.pvalue)}) | {b.statistic:+.2f} (p={fmt_p(b.pvalue)}) |")
        emit("\nNegative ρ = the more accent information a method removed (more negative Δprobe), the more WER rose.")
        if args.fig:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            colors = {"group_dro": "#7f7f7f", "pair-enc_mid-cross": "#9ecae1", "pair-decoder-cross": "#4292c6",
                      "adversarial": "#fd8d3c", "pair-enc_mid-cos-lam10": "#e6550d", "pair-enc_mid-hard-lam1": "#a63603"}
            fig, ax = plt.subplots(figsize=(6.2, 4.4))
            ax.axhline(0, color="#bbb", lw=0.8); ax.axvline(0, color="#bbb", lw=0.8)
            for m, name in METHODS[1:]:
                for model, mk in [("base", "o"), ("small", "^")]:
                    P = [p for p in pts if p[1] == m and p[0] == model]
                    if P:
                        ax.scatter([p[2] for p in P], [p[4] for p in P], c=colors[m], marker=mk, s=34 if model == "base" else 60,
                                   edgecolors="white", linewidths=0.6,
                                   label=name if model == "base" else None)
            ax.set_xlabel("Δ accent-probe accuracy vs ERM at the layer the method targets (points)\n(final encoder layer for the adversary, middle layer otherwise)", fontsize=9)
            ax.set_ylabel("Δ WER on unseen speakers vs ERM (points)")
            ax.set_title("Removing accent information raises WER\n(circles: whisper-base runs; triangles: whisper-small)", fontsize=10)
            ax.legend(fontsize=7.5, frameon=False, loc="upper right")
            fig.tight_layout(); fig.savefig(args.fig, dpi=200)
            emit(f"\nFigure: {args.fig}")

    if args.out:
        Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

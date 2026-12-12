"""Combine runs across folds and seeds into the paper's tables.

Reads every run directory under --runs that has results.json (plus probe.json and
reliance.json when present). A run's condition is read from its config, so directory
names don't matter. Smoke-test runs (--max-steps / --max-eval-utts) are ignored.

Tables:
  1. Main table, one row per condition, averaged over folds and seeds:
     held-out-accent WER, unseen-speaker average / worst-group WER / gap, seen-speaker WER,
     native and suitcase WER if evaluated, accent probe, audio reliance, memorization.
  2. Held-out-accent WER per fold (condition x accent).
  3. Paired comparison against a reference condition (default ERM): per-speaker WER
     differences on the same speakers, with a speaker-level bootstrap CI and a sign test.
     This is the test to use for claims: unpaired CIs with 4 speakers per accent are too
     wide to separate methods, while pairing removes speaker-to-speaker variation.
  4. Claim 3 (if any runs used --n-train-accents): held-out WER and pair-vs-ERM gain by k.

    python aggregate.py --runs /content/drive/MyDrive/accent/runs
    python aggregate.py --runs runs --reference erm --out runs/summary.md
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ACCENTS = ["arabic", "mandarin", "hindi", "korean", "spanish", "vietnamese"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def condition_of(cfg: dict) -> str:
    if cfg.get("epochs", 1) == 0:
        name = "zeroshot" if not cfg.get("init_from") else "evalonly:" + Path(cfg["init_from"]).name.rsplit("_", 2)[0]
    elif cfg["objective"] == "pair":
        name = f"pair/{cfg['placement']}/{cfg['distance']}/{cfg['mode']}/lam{cfg['lam']:g}"  # infonce_hard / cosine are separate conditions
    elif cfg["objective"] == "group_dro":
        name = f"group_dro/eta{cfg['dro_step_size']:g}"
    elif cfg["objective"] == "adversarial":
        name = f"adversarial/w{cfg['adv_weight']:g}"
    else:
        name = cfg["objective"]
    if cfg.get("epochs", 1) != 0:
        name += f"/ep{cfg.get('epochs', 3)}"  # runs with different training length never pool
    if cfg.get("train_scope", "full") != "full":
        name += f"/scope-{cfg['train_scope']}"
    if cfg.get("epochs", 1) != 0 and cfg.get("lr", 1e-5) != 1e-5:
        name += f"/lr{cfg['lr']:g}"
    if cfg.get("train_prompts", "none") != "none":
        name += f"/prompts-{cfg['train_prompts']}"
    if cfg.get("n_train_accents"):
        name += f"/k{cfg['n_train_accents']}x{cfg.get('n_train_speakers')}spk/sub{cfg.get('subset_seed', 0)}"
    model = cfg.get("model", "openai/whisper-base").split("/")[-1]
    if model != "whisper-base":
        name = f"{model}:{name}"
    return name


def load_runs(roots: list[Path]) -> list[dict]:
    runs = []
    for root in roots:
        for res_path in sorted(root.rglob("results.json")):
            d = res_path.parent
            res = json.loads(res_path.read_text())
            cfg = res.get("config") or json.loads((d / "config.json").read_text())
            if cfg.get("max_steps") or cfg.get("max_eval_utts"):
                continue
            run = {"dir": d, "cfg": cfg, "res": res, "cond": condition_of(cfg),
                   "fold": cfg.get("test_accent") or "all", "seed": cfg.get("seed", 0)}
            for extra in ("probe", "reliance"):
                f = d / f"{extra}.json"
                run[extra] = json.loads(f.read_text()) if f.exists() else None
            # Per-speaker error counts for paired tests.
            spk = defaultdict(lambda: [0, 0])
            pred = d / "predictions.jsonl"
            if pred.exists():
                with open(pred, encoding="utf-8") as fh:
                    for line in fh:
                        r = json.loads(line)
                        spk[(r["set"], r["speaker"])][0] += r["errors"]
                        spk[(r["set"], r["speaker"])][1] += r["ref_words"]
            run["spk"] = dict(spk)
            runs.append(run)
    return runs


# ---------------------------------------------------------------------------
# Metrics per run
# ---------------------------------------------------------------------------

def run_metrics(run: dict) -> dict:
    res, us = run["res"], run["res"].get("unseen_speakers", {})
    m = {
        "heldout": res.get("held_out_accent_wer"),
        "unseen_avg": us.get("average_wer"),
        "worst": us.get("worst_group_wer"),
        "gap": us.get("wer_gap"),
        "seen": res["sets"].get("test_seen_spk", {}).get("wer"),
        "native": res["sets"].get("native", {}).get("wer"),
        "librispeech": res["sets"].get("librispeech", {}).get("wer"),
        "suitcase": res["sets"].get("suitcase", {}).get("wer"),
        "dev": res.get("best_dev_wer"),
    }
    if run["probe"]:
        layers = run["probe"]["layers"]
        m["probe_final"] = layers[-1]["accent_acc"]
        m["probe_max"] = max(l["accent_acc"] for l in layers[1:])
    if run["reliance"]:
        m["reliance"] = run["reliance"]["audio_reliance"]["test_sentences"]
        m["memorization"] = run["reliance"]["memorization"]
    return m


def mean_over(runs: list[dict], key: str):
    vals = [run_metrics(r).get(key) for r in runs]
    vals = [v for v in vals if v is not None]
    return (float(np.mean(vals)), len(vals)) if vals else (None, 0)


def fmt(x, pct=True):
    if x is None:
        return "-"
    return f"{100 * x:.2f}" if pct else f"{x:.3f}"


# ---------------------------------------------------------------------------
# Paired comparison
# ---------------------------------------------------------------------------

def speaker_table(runs: list[dict], sets: tuple[str, ...]) -> dict:
    """(fold, speaker) -> [errors, words], summed over seeds and the given test sets."""
    out = defaultdict(lambda: np.zeros(2))
    for r in runs:
        for (s, spk), (e, w) in r["spk"].items():
            if s in sets:
                out[(r["fold"], spk)] += (e, w)
    return out


def paired(ref_runs, runs, sets, n_boot=2000, seed=0):
    a, b = speaker_table(ref_runs, sets), speaker_table(runs, sets)
    keys = sorted(set(a) & set(b))
    if len(keys) < 2:
        return None
    ea = np.array([a[k] for k in keys]); eb = np.array([b[k] for k in keys])
    wa, wb = ea[:, 0] / ea[:, 1], eb[:, 0] / eb[:, 1]
    diff = wb - wa  # negative = better than the reference
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    # Pooled WER difference on resampled speakers.
    boot = eb[idx, 0].sum(1) / eb[idx, 1].sum(1) - ea[idx, 0].sum(1) / ea[idx, 1].sum(1)
    wins, losses = int((diff < 0).sum()), int((diff > 0).sum())
    n = wins + losses
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(wins, losses) + 1)) / 2 ** n) if n else 1.0
    return {
        "n_speakers": len(keys),
        "delta": eb[:, 0].sum() / eb[:, 1].sum() - ea[:, 0].sum() / ea[:, 1].sum(),
        "ci": (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))),
        "wins": wins, "losses": losses, "sign_p": p,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--reference", default="erm/ep1", help="condition to compare against")
    ap.add_argument("--folds", default=None, help="comma-separated folds to include (e.g. exclude the tuning fold)")
    ap.add_argument("--filter", default=None, help="only conditions containing this text")
    ap.add_argument("--out", default=None, help="write the tables as markdown here")
    args = ap.parse_args()

    runs = load_runs([Path(r) for r in args.runs])
    if args.folds:
        keep = {f.strip() for f in args.folds.split(",")}
        runs = [r for r in runs if r["fold"] in keep]
    if args.filter:
        runs = [r for r in runs if args.filter in r["cond"] or r["cond"] == args.reference]
    if not runs:
        raise SystemExit("no finished runs found")
    by_cond = defaultdict(list)
    for r in runs:
        by_cond[r["cond"]].append(r)
    conds = sorted(by_cond, key=lambda c: (c != "zeroshot", c != args.reference, c))
    lines = []
    emit = lambda s="": (print(s), lines.append(s))

    # 1. Main table
    emit("## 1. Main results (WER %, mean over folds and seeds; probe = accuracy, chance 16.7%)\n")
    cols = [("heldout", "held-out acc", True), ("unseen_avg", "unseen avg", True), ("worst", "worst grp", True),
            ("gap", "gap", True), ("seen", "seen spk", True), ("librispeech", "librispeech", True),
            ("suitcase", "suitcase", True), ("probe_final", "probe final", True),
            ("reliance", "reliance", False), ("memorization", "memoriz.", True)]
    emit("| condition | folds | seeds | " + " | ".join(c[1] for c in cols) + " |")
    emit("|---|---|---|" + "---|" * len(cols))
    for c in conds:
        rs = by_cond[c]
        cells = [fmt(mean_over(rs, k)[0], pct) for k, _, pct in cols]
        emit(f"| {c} | {len({r['fold'] for r in rs})} | {len({r['seed'] for r in rs})} | " + " | ".join(cells) + " |")

    # 2. Held-out accent per fold
    folds = [a for a in ACCENTS if any(r["fold"] == a for r in runs)]
    if folds:
        emit("\n## 2. Held-out-accent WER % by fold (mean over seeds)\n")
        emit("| condition | " + " | ".join(folds) + " | mean |")
        emit("|---|" + "---|" * (len(folds) + 1))
        for c in conds:
            vals = []
            for f in folds:
                v = [run_metrics(r)["heldout"] for r in by_cond[c] if r["fold"] == f]
                v = [x for x in v if x is not None]
                vals.append(float(np.mean(v)) if v else None)
            have = [v for v in vals if v is not None]
            emit(f"| {c} | " + " | ".join(fmt(v) for v in vals) + f" | {fmt(np.mean(have) if have else None)} |")

    # 3. Paired comparison
    ref = by_cond.get(args.reference)
    if ref:
        for title, sets in [("held-out-accent speakers", ("test_unseen_acc",)),
                            ("all unseen speakers", ("test_unseen_acc", "test_unseen_spk"))]:
            emit(f"\n## 3. Paired vs {args.reference}: {title} (WER points; negative = better)\n")
            emit("| condition | speakers | ΔWER | 95% CI | better/worse | sign-test p |")
            emit("|---|---|---|---|---|---|")
            for c in conds:
                if c == args.reference:
                    continue
                r = paired(ref, by_cond[c], sets)
                if r:
                    emit(f"| {c} | {r['n_speakers']} | {100 * r['delta']:+.2f} | "
                         f"[{100 * r['ci'][0]:+.2f}, {100 * r['ci'][1]:+.2f}] | "
                         f"{r['wins']}/{r['losses']} | {r['sign_p']:.3f} |")
        emit("\nOnly (fold, speaker) combinations present in both conditions are compared.")

    # 4. Claim 3
    k_runs = [r for r in runs if r["cfg"].get("n_train_accents")]
    if k_runs:
        emit("\n## 4. Accent diversity (claim 3): held-out-accent WER % by number of training accents\n")
        table = defaultdict(lambda: defaultdict(list))
        for r in k_runs:
            obj = "pair" if r["cfg"]["objective"] == "pair" else r["cfg"]["objective"]
            table[r["cfg"]["n_train_accents"]][obj].append(run_metrics(r)["heldout"])
        objs = sorted({o for v in table.values() for o in v})
        emit("| k accents | " + " | ".join(objs) + " | pair − erm |")
        emit("|---|" + "---|" * (len(objs) + 1))
        for k in sorted(table):
            means = {o: float(np.mean(table[k][o])) for o in objs if table[k][o]}
            gain = means["pair"] - means["erm"] if "pair" in means and "erm" in means else None
            emit(f"| {k} | " + " | ".join(fmt(means.get(o)) for o in objs) +
                 f" | {('%+.2f' % (100 * gain)) if gain is not None else '-'} |")
        emit("\nClaim 3 predicts the pair − erm gain becomes more negative as k grows.")

    if args.out:
        Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

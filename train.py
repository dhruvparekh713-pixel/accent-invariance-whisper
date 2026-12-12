"""Train and evaluate one condition on one fold.

Examples
--------
Zero-shot baseline (no training, evaluation only):
    python train.py --data data/l2arctic --test-accent korean --epochs 0 --out runs/zeroshot_korean

ERM / Group-DRO / adversarial:
    python train.py --data data/l2arctic --test-accent korean --objective erm
    python train.py --data data/l2arctic --test-accent korean --objective group_dro
    python train.py --data data/l2arctic --test-accent korean --objective adversarial

Pair consistency (placement: enc_final | enc_mid | decoder; mode: cross | same):
    python train.py --data data/l2arctic --test-accent korean --objective pair \
        --placement decoder --distance infonce --lam 0.1 --mode cross

Optional extra test sets:
    --native-data DIR  CMU ARCTIC US speakers (test sentences only): nothing broke for native speech
    --suitcase         L2-ARCTIC suitcase corpus: spontaneous speech, cut into <30 s chunks

Claim 3 (accent diversity), fixed number of voices, e.g.:
    python train.py ... --n-train-accents 3 --n-train-speakers 6 --pairs-per-epoch 2700

Resuming: a run saves last.pt every --save-every steps and at the end of each epoch.
Re-running the same command continues from there; a run with results.json is skipped
(pass --force to redo it). last.pt is deleted when the run finishes.

Every run writes to --out:
    config.json        the arguments
    log.jsonl          training losses and dev WER per epoch
    best.pt            weights with the lowest dev WER
    predictions.jsonl  one line per test utterance (speaker, accent, ref, hyp, errors)
    results.json       WER per test set, per accent, per speaker; worst group; gap; bootstrap CIs
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

from l2arctic import (
    SPEAKERS, PairDataset, make_split, pair_loader, scan, scan_cmu_arctic, scan_librispeech,
    scan_suitcase, to_device, utt_loader,
)
import zlib

from speechModel import ACCENTS, Config, PairWhisper, accent_prompt, load_processor


# ---------------------------------------------------------------------------
# WER
# ---------------------------------------------------------------------------

def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def wer(rows: list[dict]) -> float:
    words = sum(r["ref_words"] for r in rows)
    return sum(r["errors"] for r in rows) / max(words, 1)


def speaker_bootstrap(rows: list[dict], n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% CI for WER, resampling speakers (not utterances) with replacement.

    Utterances from one speaker are correlated, so speakers are the unit of sampling.
    With 4 speakers per accent these intervals are wide; that is the honest answer.
    """
    by_spk = defaultdict(lambda: [0, 0])
    for r in rows:
        by_spk[r["speaker"]][0] += r["errors"]
        by_spk[r["speaker"]][1] += r["ref_words"]
    stats = np.array(list(by_spk.values()), dtype=float)
    if len(stats) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(stats), size=(n, len(stats)))
    samples = stats[idx].sum(1)
    w = samples[:, 0] / np.maximum(samples[:, 1], 1)
    return float(np.percentile(w, 2.5)), float(np.percentile(w, 97.5))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict(model: PairWhisper, utts, processor, normalizer, device, batch_size: int,
            cache_dir, num_workers: int, amp_dtype, prompt_kind: str = "none") -> list[dict]:
    """Transcribe `utts`; with prompt_kind != "none", each speaker's accent prompt is used
    (utterances are grouped by prompt, since a generate() call takes one prompt)."""
    model.eval()
    groups = defaultdict(list)
    for u in utts:
        groups[accent_prompt(prompt_kind, u.accent)].append(u)
    rows = []
    for prompt, group in groups.items():
        rows += _predict_group(model, group, processor, normalizer, device, batch_size,
                               cache_dir, num_workers, amp_dtype, prompt)
    return rows


def _predict_group(model, utts, processor, normalizer, device, batch_size, cache_dir,
                   num_workers, amp_dtype, prompt) -> list[dict]:
    rows = []
    for batch in utt_loader(utts, processor, batch_size, num_workers, cache_dir):
        feats = batch["input_features"].to(device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            hyps = model.transcribe(feats, processor, prompt)
        for u, h in zip(batch["meta"], hyps):
            ref_w, hyp_w = normalizer(u.text).split(), normalizer(h).split()
            rows.append({
                "speaker": u.speaker, "accent": u.accent, "sent_id": u.sent_id,
                "ref": u.text, "hyp": h.strip(),
                "ref_words": len(ref_w), "errors": edit_distance(ref_w, hyp_w),
            })
    return rows


def summarize(test_sets: dict[str, list[dict]], test_accent: str | None) -> dict:
    out: dict = {"sets": {}}
    for name, rows in test_sets.items():
        if not rows:
            continue
        lo, hi = speaker_bootstrap(rows)
        out["sets"][name] = {"wer": wer(rows), "ci95": [lo, hi], "n_utts": len(rows),
                             "n_speakers": len({r["speaker"] for r in rows})}

    # Fairness metrics on speakers never seen in training: the held-out speaker of each
    # training accent plus every speaker of the held-out accent.
    unseen = test_sets.get("test_unseen_spk", []) + test_sets.get("test_unseen_acc", [])
    per_accent, per_speaker = {}, {}
    for acc in ACCENTS:
        rows = [r for r in unseen if r["accent"] == acc]
        if rows:
            lo, hi = speaker_bootstrap(rows)
            per_accent[acc] = {"wer": wer(rows), "ci95": [lo, hi],
                               "speakers": sorted({r["speaker"] for r in rows}),
                               "held_out_accent": acc == test_accent}
    for spk in sorted({r["speaker"] for r in unseen}):
        per_speaker[spk] = wer([r for r in unseen if r["speaker"] == spk])
    out["unseen_speakers"] = {
        "per_accent": per_accent,
        "per_speaker": per_speaker,
        "average_wer": wer(unseen) if unseen else None,
    }
    if per_accent:
        wers = {a: v["wer"] for a, v in per_accent.items()}
        worst = max(wers, key=wers.get)
        out["unseen_speakers"].update({
            "worst_group": worst,
            "worst_group_wer": wers[worst],
            "wer_gap": max(wers.values()) - min(wers.values()),
        })
    if test_accent is not None and test_sets.get("test_unseen_acc"):
        out["held_out_accent_wer"] = wer(test_sets["test_unseen_acc"])
    if test_sets.get("suitcase"):
        rows = test_sets["suitcase"]
        out["suitcase"] = {
            "per_accent": {a: wer([r for r in rows if r["accent"] == a])
                           for a in ACCENTS if any(r["accent"] == a for r in rows)},
            "seen_speakers": wer([r for r in rows if r["seen_speaker"]]) if any(r["seen_speaker"] for r in rows) else None,
            "unseen_speakers": wer([r for r in rows if not r["seen_speaker"]]) if any(not r["seen_speaker"] for r in rows) else None,
        }
    return out


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="L2-ARCTIC root")
    p.add_argument("--out", default=None)
    p.add_argument("--cache-dir", default=None, help="cache 16 kHz audio here (not needed for l2arctic16k)")
    p.add_argument("--test-accent", default=None, choices=list(SPEAKERS))
    p.add_argument("--model", default="openai/whisper-base")
    p.add_argument("--objective", default="erm", choices=["erm", "group_dro", "adversarial", "pair"])
    p.add_argument("--placement", default="enc_final", choices=["enc_final", "enc_mid", "decoder"])
    p.add_argument("--distance", default="infonce", choices=["infonce", "infonce_hard", "cosine", "mse"])
    p.add_argument("--lam", type=float, default=0.1)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--dro-step-size", type=float, default=0.01)
    p.add_argument("--adv-weight", type=float, default=0.1)
    p.add_argument("--mode", default="cross", choices=["cross", "same"], help="pair sampling")
    p.add_argument("--epochs", type=int, default=3, help="0 = zero-shot evaluation only")
    p.add_argument("--pairs-per-batch", type=int, default=8, help="clips per step = 2x this")
    p.add_argument("--pairs-per-epoch", type=int, default=None,
                   help="fix the training budget (default: half the training utterances)")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--head-lr", type=float, default=1e-3, help="adversary head learning rate")
    p.add_argument("--warmup-frac", type=float, default=0.1)
    p.add_argument("--n-train-accents", type=int, default=None, help="claim 3: train on this many accents")
    p.add_argument("--n-train-speakers", type=int, default=None, help="claim 3: total training speakers")
    p.add_argument("--subset-seed", type=int, default=0, help="claim 3: which accents/speakers")
    p.add_argument("--native-data", default=None, help="CMU ARCTIC root (cmu_us_*_arctic folders)")
    p.add_argument("--suitcase", action="store_true", help="also test on the suitcase corpus")
    p.add_argument("--librispeech", default=None, help="LibriSpeech test-clean dir (16 kHz WAVs): native-English check")
    p.add_argument("--train-scope", default="full", choices=["full", "encoder", "decoder", "lora"])
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--train-prompts", default="none", choices=["none", "mix"],
                   help="mix: per clip, true-accent prompt 60%%, generic 20%%, none 20%%")
    p.add_argument("--eval-prompts", default="none",
                   help="comma list of none,true,generic,wrong; each is a full test pass")
    p.add_argument("--init-from", default=None, help="start from a run's best.pt (e.g. eval-only)")
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--save-every", type=int, default=500, help="steps between resume checkpoints")
    p.add_argument("--force", action="store_true", help="redo a finished run")
    p.add_argument("--max-steps", type=int, default=None, help="stop early (for smoke tests)")
    p.add_argument("--max-eval-utts", type=int, default=None, help="subsample eval sets (smoke tests)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--crash-at-step", type=int, default=None, help=argparse.SUPPRESS)  # resume tests
    args = p.parse_args()

    if args.out is None:
        tag = args.objective if args.objective != "pair" else f"pair-{args.placement}-{args.distance}-{args.mode}-lam{args.lam}"
        if args.epochs == 0:
            tag = "zeroshot"
        if args.n_train_accents:
            tag += f"-k{args.n_train_accents}"
        args.out = f"runs/{tag}_{args.test_accent or 'all'}_s{args.seed}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "results.json").exists() and not args.force:
        print(f"{out} is finished (results.json exists); skipping. Use --force to redo it.")
        return
    resume_path = out / "last.pt"
    resuming = resume_path.exists() and not args.force
    if resuming and (out / "config.json").exists():
        old = json.loads((out / "config.json").read_text())
        ignore = {"num_workers", "eval_batch_size", "save_every", "force", "cache_dir", "data", "crash_at_step",
                  "eval_prompts", "librispeech",
                  "native_data", "suitcase", "max_eval_utts", "out"}
        diff = {k: (old.get(k), v) for k, v in vars(args).items() if k not in ignore and old.get(k) != v}
        if diff:
            raise SystemExit(f"{out}/last.pt was made with different settings {diff}; "
                             f"use a new --out or --force to start over")
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        amp_dtype = None
    print(f"device={device} amp={amp_dtype} out={out}")

    # Data
    utts = scan(args.data)
    split = make_split(utts, test_accent=args.test_accent, seed=args.seed,
                       n_train_accents=args.n_train_accents, n_train_speakers=args.n_train_speakers,
                       subset_seed=args.subset_seed)
    print(split.summary())
    processor = load_processor(args.model)
    normalizer = EnglishTextNormalizer(processor.tokenizer.english_spelling_normalizer)

    def maybe_sub(rows):
        if args.max_eval_utts and len(rows) > args.max_eval_utts:
            return random.Random(0).sample(rows, args.max_eval_utts)
        return rows

    def evaluate(rows):
        return predict(model, maybe_sub(rows), processor, normalizer, device,
                       args.eval_batch_size, args.cache_dir, args.num_workers, amp_dtype)

    # Model
    cfg = Config(model_name=args.model, objective=args.objective, placement=args.placement,
                 distance=args.distance, lam=args.lam, temperature=args.temperature,
                 dro_step_size=args.dro_step_size, adv_weight=args.adv_weight,
                 train_scope=args.train_scope, lora_rank=args.lora_rank,
                 lora_alpha=2.0 * args.lora_rank)
    model = PairWhisper(cfg).to(device)
    n_train = sum(p_.numel() for p_ in model.parameters() if p_.requires_grad)
    print(f"train scope {args.train_scope}: {n_train / 1e6:.2f}M trainable parameters")
    if args.init_from:
        sd = torch.load(Path(args.init_from) / "best.pt", map_location=device)
        sd = {k: v for k, v in sd.items() if k.startswith("whisper.")}
        missing, _ = model.load_state_dict(sd, strict=False)
        assert not [k for k in missing if k.startswith("whisper.")], "init-from checkpoint incomplete"
        print(f"initialized from {args.init_from}")

    def train_prompt(u):
        """Fixed per clip: true accent 60%, generic 20%, none 20%."""
        r = zlib.crc32(f"{u.speaker}/{u.sent_id}/{args.seed}".encode()) % 10
        return accent_prompt("true" if r < 6 else "generic" if r < 8 else "none", u.accent)

    prompt_fn = train_prompt if args.train_prompts == "mix" else None

    log = open(out / "log.jsonl", "a")
    best_dev = float("inf")
    if args.epochs > 0:
        ds = PairDataset(split.train, mode=args.mode, pairs_per_epoch=args.pairs_per_epoch,
                         seed=args.seed, cache_dir=args.cache_dir)
        batches_per_epoch = len(ds) // args.pairs_per_batch
        steps_per_epoch = batches_per_epoch // args.grad_accum
        total = steps_per_epoch * args.epochs
        if args.max_steps:
            total = min(total, args.max_steps)
        head = [p_ for n, p_ in model.named_parameters() if n.startswith("accent_head") and p_.requires_grad]
        body = [p_ for n, p_ in model.named_parameters() if not n.startswith("accent_head") and p_.requires_grad]
        opt = torch.optim.AdamW([{"params": body, "lr": args.lr},
                                 {"params": head, "lr": args.head_lr}], weight_decay=0.01)
        warm = max(1, int(total * args.warmup_frac))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
        scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16)
        print(f"{len(ds)} pairs/epoch, {steps_per_epoch} steps/epoch, {total} steps total")

        step, start_epoch, start_step_in_epoch = 0, 0, 0
        if resuming:
            ck = torch.load(resume_path, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
            step, start_epoch = ck["step"], ck["epoch"]
            start_step_in_epoch, best_dev = ck["step_in_epoch"], ck["best_dev"]
            print(f"resumed from {resume_path}: epoch {start_epoch}, step {step}")

        def save_resume(epoch, step_in_epoch):
            tmp = out / "last.pt.tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                        "step": step, "epoch": epoch, "step_in_epoch": step_in_epoch,
                        "best_dev": best_dev}, tmp)
            tmp.replace(resume_path)  # atomic: a disconnect mid-save keeps the old file

        t0, clips, steps_this_session = time.time(), 0, 0
        done = args.max_steps is not None and step >= args.max_steps
        for epoch in range(start_epoch, args.epochs):
            if done:
                break
            ds.resample(epoch)
            model.train()
            running, n_logged = defaultdict(float), 0
            skip = start_step_in_epoch if epoch == start_epoch else 0
            step_in_epoch = skip
            loader = pair_loader(ds, processor, args.pairs_per_batch, args.num_workers,
                                 seed=args.seed * 1000 + epoch, start_batch=skip * args.grad_accum,
                                 prompt_fn=prompt_fn)
            if step_in_epoch < steps_per_epoch:
                for i, batch in enumerate(loader):
                    b = to_device(batch, device)
                    with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                        res = model(**b)
                    scaler.scale(res["loss"] / args.grad_accum).backward()
                    clips += b["labels"].size(0)
                    for k, v in res["logs"].items():
                        running[k] += v.item()
                    n_logged += 1
                    if (i + 1) % args.grad_accum:
                        continue
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                    step += 1; step_in_epoch += 1; steps_this_session += 1
                    if step % 50 == 0 or steps_this_session == 1:
                        el = time.time() - t0
                        eta = (total - step) * (el / steps_this_session) / 60
                        msg = {k: round(v / n_logged, 4) for k, v in running.items()}
                        print(f"ep {epoch} step {step}/{total} {msg} | {clips / el:.1f} clips/s | "
                              f"train ETA {eta:.1f} min", flush=True)
                        log.write(json.dumps({"epoch": epoch, "step": step, **msg}) + "\n"); log.flush()
                        running.clear(); n_logged = 0
                    if args.max_steps and step >= args.max_steps:
                        done = True
                        break
                    if step % args.save_every == 0:
                        save_resume(epoch, step_in_epoch)
                    if args.crash_at_step == step:
                        raise SystemExit(f"simulated crash at step {step}")
                    if step_in_epoch >= steps_per_epoch:
                        break

            # Model selection on dev WER (seen speakers, unseen sentences), same rule for all methods.
            dev_wer = wer(evaluate(split.dev))
            print(f"epoch {epoch}: dev WER {dev_wer:.4f}", flush=True)
            log.write(json.dumps({"epoch": epoch, "dev_wer": dev_wer}) + "\n"); log.flush()
            if dev_wer < best_dev:
                best_dev = dev_wer
                torch.save(model.whisper_state_dict(), out / "best.pt")  # LoRA merged in
            save_resume(epoch + 1, 0)

        model.remove_lora()  # best.pt already has the adapters merged in
        model.load_state_dict(torch.load(out / "best.pt", map_location=device), strict=False)

    # Test (the main results always use no prompt; other prompts are extra passes)
    eval_prompts = [k.strip() for k in args.eval_prompts.split(",") if k.strip()]
    if "none" not in eval_prompts:
        eval_prompts = ["none"] + eval_prompts
    test_sets = {}
    for name in ["test_seen_spk", "test_unseen_spk", "test_unseen_acc"]:
        test_sets[name] = evaluate(getattr(split, name))
    prompt_sets: dict[str, dict] = {}
    for kind in eval_prompts:
        if kind == "none":
            continue
        print(f"evaluating with prompt: {kind}", flush=True)
        ps = {}
        # Unseen speakers only (the fairness metrics); seen speakers are skipped to save time.
        for name in ["test_unseen_spk", "test_unseen_acc"]:
            ps[name] = predict(model, maybe_sub(getattr(split, name)), processor, normalizer, device,
                               args.eval_batch_size, args.cache_dir, args.num_workers, amp_dtype, kind)
        if args.suitcase:
            seen = set(split.train_speakers)
            rows = predict(model, maybe_sub(scan_suitcase(args.data)), processor, normalizer, device,
                           args.eval_batch_size, args.cache_dir, args.num_workers, amp_dtype, kind)
            for r in rows:
                r["seen_speaker"] = r["speaker"] in seen
            ps["suitcase"] = rows
        prompt_sets[kind] = ps
    if args.native_data:
        native = [u for u in scan_cmu_arctic(args.native_data) if u.sent_id in split.test_sents]
        print(f"native: {len(native)} utterances (CMU ARCTIC, test sentences)")
        test_sets["native"] = evaluate(native)
    if args.librispeech:
        ls = scan_librispeech(args.librispeech)
        print(f"librispeech: {len(ls)} utterances (native English, test-clean)")
        test_sets["librispeech"] = evaluate(ls)
    if args.suitcase:
        seen = set(split.train_speakers)
        rows = evaluate(scan_suitcase(args.data))
        for r in rows:
            r["seen_speaker"] = r["speaker"] in seen
        test_sets["suitcase"] = rows
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as f:
        for name, rows in test_sets.items():
            for r in rows:
                f.write(json.dumps({"set": name, **r}) + "\n")
        for kind, ps in prompt_sets.items():
            for name, rows in ps.items():
                for r in rows:
                    f.write(json.dumps({"set": f"{name}@{kind}", **r}) + "\n")
    results = summarize(test_sets, args.test_accent)
    if prompt_sets:
        results["by_prompt"] = {"none": summarize({k: v for k, v in test_sets.items() if k != "test_seen_spk"},
                                                  args.test_accent)}
        for kind, ps in prompt_sets.items():
            results["by_prompt"][kind] = summarize(ps, args.test_accent)
    results["best_dev_wer"] = None if best_dev == float("inf") else best_dev
    results["train_speakers"] = split.train_speakers
    results["config"] = {**vars(args), "model_config": asdict(cfg)}
    (out / "results.json").write_text(json.dumps(results, indent=2))
    if resume_path.exists():
        resume_path.unlink()  # ~3x model size; not needed once results exist

    us = results["unseen_speakers"]
    print("\n=== results (unseen speakers) ===")
    for acc, v in us["per_accent"].items():
        tag = "  <- held-out accent" if v["held_out_accent"] else ""
        print(f"  {acc:11s} WER {v['wer']:.4f}  CI [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]{tag}")
    if "worst_group" in us:
        print(f"  average {us['average_wer']:.4f} | worst {us['worst_group']} {us['worst_group_wer']:.4f} "
              f"| gap {us['wer_gap']:.4f}")
    for name, v in results["sets"].items():
        print(f"  {name:16s} WER {v['wer']:.4f}  ({v['n_utts']} utts, {v['n_speakers']} speakers)")


if __name__ == "__main__":
    main()

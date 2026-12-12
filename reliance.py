"""Does the decoder listen, or recall memorized sentences?

Every L2-ARCTIC speaker reads the same prompts, so a fine-tuned decoder can learn to
complete training sentences from the text prefix alone. Decoder-level consistency could
make this worse: ignoring the audio makes the two clips of a pair trivially identical.

This scores the reference transcript under teacher forcing (token cross-entropy and
next-token accuracy) with three kinds of audio:

  real      the actual recording
  shuffled  a recording of a different sentence
  silence   silence of the same length

on two sentence sets:

  train sentences  text the fine-tuned model has seen (memorization possible)
  test sentences   text it has never seen

How to read it:
  * audio reliance = CE(shuffled) - CE(real). Larger means the decoder uses the audio more.
  * memorization   = accuracy(silence, train sentences) - accuracy(silence, test sentences).
    Near 0 for pretrained Whisper; if it grows after fine-tuning, the decoder is
    completing sentences it has memorized rather than listening.
Compare each fine-tuned run against ERM and against pretrained Whisper.

    python reliance.py --data data/l2arctic16k --test-accent korean     # pretrained
    python reliance.py --data data/l2arctic16k --run runs/pair-decoder-cross_korean
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from l2arctic import SPEAKERS, make_split, scan, utt_loader
from speechModel import SAMPLE_RATE, load_processor, load_whisper

N_PREFIX = 3  # <|en|><|transcribe|><|notimestamps|>: trivially predictable, not scored


def shuffled_index(sent_ids: list[str], rng: random.Random) -> list[int]:
    """For each item, the index of an item with a different sentence."""
    n = len(sent_ids)
    out = []
    for i in range(n):
        for _ in range(100):
            j = rng.randrange(n)
            if sent_ids[j] != sent_ids[i]:
                break
        out.append(j)
    return out


@torch.no_grad()
def score(model, utts, processor, device, batch_size, num_workers, seed=0):
    rng = random.Random(seed)
    silence_cache: dict[int, torch.Tensor] = {}
    totals = {k: {"nll": 0.0, "correct": 0, "tokens": 0} for k in ("real", "shuffled", "silence")}
    for batch in utt_loader(utts, processor, batch_size, num_workers):
        meta = batch["meta"]
        labels = batch["labels"].to(device)
        real = batch["input_features"].to(device)
        idx = shuffled_index([u.sent_id for u in meta], rng)
        # Silence of the same length as each clip (log-mel of zeros, padded like real input).
        n_samples = [int(l) for l in batch["enc_lens"] * 2 * 160]
        sil = []
        for n in n_samples:
            if n not in silence_cache:
                silence_cache[n] = processor.feature_extractor(
                    [np.zeros(n, np.float32)], sampling_rate=SAMPLE_RATE, return_tensors="pt"
                ).input_features[0]
            sil.append(silence_cache[n])
        audio = {"real": real, "shuffled": real[idx], "silence": torch.stack(sil).to(device)}

        mask = labels != -100
        mask[:, :N_PREFIX] = False
        for name, feats in audio.items():
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(input_features=feats, labels=labels).logits.float()
            nll = F.cross_entropy(logits.transpose(1, 2), labels.clamp(min=0), reduction="none")
            correct = (logits.argmax(-1) == labels) & mask
            totals[name]["nll"] += float(nll[mask].sum())
            totals[name]["correct"] += int(correct.sum())
            totals[name]["tokens"] += int(mask.sum())
    return {k: {"ce": v["nll"] / max(v["tokens"], 1), "acc": v["correct"] / max(v["tokens"], 1)}
            for k, v in totals.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--run", default=None, help="train.py output dir; omit for pretrained Whisper")
    p.add_argument("--test-accent", default=None, choices=list(SPEAKERS),
                   help="fold, to rebuild the split (read from the run's config if --run is given)")
    p.add_argument("--model", default="openai/whisper-base")
    p.add_argument("--n-utts", type=int, default=500, help="utterances per sentence set")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    if args.run:
        cfg = json.loads((Path(args.run) / "config.json").read_text())
        args.test_accent, args.seed = cfg.get("test_accent"), cfg.get("seed", args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_whisper(args.run, args.model, device)
    processor = load_processor(args.model)
    split = make_split(scan(args.data), test_accent=args.test_accent, seed=args.seed)

    # Same speakers for both sets (training speakers), so only the sentence differs.
    rng = random.Random(0)
    sets = {
        "train_sentences": rng.sample(split.train, min(args.n_utts, len(split.train))),
        "test_sentences": rng.sample(split.test_seen_spk, min(args.n_utts, len(split.test_seen_spk))),
    }
    results = {"run": args.run or "pretrained", "test_accent": args.test_accent}
    for name, utts in sets.items():
        results[name] = score(model, utts, processor, device, args.batch_size, args.num_workers)

    print(f"\n{'':16s} {'real':>14s} {'shuffled':>14s} {'silence':>14s}   (token CE / accuracy)")
    for name in sets:
        r = results[name]
        print(f"{name:16s} " + " ".join(f"{r[k]['ce']:6.3f} / {r[k]['acc']:.3f}" for k in
                                         ("real", "shuffled", "silence")))
    tr, te = results["train_sentences"], results["test_sentences"]
    results["audio_reliance"] = {s: results[s]["shuffled"]["ce"] - results[s]["real"]["ce"] for s in sets}
    results["memorization"] = tr["silence"]["acc"] - te["silence"]["acc"]
    print(f"\naudio reliance (CE shuffled - real): train sents {results['audio_reliance']['train_sentences']:.3f}, "
          f"test sents {results['audio_reliance']['test_sentences']:.3f}")
    print(f"memorization (silence acc, train - test sents): {results['memorization']:+.3f}")

    out = Path(args.out or (Path(args.run) / "reliance.json" if args.run
                            else f"runs/reliance_pretrained_{args.test_accent or 'all'}.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

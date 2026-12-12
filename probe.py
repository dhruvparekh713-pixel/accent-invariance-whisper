"""Accent and speaker probes on the frozen encoder.

For each encoder layer, mean-pool the states over real (unpadded) audio and fit a
linear classifier. Low accent-probe accuracy is direct evidence that accent
information was removed; the speaker probe tells whether a method removes speaker
identity instead of (or as well as) accent.

  accent probe   6-way, speaker-disjoint: 4 folds, each holding out one speaker per
                 accent. Testing on unseen speakers matters: with 4 speakers per accent
                 a probe tested on its training speakers can name the accent by
                 recognizing the voice.
  speaker probe  24-way, sentence-disjoint: train on half the sentences, test on the rest.

Only test sentences are used, so no fine-tuned model has trained on this audio's text.

    python probe.py --data data/l2arctic16k                       # pretrained Whisper
    python probe.py --data data/l2arctic16k --run runs/erm_korean_s0
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from l2arctic import SPEAKERS, make_split, scan, utt_loader
from speechModel import load_processor, load_whisper, masked_mean


@torch.no_grad()
def pooled_features(model, utts, processor, device, batch_size, num_workers):
    """(N, n_layers + 1, D): masked mean of every encoder hidden state."""
    feats = []
    for batch in utt_loader(utts, processor, batch_size, num_workers):
        x = batch["input_features"].to(device)
        lens = batch["enc_lens"].to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            hs = model.model.encoder(x, output_hidden_states=True).hidden_states
        feats.append(torch.stack([masked_mean(h.float(), lens) for h in hs], 1).cpu())
    return torch.cat(feats).numpy()


def fit_score(xtr, ytr, xte, yte) -> float:
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1))
    clf.fit(xtr, ytr)
    return float((clf.predict(xte) == yte).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--run", default=None, help="train.py output dir; omit for pretrained Whisper")
    p.add_argument("--model", default="openai/whisper-base")
    p.add_argument("--n-sents", type=int, default=60, help="test sentences to use (x24 speakers)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0, help="must match the training seed (sentence split)")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_whisper(args.run, args.model, device)
    processor = load_processor(args.model)

    utts = scan(args.data)
    test_sents = sorted(make_split(utts, seed=args.seed).test_sents)
    sents = set(random.Random(0).sample(test_sents, min(args.n_sents, len(test_sents))))
    utts = [u for u in utts if u.sent_id in sents]
    print(f"{len(utts)} utterances ({len(sents)} sentences x {len({u.speaker for u in utts})} speakers)")

    X = pooled_features(model, utts, processor, device, args.batch_size, args.num_workers)
    accent = np.array([u.accent_id for u in utts])
    speakers = sorted({u.speaker for u in utts})
    speaker = np.array([speakers.index(u.speaker) for u in utts])
    spk_rank = {s: i for spks in SPEAKERS.values() for i, s in enumerate(spks)}  # 0..3 within accent
    rank = np.array([spk_rank[u.speaker] for u in utts])
    sent_ids = sorted(sents)
    first_half = np.array([sent_ids.index(u.sent_id) < len(sent_ids) // 2 for u in utts])

    results = {"run": args.run or "pretrained", "n_utts": len(utts),
               "chance": {"accent": 1 / 6, "speaker": 1 / len(speakers)}, "layers": []}
    print(f"\n{'layer':>5s} {'accent (spk-disjoint)':>22s} {'speaker (sent-disjoint)':>24s}")
    for layer in range(X.shape[1]):
        xl = X[:, layer]
        acc = [fit_score(xl[rank != k], accent[rank != k], xl[rank == k], accent[rank == k])
               for k in range(4)]
        spk = fit_score(xl[first_half], speaker[first_half], xl[~first_half], speaker[~first_half])
        results["layers"].append({"layer": layer, "accent_acc": float(np.mean(acc)),
                                  "accent_acc_folds": acc, "speaker_acc": spk})
        name = "emb" if layer == 0 else str(layer)
        print(f"{name:>5s} {np.mean(acc):14.3f} ± {np.std(acc):.3f} {spk:24.3f}")
    print(f"chance: accent {1/6:.3f}, speaker {1/len(speakers):.3f}")

    out = Path(args.out or (Path(args.run) / "probe.json" if args.run else "runs/probe_pretrained.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

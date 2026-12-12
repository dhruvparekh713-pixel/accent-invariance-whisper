### Accented vs general performance (WER %, mean over 3 folds)

| method | folds | held-out accent | unseen speakers | worst group | gap | seen speakers | spontaneous L2 | native (LibriSpeech) | accent probe, final layer | memorization |
|---|---|---|---|---|---|---|---|---|---|---|
| Zero-shot (no fine-tuning) | 3 | 20.96 | 19.42 | 35.02 | 24.16 | 20.66 | 13.04 | 4.96 | - | - |
| Full fine-tune, lr 1e-5 (standard) | 3 | 18.71 | 16.66 | 27.24 | 17.89 | 15.71 | 16.17 | 6.55 | - | - |
| Full fine-tune, lr 3e-6 | 3 | 17.51 | 15.91 | 28.73 | 20.47 | 15.54 | 14.19 | 5.32 | 65.6 | +0.1 |
| Encoder only (decoder frozen) | 3 | 18.63 | 16.37 | 27.83 | 18.57 | 15.20 | 14.31 | 5.60 | 66.6 | -0.5 |
| Decoder only (encoder frozen) | 3 | 19.19 | 17.85 | 31.86 | 22.35 | 18.11 | 16.27 | 5.89 | 61.4 | +1.5 |
| LoRA r=32, lr 1e-4 | 3 | 18.55 | 16.36 | 28.78 | 20.30 | 15.97 | 14.78 | 5.53 | 64.2 | -0.2 |
| LoRA r=32, lr 1e-3 | 3 | 22.34 | 19.48 | 29.06 | 17.40 | 17.46 | 20.66 | 10.43 | 67.9 | +3.2 |

### Paired against the standard recipe (WER points, same speakers; negative = better; better/worse)

| method | held-out accent | unseen speakers (all) | spontaneous L2 | native (LibriSpeech) |
|---|---|---|---|---|
| Zero-shot (no fine-tuning) | +2.26 [+0.88, +3.69], 3/9 | +2.76 [+1.83, +3.82], 3/24 | -3.13 [-4.09, -2.14], 47/14 | -1.60 [-1.87, -1.32], 97/14 |
| Full fine-tune, lr 3e-6 | -1.20 [-1.67, -0.68], 10/2 | -0.75 [-1.19, -0.27], 21/6 | -1.99 [-2.62, -1.31], 48/11 | -1.24 [-1.48, -1.01], 94/13 |
| Encoder only (decoder frozen) | -0.07 [-0.63, +0.55], 7/4 | -0.30 [-0.67, +0.09], 17/9 | -1.86 [-2.54, -1.21], 44/12 | -0.95 [-1.20, -0.71], 87/20 |
| Decoder only (encoder frozen) | +0.49 [-0.30, +1.31], 4/8 | +1.19 [+0.56, +1.90], 5/22 | +0.10 [-0.59, +0.81], 30/30 | -0.66 [-0.88, -0.45], 78/28 |
| LoRA r=32, lr 1e-4 | -0.16 [-0.54, +0.23], 7/5 | -0.30 [-0.65, +0.08], 18/9 | -1.39 [-3.02, +0.82], 45/15 | -1.03 [-1.27, -0.79], 83/21 |
| LoRA r=32, lr 1e-3 | +3.63 [+2.36, +5.25], 0/11 | +2.82 [+2.15, +3.63], 0/26 | +4.49 [+2.24, +7.42], 13/48 | +3.88 [+3.13, +4.82], 4/113 |

### Held-out accent by fold (WER %)

| method | hindi | spanish | vietnamese |
|---|---|---|---|
| Zero-shot (no fine-tuning) | 11.13 | 19.86 | 31.90 |
| Full fine-tune, lr 1e-5 (standard) | 11.09 | 17.90 | 27.13 |
| Full fine-tune, lr 3e-6 | 9.24 | 16.31 | 26.97 |
| Encoder only (decoder frozen) | 10.68 | 17.28 | 27.94 |
| Decoder only (encoder frozen) | 10.25 | 18.16 | 29.16 |
| LoRA r=32, lr 1e-4 | 10.41 | 17.62 | 27.63 |
| LoRA r=32, lr 1e-3 | 15.11 | 22.36 | 29.55 |

### Seed replication (seeds 0,1,2 complete; WER %)

Mean over folds within a seed, then mean ± SD over seeds.

| method | held-out accent | unseen speakers | worst group | gap | spontaneous L2 | native (LibriSpeech) |
|---|---|---|---|---|---|---|
| Full fine-tune, lr 1e-5 (standard) | 18.98 ± 1.82 | 17.52 ± 2.24 | 28.47 ± 3.35 | 19.58 ± 2.39 | 16.34 ± 0.22 | 6.56 ± 0.12 |
| Full fine-tune, lr 3e-6 | 17.44 ± 1.22 | 16.39 ± 1.83 | 28.39 ± 3.00 | 20.70 ± 2.12 | 14.30 ± 0.11 | 5.32 ± 0.02 |
| Encoder only, lr 1e-5 | 18.28 ± 0.95 | 16.73 ± 1.44 | 27.84 ± 2.92 | 19.36 ± 2.36 | 14.50 ± 0.27 | 5.60 ± 0.01 |
| Encoder only, lr 3e-6 | 18.06 ± 1.10 | 16.91 ± 1.51 | 29.25 ± 2.84 | 21.06 ± 2.71 | 14.07 ± 0.25 | 5.11 ± 0.03 |

Per-seed values (mean over folds):

| method | seed | held-out accent | unseen speakers | worst group | gap | spontaneous L2 | native (LibriSpeech) |
|---|---|---|---|---|---|---|---|
| Full fine-tune, lr 1e-5 (standard) | 0 | 18.71 | 16.66 | 27.24 | 17.89 | 16.17 | 6.55 |
| Full fine-tune, lr 1e-5 (standard) | 1 | 20.93 | 20.06 | 32.26 | 22.31 | 16.26 | 6.68 |
| Full fine-tune, lr 1e-5 (standard) | 2 | 17.32 | 15.83 | 25.92 | 18.54 | 16.60 | 6.45 |
| Full fine-tune, lr 3e-6 | 0 | 17.51 | 15.91 | 28.73 | 20.47 | 14.19 | 5.32 |
| Full fine-tune, lr 3e-6 | 1 | 18.62 | 18.41 | 31.20 | 22.93 | 14.30 | 5.31 |
| Full fine-tune, lr 3e-6 | 2 | 16.18 | 14.84 | 25.23 | 18.70 | 14.41 | 5.34 |
| Encoder only, lr 1e-5 | 0 | 18.63 | 16.37 | 27.83 | 18.57 | 14.31 | 5.60 |
| Encoder only, lr 1e-5 | 1 | 19.00 | 18.32 | 30.77 | 22.01 | 14.81 | 5.60 |
| Encoder only, lr 1e-5 | 2 | 17.20 | 15.51 | 24.93 | 17.50 | 14.39 | 5.59 |
| Encoder only, lr 3e-6 | 0 | 18.23 | 16.38 | 29.40 | 20.26 | 14.02 | 5.08 |
| Encoder only, lr 3e-6 | 1 | 19.06 | 18.61 | 32.01 | 24.08 | 13.85 | 5.11 |
| Encoder only, lr 3e-6 | 2 | 16.88 | 15.73 | 26.34 | 18.83 | 14.34 | 5.14 |

**Paired against the standard recipe, all complete seeds pooled** (WER points; negative = better; speakers better/worse)

| method | held-out accent | unseen speakers (all) | spontaneous L2 | native (LibriSpeech) |
|---|---|---|---|---|
| Full fine-tune, lr 3e-6 | -1.56 [-1.98, -1.19], 12/0 | -1.14 [-1.42, -0.84], 38/7 | -2.05 [-2.52, -1.55], 54/11 | -1.24 [-1.41, -1.07], 110/6 |
| Encoder only, lr 1e-5 | -0.72 [-1.25, -0.21], 9/3 | -0.79 [-1.08, -0.51], 37/8 | -1.84 [-2.35, -1.37], 51/10 | -0.96 [-1.16, -0.75], 97/17 |
| Encoder only, lr 3e-6 | -0.94 [-1.46, -0.39], 10/2 | -0.62 [-0.96, -0.27], 30/15 | -2.27 [-2.81, -1.78], 54/11 | -1.45 [-1.70, -1.20], 102/11 |

**Fold × seed cells where the method beats the standard recipe** (out of 9)

| method | held-out accent (lower) | unseen speakers (lower) | worst group (lower) | gap (smaller) | spontaneous L2 (lower) | native (LibriSpeech) (lower) |
|---|---|---|---|---|---|---|
| Full fine-tune, lr 3e-6 | 9/9 | 9/9 | 6/9 | 2/9 | 9/9 | 9/9 |
| Encoder only, lr 1e-5 | 7/9 | 8/9 | 6/9 | 5/9 | 9/9 | 9/9 |
| Encoder only, lr 3e-6 | 8/9 | 6/9 | 2/9 | 2/9 | 9/9 | 9/9 |

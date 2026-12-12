## 1. Three seeds on the main folds (hindi, spanish, vietnamese)

Mean over folds within a seed, then mean ± SD over seeds. Probe = accent-probe accuracy at the middle encoder layer (chance 16.7%).

| method | runs | held-out accent | unseen speakers | worst group | gap | accent probe (mid) |
|---|---|---|---|---|---|---|
| Zero-shot | 9 | 20.59 ± 1.17 | 20.19 ± 1.60 | 34.41 ± 3.62 | 24.60 ± 3.47 | 63.6 |
| ERM | 9 | 18.98 ± 1.82 | 17.51 ± 2.24 | 28.47 ± 3.35 | 19.60 ± 2.37 | 66.3 |
| Group-DRO | 9 | 18.68 ± 1.33 | 17.46 ± 1.97 | 27.28 ± 3.08 | 17.77 ± 2.63 | 64.2 |
| Pair InfoNCE, encoder (original) | 9 | 18.77 ± 1.37 | 17.42 ± 1.97 | 28.16 ± 2.74 | 19.26 ± 1.82 | 66.3 |
| Pair InfoNCE, decoder (original) | 9 | 18.88 ± 1.54 | 17.46 ± 2.08 | 28.10 ± 2.51 | 19.15 ± 1.60 | 66.3 |
| Adversarial (accent labels) | 9 | 20.51 ± 1.92 | 18.71 ± 2.19 | 29.23 ± 3.13 | 18.14 ± 2.76 | 61.5 |
| Pair cosine, λ=10 | 9 | 20.68 ± 1.86 | 18.50 ± 2.35 | 29.05 ± 3.11 | 19.06 ± 1.96 | 52.0 |
| Pair accent-hard InfoNCE, λ=1 | 9 | 23.41 ± 2.07 | 21.70 ± 2.81 | 33.25 ± 4.27 | 20.56 ± 3.22 | 41.4 |

**Paired against ERM within each seed, seeds pooled** (WER points; negative = better than ERM; 95% bootstrap CI over speakers; speakers better/worse; two-sided sign test)

| method | seeds | held-out accent | p | all unseen speakers | p | fold×seed cells worse than ERM (held-out) |
|---|---|---|---|---|---|---|
| Group-DRO | 0,1,2 | -0.31 [-0.78, +0.07], 7/4 | 0.549 | -0.05 [-0.36, +0.27], 21/23 | 0.880 | 3/9 |
| Pair InfoNCE, encoder (original) | 0,1,2 | -0.22 [-0.73, +0.08], 6/5 | 1.000 | -0.09 [-0.33, +0.05], 19/18 | 1.000 | 6/9 |
| Pair InfoNCE, decoder (original) | 0,1,2 | -0.11 [-0.73, +0.34], 5/6 | 1.000 | -0.05 [-0.34, +0.19], 21/22 | 1.000 | 6/9 |
| Adversarial (accent labels) | 0,1,2 | +1.53 [+1.20, +1.89], 0/12 | <0.001 | +1.19 [+0.89, +1.49], 6/39 | <0.001 | 9/9 |
| Pair cosine, λ=10 | 0,1,2 | +1.70 [+1.06, +2.45], 0/12 | <0.001 | +0.99 [+0.60, +1.39], 9/36 | <0.001 | 9/9 |
| Pair accent-hard InfoNCE, λ=1 | 0,1,2 | +4.44 [+3.64, +5.28], 0/12 | <0.001 | +4.20 [+3.68, +4.68], 0/45 | <0.001 | 9/9 |

## 2. Five folds, seed 0 (adds arabic and mandarin)

| method | hindi | spanish | vietnamese | arabic | mandarin | mean | paired vs ERM, held-out (all folds) | p |
|---|---|---|---|---|---|---|---|---|
| Zero-shot | 11.13 | 19.75 | 31.90 | 20.16 | 23.63 | 21.31 | | |
| ERM | 11.09 | 17.90 | 27.13 | 17.72 | 20.91 | 18.95 |  |  |
| Group-DRO | 10.54 | 17.76 | 27.76 | 18.41 | 21.31 | 19.16 | +0.20 [-0.18, +0.64], 9/11 (n=20) | 0.824 |
| Pair InfoNCE, encoder (original) | 11.14 | 17.90 | 27.21 | 17.99 | 20.89 | 19.03 | +0.08 [-0.08, +0.23], 7/10 (n=20) | 0.629 |
| Pair InfoNCE, decoder (original) | 10.78 | 17.92 | 27.21 | 17.39 | 20.81 | 18.82 | -0.13 [-0.37, +0.13], 13/6 (n=20) | 0.167 |
| Adversarial (accent labels) | 12.36 | 19.47 | 29.58 | 18.46 | 21.94 | 20.36 | +1.42 [+0.93, +1.94], 1/19 (n=20) | <0.001 |
| Pair cosine, λ=10 | 13.99 | 19.03 | 28.73 | 18.77 | 21.44 | 20.39 | +1.45 [+0.89, +2.00], 2/18 (n=20) | <0.001 |
| Pair accent-hard InfoNCE, λ=1 | 15.52 | 20.91 | 30.89 | 21.72 | 25.43 | 22.90 | +3.95 [+3.29, +4.63], 0/20 (n=20) | <0.001 |

## 3. whisper-small (244M parameters; seed 0, main folds)

| method | folds | held-out accent | unseen speakers | worst group | gap | spontaneous L2 | native (LibriSpeech) | accent probe (mid) | paired vs ERM, held-out | p | paired vs ERM, all unseen | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Zero-shot | 3 | 14.83 | 13.89 | 26.50 | 19.43 | 11.55 | 3.54 | 67.4 | +0.82 [+0.18, +1.63], 1/10 | 0.012 | +1.38 [+0.86, +1.97], 1/25 | <0.001 |
| ERM | 3 | 14.02 | 12.51 | 22.36 | 16.34 | 14.65 | 4.56 | 67.2 |  |  |  |  |
| Adversarial (accent labels) | 3 | 15.28 | 14.15 | 24.18 | 15.70 | 15.42 | 5.19 | 69.2 | +1.26 [+0.66, +1.95], 0/12 | <0.001 | +1.64 [+1.16, +2.25], 0/27 | <0.001 |
| Pair cosine, λ=10 | 3 | 15.21 | 13.47 | 22.56 | 15.37 | 14.94 | 5.04 | 52.0 | +1.20 [+0.51, +1.90], 3/9 | 0.146 | +0.96 [+0.61, +1.32], 3/22 | <0.001 |
| Pair accent-hard InfoNCE, λ=1 | 3 | 16.00 | 14.50 | 23.64 | 14.53 | 16.20 | 5.21 | 41.0 | +1.99 [+1.24, +2.90], 0/12 | <0.001 | +1.99 [+1.44, +2.64], 0/27 | <0.001 |

**whisper-small, seeds 0,1 pooled: Pair accent-hard InfoNCE, λ=1 vs ERM** — held-out 17.10 vs 14.88; paired held-out +2.23 [+1.44, +3.02], 1/11 (p=0.006); all unseen +2.25 [+1.79, +2.78], 1/37 (p=<0.001); fold×seed cells worse: 6/6

Runs that cut the targeted-layer probe by >10 points: 45; worse than ERM on unseen speakers: 45, on held-out accent: 45 (smallest unseen increase +0.40). Other runs: 33, mean Δunseen -0.05, Δprobe range [-3.9, 0.6].

## 4. Dose-response: accent information removed vs WER change (one point per run, vs ERM of the same fold and seed)

| model | runs | Spearman ρ (Δprobe, Δheld-out WER) | Spearman ρ (Δprobe, Δunseen WER) |
|---|---|---|---|
| base | 66 | -0.78 (p=<0.001) | -0.82 (p=<0.001) |
| small | 12 | -0.34 (p=0.286) | -0.60 (p=0.039) |
| all | 78 | -0.79 (p=<0.001) | -0.84 (p=<0.001) |

Negative ρ = the more accent information a method removed (more negative Δprobe), the more WER rose.

Figure: results/fig_probe_vs_wer.png

# Counterfactual disagreement (does the transcript change with the accent?)

Word edit distance between two speakers' transcripts of the same test sentence, per reference word (%). held = held-out-accent speaker vs speaker of another accent; cross = all different-accent pairs; same = same-accent pairs (different speaker); identical = % of held pairs with the same transcript.


## whisper-base, 3 seeds x 3 folds

| method | held | cross | same | cross - same | identical % | Δheld vs ERM [95% CI], cells worse | Δcross | Δsame | Δ(cross - same) |
|---|---|---|---|---|---|---|---|---|---|
| Zero-shot | 31.36 | 30.97 | 28.88 | 2.09 | 17.2 | +4.82 [+4.09, +5.62], 9/9 | +6.41 [+5.44, +7.43] | +5.86 [+4.96, +6.72] | +0.55 [-0.10, +1.27] |
| ERM | 26.53 | 24.56 | 23.02 | 1.54 | 22.5 | - | - | - | - |
| Group-DRO | 26.48 | 24.97 | 23.59 | 1.38 | 22.0 | -0.05 [-0.48, +0.32], 5/9 | +0.41 [+0.07, +0.79] | +0.58 [+0.21, +0.97] | -0.16 [-0.50, +0.15] |
| Pair InfoNCE, encoder (original) | 26.33 | 24.53 | 22.99 | 1.53 | 22.7 | -0.20 [-0.63, +0.06], 7/9 | -0.03 [-0.15, +0.06] | -0.02 [-0.12, +0.09] | -0.01 [-0.10, +0.05] |
| Pair InfoNCE, decoder (original) | 26.07 | 24.14 | 22.65 | 1.49 | 22.3 | -0.46 [-0.90, -0.11], 1/9 | -0.42 [-0.64, -0.21] | -0.37 [-0.59, -0.13] | -0.05 [-0.23, +0.10] |
| Adversarial (accent labels) | 28.29 | 26.14 | 24.76 | 1.38 | 21.1 | +1.76 [+1.47, +2.08], 9/9 | +1.59 [+1.31, +1.88] | +1.74 [+1.44, +2.05] | -0.16 [-0.37, +0.04] |
| Pair cosine, λ=10 | 27.90 | 25.42 | 23.88 | 1.54 | 21.2 | +1.36 [+0.98, +1.75], 9/9 | +0.86 [+0.65, +1.07] | +0.86 [+0.66, +1.07] | -0.00 [-0.16, +0.16] |
| Pair accent-hard InfoNCE, λ=1 | 32.75 | 30.77 | 29.17 | 1.60 | 17.1 | +6.22 [+5.57, +6.83], 9/9 | +6.21 [+5.63, +6.75] | +6.15 [+5.66, +6.67] | +0.05 [-0.29, +0.37] |

## whisper-base, seed 0, 5 folds

| method | held | cross | same | cross - same | identical % | Δheld vs ERM [95% CI], cells worse | Δcross | Δsame | Δ(cross - same) |
|---|---|---|---|---|---|---|---|---|---|
| Zero-shot | 31.90 | 31.23 | 29.18 | 2.05 | 17.4 | +5.55 [+4.48, +6.78], 5/5 | +6.95 [+5.70, +8.32] | +6.45 [+5.36, +7.46] | +0.50 [-0.41, +1.52] |
| ERM | 26.34 | 24.28 | 22.73 | 1.56 | 23.3 | - | - | - | - |
| Group-DRO | 26.65 | 24.84 | 23.42 | 1.42 | 22.3 | +0.31 [-0.03, +0.68], 4/5 | +0.55 [+0.21, +0.93] | +0.69 [+0.28, +1.09] | -0.14 [-0.44, +0.17] |
| Pair InfoNCE, encoder (original) | 26.45 | 24.43 | 22.85 | 1.57 | 23.2 | +0.11 [-0.02, +0.23], 5/5 | +0.14 [+0.06, +0.22] | +0.12 [+0.06, +0.19] | +0.02 [-0.03, +0.08] |
| Pair InfoNCE, decoder (original) | 25.89 | 23.96 | 22.39 | 1.56 | 23.2 | -0.45 [-0.71, -0.20], 0/5 | -0.33 [-0.52, -0.12] | -0.34 [-0.56, -0.10] | +0.01 [-0.18, +0.22] |
| Adversarial (accent labels) | 28.26 | 26.19 | 24.79 | 1.40 | 21.8 | +1.92 [+1.50, +2.38], 5/5 | +1.91 [+1.60, +2.23] | +2.06 [+1.74, +2.38] | -0.15 [-0.40, +0.09] |
| Pair cosine, λ=10 | 27.66 | 25.31 | 23.74 | 1.57 | 22.3 | +1.32 [+0.94, +1.68], 5/5 | +1.02 [+0.82, +1.23] | +1.01 [+0.84, +1.20] | +0.02 [-0.14, +0.17] |
| Pair accent-hard InfoNCE, λ=1 | 31.91 | 29.88 | 28.31 | 1.58 | 18.1 | +5.57 [+4.84, +6.26], 5/5 | +5.60 [+4.94, +6.21] | +5.58 [+5.13, +6.09] | +0.02 [-0.39, +0.37] |

## whisper-base, seed 0, 3 folds (same-accent control)

| method | held | cross | same | cross - same | identical % | Δheld vs ERM [95% CI], cells worse | Δcross | Δsame | Δ(cross - same) |
|---|---|---|---|---|---|---|---|---|---|
| Zero-shot | 31.78 | 31.23 | 29.18 | 2.05 | 17.8 | +5.30 [+4.19, +6.53], 3/3 | +6.77 [+5.58, +8.13] | +6.24 [+5.19, +7.24] | +0.53 [-0.36, +1.52] |
| ERM | 26.49 | 24.46 | 22.94 | 1.52 | 23.3 | - | - | - | - |
| Pair InfoNCE, decoder, same-accent pairs | 25.89 | 23.84 | 22.26 | 1.58 | 23.6 | -0.59 [-0.94, -0.30], 0/3 | -0.62 [-0.90, -0.35] | -0.68 [-0.93, -0.43] | +0.06 [-0.18, +0.34] |

## whisper-small, seed 0, 3 folds

| method | held | cross | same | cross - same | identical % | Δheld vs ERM [95% CI], cells worse | Δcross | Δsame | Δ(cross - same) |
|---|---|---|---|---|---|---|---|---|---|
| Zero-shot | 22.70 | 22.35 | 20.72 | 1.62 | 26.9 | +3.20 [+2.31, +4.13], 3/3 | +4.14 [+3.14, +5.22] | +3.86 [+2.98, +4.77] | +0.27 [-0.30, +1.03] |
| ERM | 19.50 | 18.21 | 16.86 | 1.35 | 34.1 | - | - | - | - |
| Adversarial (accent labels) | 21.82 | 20.64 | 19.12 | 1.52 | 31.1 | +2.32 [+1.89, +2.78], 3/3 | +2.43 [+1.97, +2.88] | +2.27 [+1.84, +2.73] | +0.17 [-0.12, +0.44] |
| Pair cosine, λ=10 | 20.70 | 18.93 | 17.58 | 1.35 | 31.8 | +1.20 [+0.73, +1.64], 3/3 | +0.72 [+0.24, +1.13] | +0.72 [+0.35, +1.12] | -0.00 [-0.35, +0.23] |
| Pair accent-hard InfoNCE, λ=1 | 22.59 | 21.33 | 20.17 | 1.17 | 29.6 | +3.09 [+2.59, +3.61], 3/3 | +3.12 [+2.52, +3.69] | +3.31 [+2.78, +3.86] | -0.18 [-0.59, +0.23] |

## whisper-small, seeds 0-1, 3 folds

| method | held | cross | same | cross - same | identical % | Δheld vs ERM [95% CI], cells worse | Δcross | Δsame | Δ(cross - same) |
|---|---|---|---|---|---|---|---|---|---|
| ERM | 20.54 | 18.93 | 17.58 | 1.34 | 32.2 | - | - | - | - |
| Pair accent-hard InfoNCE, λ=1 | 23.66 | 22.06 | 20.84 | 1.22 | 27.6 | +3.11 [+2.54, +3.66], 6/6 | +3.13 [+2.60, +3.67] | +3.26 [+2.77, +3.75] | -0.13 [-0.42, +0.21] |

## Strength of each loss (whisper-base, korean tuning fold, seed 0, 1 run each)

| method | weight | accent probe (target layer) | speaker probe (final) | held-out WER | unseen WER | held disagreement |
|---|---|---|---|---|---|---|
| ERM | - | 66.0 | 77.3 | 12.93 | 14.85 | 22.37 |
| InfoNCE, encoder | 0.1 | 65.6 | 77.7 | 12.88 | 14.78 | 22.29 |
| InfoNCE, encoder | 1 | 43.3 | 66.5 | 18.47 | 20.32 | 31.65 |
| Accent-hard | 0.1 | 64.2 | 76.7 | 12.89 | 14.76 | 22.32 |
| Accent-hard | 1 | 45.3 | 69.1 | 15.66 | 17.96 | 27.50 |
| Cosine | 1 | 63.4 | 74.8 | 12.93 | 14.73 | 22.35 |
| Cosine | 10 | 54.1 | 64.7 | 13.29 | 15.01 | 22.91 |
| Adversarial (final layer; ERM 67.8) | 0.1 | 42.4 | 74.3 | 13.00 | 15.40 | 23.05 |
| Adversarial (final layer; ERM 67.8) | 1 | 46.0 | 80.3 | 14.70 | 17.32 | 26.00 |

Check: recomputed word errors match the saved ones for 489449/489449 utterances (100.00%; spelling map loaded: True).

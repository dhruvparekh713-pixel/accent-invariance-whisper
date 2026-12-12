### Accent diversity at 6 training speakers (27 of 27 runs)

Mean over folds and accent subsets (± SD over the 3 subset means, each averaged over folds).

| training data | runs | held-out accent | unseen speakers | worst group | gap | spontaneous L2 | native (LibriSpeech) |
|---|---|---|---|---|---|---|---|
| Zero-shot | 3 | 20.96 | 19.42 | 35.02 | 24.16 | 13.04 | 4.96 |
| All 15 speakers, 5 accents (encoder only) | 3 | 18.63 | 16.37 | 27.83 | 18.57 | 14.31 | 5.60 |
| 6 speakers, 2 accents | 9 | 18.92 ± 0.28 | 17.04 ± 0.33 | 30.59 ± 2.47 | 21.30 ± 2.35 | 14.61 ± 0.80 | 5.25 ± 0.11 |
| 6 speakers, 3 accents | 9 | 18.79 ± 0.26 | 16.93 ± 0.33 | 31.02 ± 2.22 | 21.92 ± 1.86 | 14.21 ± 0.94 | 5.22 ± 0.09 |
| 6 speakers, 5 accents | 9 | 18.64 ± 0.33 | 16.71 ± 0.20 | 30.14 ± 1.25 | 20.92 ± 1.47 | 13.98 ± 0.15 | 5.29 ± 0.05 |

### Paired by speaker, subsets pooled (WER points; negative = more accents is better; better/worse)

| contrast | held-out accent | unseen speakers (all) | spontaneous L2 | native (LibriSpeech) |
|---|---|---|---|---|
| 3 vs 2 accents | -0.14 [-0.36, +0.08], 7/5 | -0.11 [-0.25, +0.03], 17/10 | -0.40 [-0.68, -0.13], 39/21 | -0.03 [-0.13, +0.06], 50/47 |
| 5 vs 2 accents | -0.28 [-0.60, +0.03], 9/3 | -0.33 [-0.50, -0.16], 21/6 | -0.64 [-0.93, -0.35], 39/18 | +0.03 [-0.05, +0.12], 50/54 |
| 5 vs 3 accents | -0.15 [-0.42, +0.08], 5/6 | -0.22 [-0.40, -0.06], 14/11 | -0.24 [-0.53, +0.09], 34/25 | +0.07 [-0.02, +0.16], 50/51 |

### Held-out accent WER % by fold (mean over subsets)

| training data | hindi | spanish | vietnamese |
|---|---|---|---|
| Zero-shot | 11.13 | 19.86 | 31.90 |
| All 15 speakers, 5 accents (encoder only) | 10.68 | 17.28 | 27.94 |
| 6 speakers, 2 accents | 10.17 | 18.10 | 28.50 |
| 6 speakers, 3 accents | 10.05 | 17.79 | 28.52 |
| 6 speakers, 5 accents | 10.03 | 17.49 | 28.39 |

### Every run: training accents and held-out-accent WER %

| fold | k | subset | training accents | held-out accent | unseen speakers | LibriSpeech |
|---|---|---|---|---|---|---|
| hindi | 2 | 0 | korean, vietnamese | 10.08 | 13.71 | 5.46 |
| hindi | 2 | 1 | arabic, korean | 9.68 | 14.13 | 5.17 |
| hindi | 2 | 2 | mandarin, spanish | 10.75 | 14.16 | 5.17 |
| hindi | 3 | 0 | arabic, korean, vietnamese | 9.58 | 13.25 | 5.22 |
| hindi | 3 | 1 | arabic, korean, spanish | 10.13 | 14.42 | 5.19 |
| hindi | 3 | 2 | arabic, mandarin, spanish | 10.44 | 14.42 | 5.37 |
| hindi | 5 | 0 | arabic, korean, mandarin, spanish, vietnamese | 9.98 | 13.68 | 5.31 |
| hindi | 5 | 1 | arabic, korean, mandarin, spanish, vietnamese | 9.72 | 13.99 | 5.35 |
| hindi | 5 | 2 | arabic, korean, mandarin, spanish, vietnamese | 10.39 | 13.68 | 5.34 |
| spanish | 2 | 0 | hindi, vietnamese | 17.69 | 16.86 | 5.34 |
| spanish | 2 | 1 | arabic, hindi | 18.48 | 17.69 | 5.32 |
| spanish | 2 | 2 | korean, mandarin | 18.13 | 17.39 | 5.14 |
| spanish | 3 | 0 | arabic, hindi, vietnamese | 17.19 | 16.50 | 5.22 |
| spanish | 3 | 1 | arabic, hindi, korean | 18.18 | 17.37 | 5.10 |
| spanish | 3 | 2 | arabic, korean, mandarin | 17.99 | 17.18 | 5.15 |
| spanish | 5 | 0 | arabic, hindi, korean, mandarin, vietnamese | 17.53 | 16.67 | 5.29 |
| spanish | 5 | 1 | arabic, hindi, korean, mandarin, vietnamese | 17.56 | 17.06 | 5.42 |
| spanish | 5 | 2 | arabic, hindi, korean, mandarin, vietnamese | 17.37 | 16.49 | 5.27 |
| vietnamese | 2 | 0 | hindi, spanish | 28.12 | 19.63 | 5.23 |
| vietnamese | 2 | 1 | arabic, hindi | 29.38 | 20.34 | 5.37 |
| vietnamese | 2 | 2 | korean, mandarin | 28.00 | 19.46 | 5.10 |
| vietnamese | 3 | 0 | arabic, hindi, spanish | 28.71 | 19.94 | 5.50 |
| vietnamese | 3 | 1 | arabic, hindi, korean | 28.66 | 19.76 | 5.16 |
| vietnamese | 3 | 2 | arabic, korean, mandarin | 28.19 | 19.54 | 5.07 |
| vietnamese | 5 | 0 | arabic, hindi, korean, mandarin, spanish | 27.46 | 19.13 | 5.21 |
| vietnamese | 5 | 1 | arabic, hindi, korean, mandarin, spanish | 28.57 | 19.59 | 5.26 |
| vietnamese | 5 | 2 | arabic, hindi, korean, mandarin, spanish | 29.16 | 20.09 | 5.15 |

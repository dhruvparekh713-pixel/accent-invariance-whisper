### WER % by model and prompt (pooled over folds)

**held-out accent** (`test_unseen_acc`)

| model | none | true | generic | wrong |
|---|---|---|---|---|
| Zero-shot | 20.94 | 21.50 | 21.98 | 22.41 |
| ERM (no prompt training) | 18.71 | 19.08 | 19.05 | 18.84 |
| ERM + prompt training | 18.45 | 18.44 | 18.55 | 18.40 |

**unseen spk, training accents** (`test_unseen_spk`)

| model | none | true | generic | wrong |
|---|---|---|---|---|
| Zero-shot | 18.21 | 19.78 | 19.54 | 19.59 |
| ERM (no prompt training) | 15.02 | 15.71 | 15.74 | 15.57 |
| ERM + prompt training | 14.83 | 15.02 | 15.13 | 14.97 |

**spontaneous** (`suitcase`)

| model | none | true | generic | wrong |
|---|---|---|---|---|
| Zero-shot | 13.04 | 23.73 | 19.78 | 24.03 |
| ERM (no prompt training) | 16.17 | 15.47 | 15.35 | 15.35 |
| ERM + prompt training | 16.02 | 16.30 | 16.06 | 16.14 |

### Prompt effect within each model: prompt − no prompt (WER points, paired by speaker)

| model | set | prompt | ΔWER | 95% CI | better/worse |
|---|---|---|---|---|---|
| Zero-shot | held-out accent | true | +0.57 | [-0.01, +1.09] | 2/9 (n=12) |
| Zero-shot | held-out accent | generic | +1.04 | [+0.20, +2.23] | 4/8 (n=12) |
| Zero-shot | held-out accent | wrong | +1.47 | [+0.49, +2.92] | 2/10 (n=12) |
| Zero-shot | unseen spk, training accents | true | +1.57 | [+1.37, +1.78] | 0/15 (n=15) |
| Zero-shot | unseen spk, training accents | generic | +1.32 | [+1.06, +1.56] | 0/15 (n=15) |
| Zero-shot | unseen spk, training accents | wrong | +1.38 | [+1.12, +1.60] | 0/15 (n=15) |
| Zero-shot | spontaneous | true | +10.68 | [+8.46, +12.88] | 11/55 (n=66) |
| Zero-shot | spontaneous | generic | +6.73 | [+4.91, +8.72] | 14/52 (n=66) |
| Zero-shot | spontaneous | wrong | +10.99 | [+8.44, +13.39] | 11/48 (n=66) |
| ERM (no prompt training) | held-out accent | true | +0.36 | [+0.05, +0.67] | 4/8 (n=12) |
| ERM (no prompt training) | held-out accent | generic | +0.34 | [+0.01, +0.68] | 2/10 (n=12) |
| ERM (no prompt training) | held-out accent | wrong | +0.13 | [-0.10, +0.38] | 5/7 (n=12) |
| ERM (no prompt training) | unseen spk, training accents | true | +0.69 | [+0.36, +1.03] | 4/11 (n=15) |
| ERM (no prompt training) | unseen spk, training accents | generic | +0.72 | [+0.29, +1.14] | 3/12 (n=15) |
| ERM (no prompt training) | unseen spk, training accents | wrong | +0.55 | [+0.15, +0.98] | 4/10 (n=15) |
| ERM (no prompt training) | spontaneous | true | -0.71 | [-1.24, -0.22] | 33/17 (n=66) |
| ERM (no prompt training) | spontaneous | generic | -0.82 | [-1.32, -0.30] | 34/18 (n=66) |
| ERM (no prompt training) | spontaneous | wrong | -0.82 | [-1.35, -0.27] | 36/15 (n=66) |
| ERM + prompt training | held-out accent | true | -0.01 | [-0.25, +0.22] | 6/6 (n=12) |
| ERM + prompt training | held-out accent | generic | +0.10 | [-0.03, +0.23] | 3/7 (n=12) |
| ERM + prompt training | held-out accent | wrong | -0.05 | [-0.25, +0.14] | 6/6 (n=12) |
| ERM + prompt training | unseen spk, training accents | true | +0.19 | [-0.00, +0.42] | 6/9 (n=15) |
| ERM + prompt training | unseen spk, training accents | generic | +0.31 | [+0.05, +0.60] | 6/7 (n=15) |
| ERM + prompt training | unseen spk, training accents | wrong | +0.14 | [-0.08, +0.38] | 6/7 (n=15) |
| ERM + prompt training | spontaneous | true | +0.28 | [-0.15, +0.72] | 18/28 (n=66) |
| ERM + prompt training | spontaneous | generic | +0.04 | [-0.37, +0.47] | 21/24 (n=66) |
| ERM + prompt training | spontaneous | wrong | +0.12 | [-0.31, +0.55] | 21/27 (n=66) |

### Key contrasts (WER points, paired by speaker; negative = first is better)

| contrast | set | ΔWER | 95% CI | better/worse |
|---|---|---|---|---|
| Prompt-trained, true prompt  vs  ERM, no prompt | held-out accent | -0.27 | [-0.65, +0.05] | 7/4 (n=12) |
| Prompt-trained, true prompt  vs  ERM, no prompt | unseen spk, training accents | +0.00 | [-0.22, +0.25] | 9/6 (n=15) |
| Prompt-trained, true prompt  vs  ERM, no prompt | spontaneous | +0.12 | [-0.27, +0.49] | 18/23 (n=66) |
| Prompt-trained, no prompt    vs  ERM, no prompt | held-out accent | -0.27 | [-0.52, -0.06] | 9/2 (n=12) |
| Prompt-trained, no prompt    vs  ERM, no prompt | unseen spk, training accents | -0.19 | [-0.44, +0.05] | 8/5 (n=15) |
| Prompt-trained, no prompt    vs  ERM, no prompt | spontaneous | -0.16 | [-0.57, +0.25] | 23/15 (n=66) |
| Prompt-trained, generic      vs  ERM, no prompt | held-out accent | -0.16 | [-0.51, +0.09] | 4/7 (n=12) |
| Prompt-trained, generic      vs  ERM, no prompt | unseen spk, training accents | +0.11 | [-0.09, +0.33] | 6/8 (n=15) |
| Prompt-trained, generic      vs  ERM, no prompt | spontaneous | -0.11 | [-0.50, +0.27] | 21/20 (n=66) |
| Prompt-trained: true vs wrong prompt | held-out accent | +0.05 | [-0.14, +0.22] | 3/6 (n=12) |
| Prompt-trained: true vs wrong prompt | unseen spk, training accents | +0.05 | [-0.13, +0.26] | 6/7 (n=15) |
| Prompt-trained: true vs wrong prompt | spontaneous | +0.16 | [-0.14, +0.44] | 13/18 (n=66) |

### Held-out accent by fold (WER %)

| model, prompt | hindi | spanish | vietnamese |
|---|---|---|---|
| Zero-shot, none | 11.13 | 19.75 | 31.90 |
| Zero-shot, true | 11.80 | 20.54 | 32.14 |
| Zero-shot, generic | 11.38 | 20.58 | 33.93 |
| Zero-shot, wrong | 11.38 | 20.65 | 35.15 |
| ERM (no prompt training), none | 11.09 | 17.90 | 27.13 |
| ERM (no prompt training), true | 11.30 | 18.07 | 27.83 |
| ERM (no prompt training), generic | 11.44 | 18.02 | 27.68 |
| ERM (no prompt training), wrong | 11.07 | 17.99 | 27.44 |
| ERM + prompt training, none | 10.99 | 17.25 | 27.08 |
| ERM + prompt training, true | 10.95 | 17.23 | 27.11 |
| ERM + prompt training, generic | 10.97 | 17.35 | 27.30 |
| ERM + prompt training, wrong | 11.02 | 17.33 | 26.80 |

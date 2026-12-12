## 1. Main results (WER %, mean over folds and seeds; probe = accuracy, chance 16.7%)

| condition | folds | seeds | held-out acc | unseen avg | worst grp | gap | seen spk | native | suitcase | probe final | reliance | memoriz. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| zeroshot | 3 | 1 | 20.93 | 19.44 | 34.99 | 24.14 | 20.64 | - | 13.13 | 61.44 | 4.725 | -1.19 |
| erm/ep1 | 3 | 1 | 18.71 | 16.65 | 27.24 | 17.94 | 15.69 | - | 16.17 | 66.47 | 5.103 | 1.30 |
| adversarial/w0.1/ep1 | 3 | 1 | 20.47 | 18.03 | 28.89 | 17.16 | 17.05 | - | 16.89 | 46.58 | 5.078 | 1.55 |
| group_dro/eta0.1/ep1 | 3 | 1 | 18.69 | 16.62 | 26.63 | 16.55 | 16.38 | - | 16.59 | 64.48 | 5.095 | 0.72 |
| pair/decoder/infonce/cross/lam0.1/ep1 | 3 | 1 | 18.64 | 16.68 | 28.05 | 18.64 | 15.54 | - | 16.90 | 66.66 | 5.297 | 1.49 |
| pair/decoder/infonce/same/lam0.1/ep1 | 3 | 1 | 18.61 | 16.46 | 27.81 | 18.97 | 15.35 | - | 16.91 | 67.88 | 5.260 | 1.18 |
| pair/enc_mid/cosine/cross/lam10/ep1 | 3 | 1 | 20.58 | 17.77 | 28.33 | 18.16 | 16.29 | - | 16.49 | 60.86 | 5.095 | 1.06 |
| pair/enc_mid/infonce/cross/lam0.1/ep1 | 3 | 1 | 18.75 | 16.72 | 27.23 | 17.83 | 15.78 | - | 16.04 | 66.61 | 5.103 | 1.30 |
| pair/enc_mid/infonce_hard/cross/lam1/ep1 | 3 | 1 | 22.44 | 20.17 | 32.34 | 19.77 | 19.55 | - | 21.10 | 54.05 | 4.982 | 1.28 |

## 2. Held-out-accent WER % by fold (mean over seeds)

| condition | hindi | spanish | vietnamese | mean |
|---|---|---|---|---|
| zeroshot | 11.13 | 19.75 | 31.90 | 20.93 |
| erm/ep1 | 11.09 | 17.90 | 27.13 | 18.71 |
| adversarial/w0.1/ep1 | 12.36 | 19.47 | 29.58 | 20.47 |
| group_dro/eta0.1/ep1 | 10.54 | 17.76 | 27.76 | 18.69 |
| pair/decoder/infonce/cross/lam0.1/ep1 | 10.78 | 17.92 | 27.21 | 18.64 |
| pair/decoder/infonce/same/lam0.1/ep1 | 10.97 | 17.40 | 27.46 | 18.61 |
| pair/enc_mid/cosine/cross/lam10/ep1 | 13.99 | 19.03 | 28.73 | 20.58 |
| pair/enc_mid/infonce/cross/lam0.1/ep1 | 11.14 | 17.90 | 27.21 | 18.75 |
| pair/enc_mid/infonce_hard/cross/lam1/ep1 | 15.52 | 20.91 | 30.89 | 22.44 |

## 3. Paired vs erm/ep1: held-out-accent speakers (WER points; negative = better)

| condition | speakers | ΔWER | 95% CI | better/worse | sign-test p |
|---|---|---|---|---|---|
| zeroshot | 12 | +2.22 | [+0.88, +3.66] | 3/9 | 0.146 |
| adversarial/w0.1/ep1 | 12 | +1.77 | [+1.13, +2.44] | 0/12 | 0.000 |
| group_dro/eta0.1/ep1 | 12 | -0.02 | [-0.41, +0.38] | 7/5 | 0.774 |
| pair/decoder/infonce/cross/lam0.1/ep1 | 12 | -0.07 | [-0.30, +0.18] | 7/4 | 0.549 |
| pair/decoder/infonce/same/lam0.1/ep1 | 12 | -0.09 | [-0.42, +0.21] | 7/5 | 0.774 |
| pair/enc_mid/cosine/cross/lam10/ep1 | 12 | +1.88 | [+1.29, +2.56] | 0/12 | 0.000 |
| pair/enc_mid/infonce/cross/lam0.1/ep1 | 12 | +0.05 | [-0.11, +0.21] | 4/5 | 1.000 |
| pair/enc_mid/infonce_hard/cross/lam1/ep1 | 12 | +3.74 | [+3.12, +4.39] | 0/12 | 0.000 |

## 3. Paired vs erm/ep1: all unseen speakers (WER points; negative = better)

| condition | speakers | ΔWER | 95% CI | better/worse | sign-test p |
|---|---|---|---|---|---|
| zeroshot | 27 | +2.78 | [+1.94, +3.78] | 3/24 | 0.000 |
| adversarial/w0.1/ep1 | 27 | +1.38 | [+0.92, +1.87] | 3/24 | 0.000 |
| group_dro/eta0.1/ep1 | 27 | -0.03 | [-0.34, +0.29] | 14/13 | 1.000 |
| pair/decoder/infonce/cross/lam0.1/ep1 | 27 | +0.02 | [-0.21, +0.31] | 15/10 | 0.424 |
| pair/decoder/infonce/same/lam0.1/ep1 | 27 | -0.19 | [-0.44, +0.06] | 15/11 | 0.557 |
| pair/enc_mid/cosine/cross/lam10/ep1 | 27 | +1.12 | [+0.74, +1.52] | 3/24 | 0.000 |
| pair/enc_mid/infonce/cross/lam0.1/ep1 | 27 | +0.07 | [-0.01, +0.15] | 9/13 | 0.523 |
| pair/enc_mid/infonce_hard/cross/lam1/ep1 | 27 | +3.52 | [+3.07, +4.00] | 0/27 | 0.000 |

Only (fold, speaker) combinations present in both conditions are compared.

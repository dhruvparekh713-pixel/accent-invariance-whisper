# Pair-Level Accent Invariance for Whisper: Experiment Report

*December 7, 2026. Whisper-base and Whisper-small on L2-ARCTIC; about 200 runs on Modal (NVIDIA L4). Check the Modal dashboard for the exact compute spent.*

## 1. Summary

We tested whether teaching Whisper to treat matched recordings (the same sentence read in two different accents) as identical makes it fairer across accents than plain fine-tuning or group-label methods.

**Main findings**

1. **Fine-tuning on accented speech did most of the work.** One epoch of ordinary fine-tuning (ERM) on five accents lowered WER on a sixth, unseen accent by 2.2 points compared with zero-shot Whisper. The gap between the best and worst accent shrank from 24.1 to 17.9 points.
2. **The pair-consistency loss from the original plan had no measurable effect.** This held over 3 seeds and 5 folds (§6.12): ΔWER against ERM was between −0.2 and +0.1, with CIs including zero. A linear probe showed why: the loss never reduced the accent information in the model.
3. **Every method that removed accent information made the model worse.** This holds over 3 seeds, 5 folds and 2 model sizes (§6.12).
   - **Removal runs:** in all 45 runs that cut the accent probe by more than 10 points, WER rose against ERM on both the held-out accent and unseen speakers.
   - **Non-removal runs:** the 33 runs that didn't cut it averaged −0.05 points.

   | Method (whisper-base, 3 seeds) | Accent probe, targeted layer (ERM) | Held-out accent WER vs ERM | Held-out speakers worse |
   |---|---|---|---|
   | Pair loss, cosine, λ 10 | 52% (66%) | +1.70 [+1.06, +2.45] | 12 of 12 |
   | Accent-adversarial | 47% (68%), final layer | +1.53 [+1.20, +1.89] | 12 of 12 |
   | Pair loss, accent-hard InfoNCE, λ 1 | 41% (66%) | +4.44 [+3.64, +5.28] | 12 of 12 |

   On whisper-small, the three methods were worse by +1.2 to +2.0 points on the held-out accent. A second seed confirms this for the strongest method (accent-hard: +2.23, worse in 6 of 6 cells). Where they narrowed the accent gap, they did so by making the *best* accents worse, not by helping the worst (levelling down).

4. **Group-DRO matched ERM on average and modestly improved fairness** (3 seeds, §6.12). It improved the worst group (28.5 → 27.3%) and the gap (19.6 → 17.8 points) in 8 of 9 fold × seed cells. It was the only method to improve fairness without hurting anyone.
5. **Fine-tuning on read speech hurt spontaneous speech** for every method: WER on unscripted L2 speech rose from 13.1% (zero-shot) to 16–21%.
6. **Training longer led to memorization.** With 3 epochs, Whisper memorized the 905 repeated training prompts, and dev WER rose every epoch (18.4 → 19.9 → 20.2%).
7. **Telling Whisper the accent didn't help either** (follow-up, §6.8). A model trained with text prompts such as "Speaker's first language: Mandarin." made the same errors with the true accent, a wrong accent, or no prompt (true vs wrong: +0.05 points). The model ignores the accent's *name*: accent information is already in the audio (the probe reads it at 65%), and the label adds nothing.
8. **How you fine-tune matters, for accented and general speech alike** (follow-ups, §6.9–6.10; replicated over 3 seeds). The standard recipe was full fine-tuning at lr 1e-5. Gentler updates beat it on accented speech *and* lost less on other speech:
   - **Fine-tuning only the encoder:** held-out accent −0.7 points, with the same accent gap. Native English (LibriSpeech) 6.56% → 5.60%; spontaneous speech 16.3% → 14.5%. Zero-shot is 4.96% and 13.0%.
   - **A lower learning rate (3e-6):** the best average, −1.6 points on the held-out accent and better for all 12 held-out speakers, but a slightly wider accent gap.
   - **Encoder only at lr 3e-6:** came closest to zero-shot on native English (5.11%), but widened the gap the most.
9. **More accents help a little, at a fixed number of speakers** (follow-up, §6.11). We trained on 6 speakers drawn from 2, 3 or 5 accents, with the same number of utterances and steps.
   - **5 accents vs 2:** WER on unseen speakers is 0.33 points better [0.16, 0.50] and spontaneous speech 0.64 points better. The held-out accent is 0.28 points better (CI just includes zero). Native English is unchanged.
   - **6 speakers over 5 accents vs all 15 speakers:** matched them on the held-out accent (18.64% vs 18.63%) and kept more general performance.
   - **The worst group is driven by same-accent data:** the worst group is always Vietnamese. WER on an unseen Vietnamese speaker fell with each Vietnamese speaker added to training: 33.9% → 31.0% → 28.4% → 27.8% for 0 → 3. The total number of speakers made no difference.
   - **What matters:** breadth of accents gives a small, general gain; speakers *of the hardest accent* give a large gain for that accent.

**What this means for the research question.** In this setting, accent does not behave like a pure nuisance factor. Removing accent information from Whisper's encoder, whether with group labels or with matched pairs, made recognition worse rather than fairer. The project's original premise was that "accent should never change the output, so the model should ignore it." These results contradict that for Whisper on L2-ARCTIC: the information the model uses to recognize accented speech appears to be partly accent-specific.

The model already extracts that information from the sound itself, so adding the accent as an explicit text label changed nothing. The useful accent information lives in the acoustics, where Whisper finds it on its own. Both removing it and spelling it out are ineffective ways to improve fairness here; **exposure to accented speech during training** is what worked. *How* that exposure is delivered matters for everyone else: adapting only the encoder (how the model hears) keeps the accent gains while limiting the damage to native and spontaneous speech.

---

## 2. Research question and hypotheses

**Question.** Does pair-level information ("these two clips say the same thing") give more fairness than group-level information ("this clip is Mandarin-accented")? And is any effect about accent, or only about speaker?

| Hypothesis | Prediction |
|---|---|
| H1 | Pair consistency beats Group-DRO and adversarial training on held-out-accent WER |
| H2 | Group-DRO wins on worst-group WER; pairs win on held-out accents |
| H3 | Cross-accent pairs beat same-accent pairs (the effect is about accent, not speaker) |
| H4 | Decoder-level consistency beats encoder pooling |

---

## 3. Data: what we actually had

### L2-ARCTIC (main corpus)
| | Planned | Actually received |
|---|---|---|
| Speakers | 24 (4 × 6 accents) | 24: Arabic, Mandarin, Hindi, Korean, Spanish, Vietnamese |
| Utterances | ~26,000 | **26,867** (most speakers ~1,130; SKA 974, EBVS 1,007) |
| Distinct sentences | ~1,130 | **1,132** CMU ARCTIC prompts |
| Audio | | 44.1 kHz WAV; resampled to 16 kHz (7.5 GB → 2.8 GB) |

**Two things we found in the data:**
- **Transcripts.** The per-speaker transcripts have no punctuation, so training labels use the punctuated `PROMPTS` file. Whisper normally outputs punctuated text, so this keeps its output style.
- **Speakers sometimes said something other than the prompt.** In **683 utterances (2.5%)** the speaker said different words ("We will" for "We'll", an added "a"). These keep their own transcript, so labels match the audio, and are left out of pairs, so both clips in a pair always say the same words.

### Splits
Splits are by speaker and by sentence, never by utterance. Each fold holds out one accent: all 4 of its speakers are test-only. One more speaker from each training accent is also held out, and the same speakers are held out in every fold. Sentences: 905 train / 57 dev / 170 test. Test audio never contains a sentence seen in training.

For the Hindi, Spanish and Vietnamese folds: about 13,300 training utterances, 845 dev, and test sets of 2,513 (seen speakers), 850 (unseen speakers) and 680 (held-out accent).

### Other test sets
| Set | Status |
|---|---|
| **Suitcase corpus** (spontaneous L2 speech) | Used. 22 speakers, one ~1-min recording each, cut at pauses into **115 chunks** (4–20 s) using the word-level TextGrids. |
| **CMU ARCTIC native US speakers** ("nothing broke for native speech") | **Not obtained.** festvox.org couldn't be reached from the local machine or from Modal, so the native-speech check is missing from all results. |

---

## 4. Setup

- **Model:** Whisper-base (74M parameters; 6 encoder and 6 decoder layers), fully fine-tuned.
- **Training:** AdamW at learning rate 1e-5, 10% warmup then linear decay, bf16, 8 pairs (16 clips) per step. **1 epoch** (808 steps), with model selection on dev WER.
- **Same batches for every method:** every training condition sees exactly the same batches, so conditions differ only in the loss.
- **Conditions:**

  | Condition | Loss |
  |---|---|
  | ERM | Cross-entropy only |
  | Group-DRO | Upweights the accent with the highest loss (step size 0.1) |
  | Adversarial | Accent classifier on the pooled final encoder layer, with a gradient-reversal layer (weight 0.1) |
  | Pair, `enc_mid` | CE + λ · InfoNCE on the mean-pooled layer-3 encoder states (λ 0.1) |
  | Pair, decoder | CE + λ · InfoNCE on the decoder's cross-attention output at each target token (λ 0.1) |
  | Pair, same-accent | As the decoder variant, but pairs come from the same accent (speaker control for H3) |
  | Pair, cosine λ 10 | Positive-pairs-only cosine distance, layer 3 (added after the diagnostic) |
  | Pair, accent-hard InfoNCE λ 1 | Negatives are other sentences in the *same accent* as the anchor (added after the diagnostic) |

- **Tuning:** each method tried 2 settings on the Korean fold, picked by **dev WER only** (dev = seen speakers, unseen sentences). Korean is therefore excluded from the main results.
- **Main folds:** Hindi, Spanish and Vietnamese. Chosen before training as the easiest, middle and hardest held-out accents by zero-shot WER.
- **Metrics:**
  - WER after Whisper's English text normalizer.
  - Worst-group WER and the WER gap (max − min) over the 6 accents, computed on speakers never seen in training.
  - Held-out-accent WER.
  - **Paired comparison against ERM:** per-speaker WER differences on the same speakers, with a speaker-level bootstrap 95% CI and a sign test.
- **Diagnostics:**
  - **Accent probe:** a linear classifier on each mean-pooled encoder layer. It is tested on speakers it never trained on (4-fold), and chance is 16.7%.
  - **Speaker probe:** tested on sentences it never trained on.
  - **Audio reliance:** the increase in teacher-forced loss when the audio is swapped for a different sentence's audio.
  - **Memorization:** next-token accuracy with silent input, training sentences minus unseen sentences.

---

## 5. What was run

| Stage | Runs | What it established |
|---|---|---|
| Smoke test | 1 | Pipeline works on GPU; 53–56 clips/s on an L4 |
| Stage 1 | 7 | Zero-shot WER on all 6 folds; 3-epoch ERM on Korean |
| Sweep (Korean, 1 epoch) | 9 | Hyperparameters for each method |
| Main grid (3 folds) | 18 | Claims 1 and 2 |
| Diagnostic (Korean) | 4 | Whether a pair loss that removes accent information changes WER |
| Confirmation (3 folds) | 6 | Whether the diagnostic result holds across folds |
| Accent prompts (3 folds) | 9 | Whether telling the model the accent helps (3 prompt-trained runs, 6 evaluation-only) |
| General performance (3 folds) | 21 | Which weights to fine-tune and how hard, scored on accented, spontaneous and native speech (15 trained, 6 evaluation-only) |
| General performance, seed replication (3 folds) | 27 | Seeds 1 and 2 for the standard recipe, lr 3e-6 and encoder-only, plus a combined variant (encoder only at lr 3e-6) at seeds 0–2 |
| Accent diversity (3 folds) | 27 | 6 training speakers over 2, 3 or 5 accents × 3 random accent subsets; encoder-only recipe |
| Robustness: seeds and folds | 58 | Seeds 1–2 for every main method on the 3 main folds, plus all methods on the Arabic and Mandarin folds. Two Mandarin runs were cancelled once by Modal and re-run. |
| Robustness: whisper-small (3 folds) | 21 | Zero-shot, ERM, adversarial, cosine λ 10 and accent-hard λ 1 on whisper-small (244M parameters) at seed 0, plus ERM and accent-hard at seed 1 |

Modal preempted containers twice mid-run; both restarted automatically. In the general-performance stage, five Vietnamese runs were cancelled mid-run (by Modal or the account). They were resumed from their checkpoints and completed. No results were lost.

---

## 6. Results

### 6.1 Zero-shot Whisper-base (all 6 folds)
| Held-out accent | Arabic | Mandarin | Hindi | Korean | Spanish | Vietnamese |
|---|---|---|---|---|---|---|
| WER % | 20.2 | 23.6 | **11.1** | 14.6 | 19.7 | **31.9** |

Vietnamese-accented speech is the hardest accent in every condition. Across all accents, zero-shot worst-group WER is 36.5% and the gap is about 25 points.

### 6.2 Main results (Hindi, Spanish, Vietnamese; mean of 3 folds; WER %)
| Condition | Held-out accent | Unseen avg | Worst group | Gap | Seen speakers | Spontaneous |
|---|---|---|---|---|---|---|
| Zero-shot | 20.93 | 19.44 | 34.99 | 24.14 | 20.64 | **13.13** |
| **ERM** | **18.71** | 16.65 | 27.24 | 17.94 | 15.69 | 16.17 |
| Group-DRO | 18.69 | 16.62 | **26.63** | **16.55** | 16.38 | 16.59 |
| Adversarial | 20.47 | 18.03 | 28.89 | 17.16 | 17.05 | 16.89 |
| Pair, `enc_mid` (InfoNCE) | 18.75 | 16.72 | 27.23 | 17.83 | 15.78 | 16.04 |
| Pair, decoder (InfoNCE) | 18.64 | 16.68 | 28.05 | 18.64 | 15.54 | 16.90 |
| Pair, decoder, same-accent | 18.61 | **16.46** | 27.81 | 18.97 | **15.35** | 16.91 |
| Pair, cosine λ 10 | 20.58 | 17.77 | 28.33 | 18.16 | 16.29 | 16.49 |
| Pair, accent-hard InfoNCE λ 1 | 22.44 | 20.17 | 32.34 | 19.77 | 19.55 | 21.10 |

### 6.3 Held-out-accent WER by fold (%)
| Condition | Hindi | Spanish | Vietnamese |
|---|---|---|---|
| Zero-shot | 11.13 | 19.75 | 31.90 |
| ERM | 11.09 | 17.90 | 27.13 |
| Group-DRO | 10.54 | 17.76 | 27.76 |
| Adversarial | 12.36 | 19.47 | 29.58 |
| Pair, `enc_mid` | 11.14 | 17.90 | 27.21 |
| Pair, decoder | 10.78 | 17.92 | 27.21 |
| Pair, decoder, same-accent | 10.97 | 17.40 | 27.46 |
| Pair, cosine λ 10 | 13.99 | 19.03 | 28.73 |
| Pair, accent-hard λ 1 | 15.52 | 20.91 | 30.89 |

The gain from fine-tuning is largest where zero-shot was worst: Vietnamese improved by 4.8 points, Hindi by essentially none.

### 6.4 Paired comparison against ERM (same speakers; WER points; negative = better)
| Condition | Held-out-accent speakers (n = 12): ΔWER [95% CI], better/worse | All unseen speakers (n = 27): ΔWER [95% CI], better/worse |
|---|---|---|
| Zero-shot | +2.22 [+0.88, +3.66], 3/9 | +2.78 [+1.94, +3.78], 3/24 |
| Group-DRO | −0.02 [−0.41, +0.38], 7/5 | −0.03 [−0.34, +0.29], 14/13 |
| Pair, `enc_mid` | +0.05 [−0.11, +0.21], 4/5 | +0.07 [−0.01, +0.15], 9/13 |
| Pair, decoder | −0.07 [−0.30, +0.18], 7/4 | +0.02 [−0.21, +0.31], 15/10 |
| Pair, decoder, same-accent | −0.09 [−0.42, +0.21], 7/5 | −0.19 [−0.44, +0.06], 15/11 |
| Adversarial | **+1.77 [+1.13, +2.44], 0/12** | **+1.38 [+0.92, +1.87], 3/24** |
| Pair, cosine λ 10 | **+1.88 [+1.29, +2.56], 0/12** | **+1.12 [+0.74, +1.52], 3/24** |
| Pair, accent-hard λ 1 | **+3.74 [+3.12, +4.39], 0/12** | **+3.52 [+3.07, +4.00], 0/27** |

### 6.5 What each method did to the representations (mean of 3 folds)
| Condition | Accent probe, layer 3 | Accent probe, final layer | Speaker probe, final layer | Held-out ΔWER vs ERM |
|---|---|---|---|---|
| Zero-shot | 63.6% | 61.4% | 74.6% | +2.22 |
| ERM | 65.4% | 66.5% | 76.8% | – |
| Group-DRO | 64.0% | 64.5% | 75.9% | −0.02 |
| Pair, `enc_mid` (InfoNCE) | 65.5% | 66.6% | 76.9% | +0.05 |
| Pair, decoder | 65.3% | 66.7% | 73.9% | −0.07 |
| Pair, decoder, same-accent | 66.3% | 67.9% | 75.3% | −0.09 |
| Adversarial | 58.6% | 46.6% | 72.9% | +1.77 |
| Pair, cosine λ 10 | 50.6% | 60.9% | 60.2% | +1.88 |
| Pair, accent-hard λ 1 | **43.3%** | 54.0% | 68.5% | **+3.74** |

Chance is 16.7% for accent and 4.2% for speaker. The original pair losses leave the encoder's accent information exactly where ERM leaves it. Every method that lowers it also raises WER.

### 6.6 Hyperparameter sweep (Korean fold, 1 epoch; dev WER %)
| Method | Setting → dev WER |
|---|---|
| ERM | 17.14 |
| Pair, decoder | λ 0.1 → **16.07**; λ 1 → 17.50 |
| Pair, `enc_mid` | λ 0.1 → 17.07; λ 1 → 22.57 |
| Group-DRO | η 0.01 → 16.96; η 0.1 → 16.88 |
| Adversarial | w 0.1 → 18.07; w 1 → 19.97 |
| *Diagnostic:* accent-hard InfoNCE | λ 0.1 → 17.23; λ 1 → 20.59 |
| *Diagnostic:* cosine | λ 1 → 16.93; λ 10 → 17.29 |

On the tuning fold, pair-decoder λ 0.1 looked 1 point better than ERM. That advantage did not hold up on the three main folds (§6.4).

### 6.7 Epochs and memorization (Korean fold, ERM)
| Training | Dev WER per epoch | Held-out Korean | Final training loss | Memorization |
|---|---|---|---|---|
| Zero-shot | – | 14.56 | – | −1.0 |
| 1 epoch | 17.14 | **12.93** | 0.11 | +2.0 |
| 3 epochs | 18.42 → 19.87 → 20.16 | 14.71 | 0.016 | +2.9 |

All runs kept high audio reliance (CE rises by 4.7–5.3 when the audio is swapped). The decoder is still listening; the memorization effect is real but small at 1 epoch.

### 6.8 Follow-up: accent-aware prompting (Hindi, Spanish, Vietnamese)

**Design.**
- **Prompt training:** ERM was retrained with a Whisper text prompt per clip: the true accent ("Speaker's first language: Mandarin.") 60% of the time, a generic prompt ("Speaker is a non-native English speaker.") 20%, and no prompt 20%. Same data, batches and budget as ERM (1 epoch).
- **Test prompts:** every model was tested with four prompts: none, true accent, generic, and wrong accent (a different accent's name). For the held-out accent, "true" names an accent the model never saw in training.
- **References:** the original ERM model and zero-shot Whisper were also tested with the same four prompts, evaluation only.

**WER % (pooled over the 3 folds)**

| Model | Held-out accent: none / true / generic / wrong | Unseen speakers, training accents: none / true / generic / wrong | Spontaneous: none / true / generic / wrong |
|---|---|---|---|
| Zero-shot | 20.94 / 21.50 / 21.98 / 22.41 | 18.21 / 19.78 / 19.54 / 19.59 | 13.04 / 23.73 / 19.78 / 24.03 |
| ERM (no prompt training) | 18.71 / 19.08 / 19.05 / 18.84 | 15.02 / 15.71 / 15.74 / 15.57 | 16.17 / 15.47 / 15.35 / 15.35 |
| ERM + prompt training | 18.45 / 18.44 / 18.55 / 18.40 | 14.83 / 15.02 / 15.13 / 14.97 | 16.02 / 16.30 / 16.06 / 16.14 |

**Key paired contrasts** (WER points, same speakers; negative = first is better)

| Contrast | Held-out accent (n = 12) | Unseen speakers (n = 15) | Spontaneous (n = 66) |
|---|---|---|---|
| Prompt-trained: true vs **wrong** accent | +0.05 [−0.14, +0.22] | +0.05 [−0.13, +0.26] | +0.16 [−0.14, +0.44] |
| Prompt-trained + true prompt vs ERM, no prompt | −0.27 [−0.65, +0.05] | +0.00 [−0.22, +0.25] | +0.12 [−0.27, +0.49] |
| Prompt-trained, **no** prompt vs ERM, no prompt | −0.27 [−0.52, −0.06], 9/2 | −0.19 [−0.44, +0.05] | −0.16 [−0.57, +0.25] |

**What it shows**
1. **The model ignores what the prompt says.** After prompt training, the true accent and a wrong accent give the same WER on every test set. The accent's name carries no usable information for the model.
2. **For untrained models, having a prompt matters, but its content doesn't.** For zero-shot Whisper, any prompt hurts. On spontaneous speech the damage is large (13.0% → 20–24%), and true and wrong accents hurt equally. For ERM, any prompt slightly hurts read speech and slightly helps spontaneous speech, again with true ≈ generic ≈ wrong.
3. **Prompt training gave a small gain even with no prompt at test time** (−0.27 points on the held-out accent, 9 of 12 speakers better). The likely cause is that varying the decoder's context acts as a mild regularizer, not that the model uses the accent. It's small and from one seed.

**Interpretation.** These results fit with §6.5. The encoder already carries accent information (65% probe accuracy), so a text label repeats what the model hears. Accent information *in the audio* matters (removing it hurts), but *naming* the accent adds nothing.

### 6.9 Follow-up: keeping general performance (Hindi, Spanish, Vietnamese)

**Question.** Fine-tuning on accented read speech improves accented WER but hurts spontaneous speech (§6.2). Does it also hurt native English, and can a different way of fine-tuning keep the accent gains without that cost?

**Design.**
- **Variants:** all are 1-epoch ERM with the same data and batches, differing only in which weights train and how fast:
  - full model, lr 1e-5 (the standard recipe used everywhere above);
  - full model, lr 3e-6;
  - encoder only, with the decoder, including the output layer, frozen;
  - decoder only, with the encoder frozen;
  - LoRA (rank 32 adapters on the attention query and value projections; 1.2M trainable parameters) at lr 1e-4 and 1e-3.
- **New test set:** a fixed 500-utterance subset of **LibriSpeech test-clean** (native English audiobooks), downloaded on Modal. It replaces the CMU ARCTIC set that could not be downloaded.
- **References:** zero-shot Whisper and the existing standard-recipe models were scored on it, evaluation only.
- **Untuned settings:** each variant used one fixed learning rate (none was tuned). This stage used one seed; the main variants were re-run with two more seeds in §6.10.

**WER % (mean over 3 folds)**

| Method | Held-out accent | Unseen speakers | Worst group | Gap | Spontaneous L2 | Native (LibriSpeech) |
|---|---|---|---|---|---|---|
| Zero-shot | 20.96 | 19.42 | 35.02 | 24.16 | **13.04** | **4.96** |
| Full, lr 1e-5 (standard) | 18.71 | 16.66 | **27.24** | **17.89** | 16.17 | 6.55 |
| **Full, lr 3e-6** | **17.51** | **15.91** | 28.73 | 20.47 | 14.19 | 5.32 |
| **Encoder only** | 18.63 | 16.37 | 27.83 | 18.57 | 14.31 | 5.60 |
| Decoder only | 19.19 | 17.85 | 31.86 | 22.35 | 16.27 | 5.89 |
| LoRA, lr 1e-4 | 18.55 | 16.36 | 28.78 | 20.30 | 14.78 | 5.53 |
| LoRA, lr 1e-3 | 22.34 | 19.48 | 29.06 | 17.40 | 20.66 | 10.43 |

**Paired against the standard recipe** (WER points, same speakers; negative = better; speakers better/worse)

| Method | Held-out accent (n = 12) | All unseen speakers (n = 27) | Spontaneous L2 | Native (LibriSpeech) |
|---|---|---|---|---|
| Full, lr 3e-6 | **−1.20** [−1.67, −0.68], 10/2 | **−0.75** [−1.19, −0.27], 21/6 | **−1.99** [−2.62, −1.31] | **−1.24** [−1.48, −1.01] |
| Encoder only | −0.07 [−0.63, +0.55], 7/4 | −0.30 [−0.67, +0.09], 17/9 | **−1.86** [−2.54, −1.21] | **−0.95** [−1.20, −0.71] |
| LoRA, lr 1e-4 | −0.16 [−0.54, +0.23], 7/5 | −0.30 [−0.65, +0.08], 18/9 | −1.39 [−3.02, +0.82] | **−1.03** [−1.27, −0.79] |
| Decoder only | +0.49 [−0.30, +1.31], 4/8 | **+1.19** [+0.56, +1.90], 5/22 | +0.10 [−0.59, +0.81] | −0.66 [−0.88, −0.45] |
| LoRA, lr 1e-3 | **+3.63** [+2.36, +5.25], 0/11 | **+2.82** [+2.15, +3.63], 0/26 | **+4.49** [+2.24, +7.42] | **+3.88** [+3.13, +4.82] |

**What it shows**
1. **The standard recipe does hurt native English.** LibriSpeech WER rose from 4.96% to 6.55%, worse than zero-shot in 97 of 120 speaker-by-fold comparisons (40 LibriSpeech speakers × 3 folds; 14 better). Together with the spontaneous-speech result (13.0% → 16.2%), accented fine-tuning carries a real cost for other speech.
2. **Encoder-only fine-tuning keeps the accent and fairness gains and halves the cost.**
   - Held-out-accent WER, worst group and gap are statistically the same as the standard recipe. With 3 seeds (§6.10), encoder-only is in fact better on held-out accents.
   - Spontaneous speech is 1.9 points better and native English 1.0 point better.
   - Memorization drops to zero (−0.5, vs +1.3 for the standard-recipe runs of §6.2), because a frozen decoder can't memorize the repeated prompts.
3. **A gentler learning rate is best on average but less fair.** At lr 3e-6, every average and general measure is the best of all variants. But the worst group (28.7 vs 27.2) and the gap (20.5 vs 17.9) are worse. Less adaptation helps the easier accents and gives the hardest one (Vietnamese) less. With 3 seeds (§6.10), the worst-group difference disappears, but the wider gap remains.
4. **Adapting how the model hears matters, not its language model.** Decoder-only training is worse on accented speech than the standard recipe (+1.2 points on unseen speakers). This fits the encoder-side findings of §6.5 and §6.8.
5. **No variant fully preserves general performance.** The best are still 1.2–1.3 points above zero-shot on spontaneous speech and 0.4–0.6 points above it on LibriSpeech.

### 6.10 Seed replication of §6.9 (Hindi, Spanish, Vietnamese; seeds 0–2)

**Why.** §6.9 used one seed. A seed here re-draws:
- the held-out speaker for each training accent;
- the train/dev/test sentence split;
- the batch order.

So each seed is a fresh re-sample of the experiment. Methods are compared only within a seed (same speakers, sentences and batches).

**What was run.**
- Seeds 1 and 2 for the standard recipe, full fine-tuning at lr 3e-6, and encoder-only.
- One combined variant, encoder only at lr 3e-6, at seeds 0, 1 and 2.
- Seed 0 of the other three variants is the §6.9 run.
- Total: 27 new runs, 9 per method, all completed.

**WER %, mean over folds, then mean ± SD over 3 seeds**

| Method | Held-out accent | Unseen speakers | Worst group | Gap | Spontaneous L2 | Native (LibriSpeech) |
|---|---|---|---|---|---|---|
| Zero-shot (§6.9, seed 0) | 20.96 | 19.42 | 35.02 | 24.16 | 13.04 | 4.96 |
| Full, lr 1e-5 (standard) | 18.98 ± 1.82 | 17.52 ± 2.24 | 28.47 ± 3.35 | 19.58 ± 2.39 | 16.34 ± 0.22 | 6.56 ± 0.12 |
| **Full, lr 3e-6** | **17.44** ± 1.22 | **16.39** ± 1.83 | 28.39 ± 3.00 | 20.70 ± 2.12 | 14.30 ± 0.11 | 5.32 ± 0.02 |
| **Encoder only, lr 1e-5** | 18.28 ± 0.95 | 16.73 ± 1.44 | **27.84** ± 2.92 | **19.36** ± 2.36 | 14.50 ± 0.27 | 5.60 ± 0.01 |
| Encoder only, lr 3e-6 | 18.06 ± 1.10 | 16.91 ± 1.51 | 29.25 ± 2.84 | 21.06 ± 2.71 | **14.07** ± 0.25 | **5.11** ± 0.03 |

The SD across seeds (1–2 points on accented sets) comes mostly from *which speakers* are held out. It is larger than most method differences, which is why the paired comparisons below are the right test.

**Paired against the standard recipe within each seed, 3 seeds pooled** (WER points; negative = better; 95% CI over speakers; speakers better/worse)

| Method | Held-out accent (n = 12) | All unseen speakers (n = 45) | Spontaneous L2 | Native (LibriSpeech) |
|---|---|---|---|---|
| Full, lr 3e-6 | **−1.56** [−1.98, −1.19], 12/0 | **−1.14** [−1.42, −0.84], 38/7 | **−2.05** [−2.52, −1.55] | **−1.24** [−1.41, −1.07] |
| Encoder only, lr 1e-5 | **−0.72** [−1.25, −0.21], 9/3 | **−0.79** [−1.08, −0.51], 37/8 | **−1.84** [−2.35, −1.37] | **−0.96** [−1.16, −0.75] |
| Encoder only, lr 3e-6 | **−0.94** [−1.46, −0.39], 10/2 | **−0.62** [−0.96, −0.27], 30/15 | **−2.27** [−2.81, −1.78] | **−1.45** [−1.70, −1.20] |

**Fold × seed cells (out of 9) where the method beats the standard recipe**

| Method | Held-out accent | Unseen speakers | Worst group | Gap smaller | Spontaneous | Native |
|---|---|---|---|---|---|---|
| Full, lr 3e-6 | 9 | 9 | 6 | 2 | 9 | 9 |
| Encoder only, lr 1e-5 | 7 | 8 | 6 | 5 | 9 | 9 |
| Encoder only, lr 3e-6 | 8 | 6 | 2 | 2 | 9 | 9 |

**What it shows**
1. **All three gentler variants beat the standard recipe on every average measure, and the result replicates.** The CIs exclude zero on accented, spontaneous and native speech. The spontaneous and native gains hold in 9 of 9 fold × seed cells for every variant. The standard recipe (full model, lr 1e-5) over-adapts.
2. **Full fine-tuning at lr 3e-6 is the most accurate.** It is better for all 12 held-out speakers (−1.56 points) and on 9 of 9 cells for average WER. Its worst group is the same as the standard recipe's (28.4 vs 28.5; §6.9's single-seed difference was noise). But its gap is wider in 7 of 9 cells (20.7 vs 19.6), because it improves the easier accents more than the hardest.
3. **Encoder-only at lr 1e-5 is the fairest balance.** It is the only variant that improves accented WER (−0.7 to −0.8 points) without widening the gap (19.4 vs 19.6; smaller in 5 of 9 cells). It also halves the damage to native and spontaneous speech.
4. **Combining both (encoder only, lr 3e-6) is the most conservative.** It is the closest to zero-shot on native English (5.11% vs 4.96%) and the best on spontaneous speech. But it adapts the least, so it is the least fair of the three (gap 21.1; worst group better in only 2 of 9 cells).
5. **The trade-off is about how much to adapt.** Stronger adaptation helps the hardest accent most and narrows the gap, but costs more on other speech and on average. Weaker adaptation does the reverse. Encoder-only at lr 1e-5 sits at the point where the gap is not given up.

### 6.11 Follow-up: accent diversity at a fixed number of speakers (Hindi, Spanish, Vietnamese)

**Question.** If you can only collect a fixed number of speakers, is it better to spread them across many accents? This tests claim 3 of the original plan: accent diversity, not only amount of data.

**Design.**
- **Training data:** exactly 6 training speakers, spread over k accents:
  - k = 2: 3 + 3 speakers;
  - k = 3: 2 + 2 + 2;
  - k = 5: 2 + 1 + 1 + 1 + 1.
- **Subsets:** 3 random draws per k of which accents (and speakers) are used, on each of 3 folds.
- **Matched across k:**
  - utterances: about 5,300–5,400 per run;
  - training steps: 2,700 pairs per run;
  - recipe: encoder only, lr 1e-5, 1 epoch;
  - test sets: identical in every run.
- **Size:** 27 runs.
- **Reference:** the §6.9 encoder-only run on all 15 training speakers (5 accents). It had 2.5× more data and steps, so it is not matched.

**WER %, mean over folds and subsets** (± SD over the 3 subset draws)

| Training data | Held-out accent | Unseen speakers | Worst group | Gap | Spontaneous L2 | Native (LibriSpeech) |
|---|---|---|---|---|---|---|
| Zero-shot | 20.96 | 19.42 | 35.02 | 24.16 | 13.04 | 4.96 |
| 6 speakers, 2 accents | 18.92 ± 0.28 | 17.04 ± 0.33 | 30.59 ± 2.47 | 21.30 ± 2.35 | 14.61 ± 0.80 | 5.25 ± 0.11 |
| 6 speakers, 3 accents | 18.79 ± 0.26 | 16.93 ± 0.33 | 31.02 ± 2.22 | 21.92 ± 1.86 | 14.21 ± 0.94 | 5.22 ± 0.09 |
| 6 speakers, 5 accents | **18.64** ± 0.33 | 16.71 ± 0.20 | 30.14 ± 1.25 | 20.92 ± 1.47 | **13.98** ± 0.15 | 5.29 ± 0.05 |
| 15 speakers, 5 accents (§6.9; 2.5× data and steps) | 18.63 | **16.37** | **27.83** | **18.57** | 14.31 | 5.60 |

**Paired by speaker, subsets pooled** (WER points; negative = more accents is better; 95% CI; speakers better/worse)

| Contrast | Held-out accent (n = 12) | All unseen speakers (n = 27) | Spontaneous L2 | Native (LibriSpeech) |
|---|---|---|---|---|
| 3 vs 2 accents | −0.14 [−0.36, +0.08], 7/5 | −0.11 [−0.25, +0.03], 17/10 | **−0.40** [−0.68, −0.13] | −0.03 [−0.13, +0.06] |
| 5 vs 2 accents | −0.28 [−0.60, +0.03], 9/3 | **−0.33** [−0.50, −0.16], 21/6 | **−0.64** [−0.93, −0.35] | +0.03 [−0.05, +0.12] |
| 5 vs 3 accents | −0.15 [−0.42, +0.08], 5/6 | **−0.22** [−0.40, −0.06], 14/11 | −0.24 [−0.53, +0.09] | +0.07 [−0.02, +0.16] |

**What it shows**
1. **More accents give a small, consistent gain at a fixed number of voices.**
   - WER falls steadily from 2 to 3 to 5 accents on the held-out accent, on unseen speakers and on spontaneous speech.
   - For 5 vs 2 accents, the gain is significant on unseen speakers (−0.33) and spontaneous speech (−0.64). On the held-out accent it is borderline (−0.28, 9 of 12 speakers better).
   - The effect is small: about a tenth of the gain from fine-tuning at all (zero-shot → fine-tuned is about −2.3 points).
2. **Native English is unaffected by diversity.** All 6-speaker runs sit at about 5.2–5.3%, closer to zero-shot (4.96%) than the 15-speaker run (5.60%). The likely reason is that they train for fewer steps (§6.10: less adaptation preserves general performance), not the accent mix.
3. **The hardest accent needs its own speakers.** Six speakers over 5 accents matched 15 speakers on the held-out accent (18.64 vs 18.63), but had a worse worst group (30.1 vs 27.8) and gap (20.9 vs 18.6).
   - **Which group is worst:** Vietnamese in every run. In the Hindi and Spanish folds it is the one unseen Vietnamese speaker; in the Vietnamese fold it is the held-out accent.
   - **Same-accent dose-response** (Hindi and Spanish folds, all runs grouped by how many Vietnamese speakers were in training):

     | Vietnamese training speakers | 0 | 1 | 2 | 3 |
     |---|---|---|---|---|
     | Runs | 8 | 6 | 2 | 4 |
     | WER on the unseen Vietnamese speaker (%) | 33.9 | 31.0 | 28.4 | 27.8 |

   - **What it means:** the 6-speaker, 2-accent runs that included 3 Vietnamese speakers (27.3–28.1%) did as well as the 15-speaker run (27.2–28.4%). So the worst-group gap between the 5-accent and 15-speaker runs comes from having 1–2 instead of 3 Vietnamese speakers, not from the total number of speakers. Unseen speakers of an accent benefit most from training speakers of that same accent. Breadth across accents is a much weaker effect.
4. **Which accents matters about as much as how many.** Individual subsets vary by up to ±1 point on the held-out accent. For example, for the Vietnamese fold, Korean + Mandarin alone (28.0%) did as well as the best 5-accent draw. That suggests similarity between training and test accents matters. Three draws per k cannot separate it from noise.

### 6.12 Robustness: three seeds, five folds, and a larger model

**Why.** Before this stage, the main comparison (§6.2–6.4) rested on one seed, three folds and one model size. That is the first thing a reviewer would question.

**What was run.**
- Seeds 1 and 2 for every main method on Hindi, Spanish and Vietnamese. A seed re-draws the held-out speakers, the sentence split and the batch order. ERM seeds 1–2 came from §6.10.
- All methods at seed 0 on the Arabic and Mandarin folds.
- Zero-shot, ERM, adversarial, cosine and accent-hard on **whisper-small** (244M parameters, 12 encoder layers; the "middle layer" is layer 6), at seed 0 on the 3 main folds.

All numbers below are from `results/summary_robust.md` (script `analyze_robust.py`).

**Whisper-base, 3 seeds × 3 folds** (WER %, mean ± SD over seeds; accent probe at the middle encoder layer)

| Method | Held-out accent | Unseen speakers | Worst group | Gap | Accent probe |
|---|---|---|---|---|---|
| Zero-shot | 20.59 ± 1.17 | 20.19 ± 1.60 | 34.41 ± 3.62 | 24.60 ± 3.47 | 63.6 |
| ERM | 18.98 ± 1.82 | 17.51 ± 2.24 | 28.47 ± 3.35 | 19.60 ± 2.37 | 66.3 |
| Group-DRO | **18.68** ± 1.33 | 17.46 ± 1.97 | **27.28** ± 3.08 | **17.77** ± 2.63 | 64.2 |
| Pair InfoNCE, encoder (original) | 18.77 ± 1.37 | **17.42** ± 1.97 | 28.16 ± 2.74 | 19.26 ± 1.82 | 66.3 |
| Pair InfoNCE, decoder (original) | 18.88 ± 1.54 | 17.46 ± 2.08 | 28.10 ± 2.51 | 19.15 ± 1.60 | 66.3 |
| Adversarial | 20.51 ± 1.92 | 18.71 ± 2.19 | 29.23 ± 3.13 | 18.14 ± 2.76 | 61.5 (final layer: 47.3 vs ERM 68.2) |
| Pair cosine, λ 10 | 20.68 ± 1.86 | 18.50 ± 2.35 | 29.05 ± 3.11 | 19.06 ± 1.96 | 52.0 |
| Pair accent-hard InfoNCE, λ 1 | 23.41 ± 2.07 | 21.70 ± 2.81 | 33.25 ± 4.27 | 20.56 ± 3.22 | 41.4 |

**Paired against ERM within each seed, 3 seeds pooled** (WER points; 95% CI over speakers; speakers better/worse; two-sided sign test)

| Method | Held-out accent (n = 12) | p | All unseen speakers (n = 45) | p | Cells worse than ERM |
|---|---|---|---|---|---|
| Group-DRO | −0.31 [−0.78, +0.07], 7/4 | 0.55 | −0.05 [−0.36, +0.27], 21/23 | 0.88 | 3/9 |
| Pair InfoNCE, encoder | −0.22 [−0.73, +0.08], 6/5 | 1.00 | −0.09 [−0.33, +0.05], 19/18 | 1.00 | 6/9 |
| Pair InfoNCE, decoder | −0.11 [−0.73, +0.34], 5/6 | 1.00 | −0.05 [−0.34, +0.19], 21/22 | 1.00 | 6/9 |
| Adversarial | **+1.53** [+1.20, +1.89], 0/12 | <0.001 | **+1.19** [+0.89, +1.49], 6/39 | <0.001 | 9/9 |
| Pair cosine, λ 10 | **+1.70** [+1.06, +2.45], 0/12 | <0.001 | **+0.99** [+0.60, +1.39], 9/36 | <0.001 | 9/9 |
| Pair accent-hard, λ 1 | **+4.44** [+3.64, +5.28], 0/12 | <0.001 | **+4.20** [+3.68, +4.68], 0/45 | <0.001 | 9/9 |

**Five folds, seed 0** (held-out accent WER %)

| Method | Hindi | Spanish | Vietnamese | Arabic | Mandarin | Paired vs ERM, all folds |
|---|---|---|---|---|---|---|
| Zero-shot | 11.13 | 19.75 | 31.90 | 20.16 | 23.63 | |
| ERM | 11.09 | 17.90 | 27.13 | 17.72 | 20.91 | |
| Group-DRO | 10.54 | 17.76 | 27.76 | 18.41 | 21.31 | +0.20 [−0.18, +0.64], 9/11 |
| Pair InfoNCE, encoder | 11.14 | 17.90 | 27.21 | 17.99 | 20.89 | +0.08 [−0.08, +0.23], 7/10 |
| Pair InfoNCE, decoder | 10.78 | 17.92 | 27.21 | 17.39 | 20.81 | −0.13 [−0.37, +0.13], 13/6 |
| Adversarial | 12.36 | 19.47 | 29.58 | 18.46 | 21.94 | **+1.42** [+0.93, +1.94], 1/19 |
| Pair cosine, λ 10 | 13.99 | 19.03 | 28.73 | 18.77 | 21.44 | **+1.45** [+0.89, +2.00], 2/18 |
| Pair accent-hard, λ 1 | 15.52 | 20.91 | 30.89 | 21.72 | 25.43 | **+3.95** [+3.29, +4.63], 0/20 |

**Whisper-small, seed 0, 3 folds** (WER %)

| Method | Held-out accent | Unseen speakers | Best group | Worst group | Gap | Spontaneous | Native | Probe (target layer) | Held-out vs ERM |
|---|---|---|---|---|---|---|---|---|---|
| Zero-shot | 14.83 | 13.89 | | 26.50 | 19.43 | **11.55** | **3.54** | | +0.82 [+0.18, +1.63] |
| ERM | **14.02** | **12.51** | **6.02** | **22.36** | 16.34 | 14.65 | 4.56 | 67.2 (final 84.6) | |
| Adversarial | 15.28 | 14.15 | 8.48 | 24.18 | 15.70 | 15.42 | 5.19 | final 62.3 | **+1.26** [+0.66, +1.95], 0/12 |
| Pair cosine, λ 10 | 15.21 | 13.47 | 7.19 | 22.56 | 15.37 | 14.94 | 5.04 | 53.1 | **+1.20** [+0.51, +1.90], 3/9 |
| Pair accent-hard, λ 1 | 16.00 | 14.50 | 9.11 | 23.64 | **14.53** | 16.20 | 5.21 | 41.0 | **+1.99** [+1.24, +2.90], 0/12 |

**Second seed (whisper-small, ERM vs accent-hard).** Held-out 17.10 vs 14.88% over seeds 0–1. Paired: +2.23 [+1.44, +3.02] on the held-out accent (11 of 12 speakers worse) and +2.25 [+1.79, +2.78] on unseen speakers (37 of 38 worse). Worse in 6 of 6 fold × seed cells.

**Dose-response** (`results/fig_probe_vs_wer.png`). For each run, we compare against ERM of the same fold, seed and model. The x-axis is the change in accent-probe accuracy at the layer the method targets: final for the adversary, middle otherwise. The y-axis is the change in WER on unseen speakers. Over 78 runs, Spearman ρ = −0.84 (p < 0.001); for whisper-small alone, ρ = −0.60 (12 runs, p = 0.04). The runs fall into two clusters:
- **Removal runs:** all 45 runs that cut the probe by more than 10 points were worse than ERM on both measures (minimum +0.4 points).
- **Non-removal runs:** the 33 runs that did not (Δprobe between −3.9 and +0.6) averaged −0.05 points.

**What it shows**
1. **The central result replicates.** Invariance hurts across seeds (9 of 9 fold × seed cells for each method), across five accents, and across model sizes. The accent-hard loss made every one of the 45 unseen speakers worse.
2. **The original pair losses are a robust null.** With 3 seeds and 5 folds, their CIs sit within about ±0.7 points of zero, and the probe confirms they never touched accent information.
3. **Group-DRO is a small but consistent fairness gain.** Average WER is unchanged, but the worst group and the gap improve in 8 of 9 cells (−1.2 and −1.8 points). This partly supports H2.
4. **Where invariance narrows the gap, it levels down.** On whisper-small, the accent-hard loss narrowed the gap (16.3 → 14.5). It did so by raising the best group's WER (6.0 → 9.1), while the worst group also got worse (22.4 → 23.6). A smaller gap here is not a fairer model, which is a reason to report best and worst groups, not only the gap.
5. **A larger model has less to gain from accented fine-tuning, and the same cost.** On whisper-small, ERM improves the held-out accent by 0.8 points (whisper-base: 2.0). It still hurts spontaneous speech (11.6 → 14.7) and native English (3.5 → 4.6), so the gentler recipes of §6.10 matter more as models grow.

---

## 7. What the results say about each hypothesis

| Hypothesis | Verdict | Evidence |
|---|---|---|
| **H1:** pairs beat groups | **Not supported** (3 seeds, 5 folds, §6.12) | Pair losses with no invariance effect tie with ERM and Group-DRO. Pair losses with an invariance effect are worse than both (+1.7 to +4.4 on held-out, 3 seeds). |
| **H2:** DRO wins worst-group; pairs win held-out | **Partly supported** | Group-DRO lowers the worst group (−1.2) and the gap (−1.8) in 8 of 9 fold × seed cells, with no average cost (§6.12). Pairs never win held-out. |
| **H3:** accent vs speaker | **Untestable** | Neither cross- nor same-accent pairs changed anything, so there is no effect to attribute |
| **H4:** decoder beats encoder | **Not supported** | Decoder −0.07 vs encoder +0.05 against ERM; both are inside the noise |

**Overall:**
1. **The original pair loss was inert.** InfoNCE with other sentences as negatives can be satisfied by sentence content alone, so it never put pressure on accent. The probe (§6.5) makes this visible. Without the probe, the null result would have been uninterpretable.
2. **Invariance is not fairness here.** Three different ways of removing accent information all made WER worse, on every fold and for nearly every speaker: an adversary trained with group labels, and two pair losses. The amount of damage tracks how much accent information was removed (accent-hard > cosine ≈ adversarial). This answers one of the plan's discussion questions ("Is accent a pure nuisance?") with data: **no**. Some accent information appears to help Whisper recognize accented speech.
3. **The most effective fairness intervention was the simplest one**: training on accented speech at all.
4. **Explicit accent labels are redundant** (§6.8). Removing accent information hurts, while giving the model the accent's name neither helps nor hurts: the model ignores the label's content. Neither manipulation does better than plain exposure to accented speech.
5. **Adapt how the model hears, gently** (§6.9–6.10). The standard recipe over-adapts. Encoder-only fine-tuning is better on accented speech (−0.7 points, 3 seeds), keeps the accent gap, and halves the cost to native and spontaneous speech. A lower learning rate is more accurate still, but widens the gap. Decoder-only adaptation gives little accent benefit. For practice: **fine-tune the encoder on diverse accented speech**, and tune the learning rate against a fairness target, not only average WER.
6. **Claim 3 (diversity) gets weak support** (§6.11). At a fixed number of speakers, spreading them over more accents helps a little: about −0.3 points on unseen speakers and −0.6 on spontaneous speech for 5 vs 2 accents. For the worst-off accent, what matters is having speakers *of that accent*: about −2 points per added Vietnamese training speaker for the first two. For data collection, cover many accents, and put extra speakers into the accents where the model is worst.

---

## 8. Limitations

- **Model size and seeds.** The main comparison now has 3 seeds (whisper-base) and a second model size (whisper-small: 2 seeds for ERM vs accent-hard, 1 for the rest). Larger Whisper models (medium, large) were not tested. Some follow-ups (§6.8, §6.11) remain single-seed.
- **Three of six folds** in the main comparison; 12 held-out-accent speakers in total.
- **The probe measures mean-pooled vectors.** Accent information could still be present at the frame level. Mean-pooling is also exactly what the encoder pair losses targeted.
- **Read speech only for training.** L2-ARCTIC is 1,132 scripted sentences read by everyone. Results may differ for conversational or dialectal speech, and fine-tuning on this data hurt spontaneous speech.
- **Native-speech check only in the last experiment.** CMU ARCTIC could not be downloaded, and LibriSpeech (500 utterances) was added only for §6.9. It is a different domain (audiobooks) from L2-ARCTIC.
- **The §6.9–6.10 variants used fixed, untuned learning rates** (two values each). The best point on the accuracy–fairness trade-off probably lies between them. Seeds were replicated (3) only for the 4 main variants, not for decoder-only or LoRA.
- **The decoder variant was tested only with standard InfoNCE.** The accent-hard and cosine variants were applied at the encoder, where the probe can measure them.

---

## 9. Next steps

1. ~~Recover general performance~~: done and replicated over 3 seeds (§6.9–6.10); encoder-only fine-tuning is the best balance. Follow-ups:
   - a short learning-rate sweep for encoder-only (e.g. 5e-6, 2e-5) to map the accuracy–fairness trade-off;
   - mixing some native and spontaneous speech into training to close the remaining gap to zero-shot.
2. ~~Accent-aware prompting~~: done (§6.8); no effect. Possible stronger versions: inject the accent into the *encoder* (e.g. a learned accent embedding added to the audio features) rather than as decoder text, or train longer with prompts.
3. ~~Accent diversity vs. more data~~: done (§6.11); a small gain from more accents. Follow-ups:
   - a step-matched 15-speaker run, to separate data from training length;
   - more subset draws, to test whether accent similarity between training and test accents matters.
4. ~~Firm up the small effects~~: done (§6.12): 3 seeds, 5 folds, whisper-small (2 seeds for the key contrast). Remaining: whisper-medium.
5. **Broader test sets** for claims beyond L2-ARCTIC: Common Voice accent subsets, EdAcc (conversational, 40+ accents), and a working native-speech set.

---

## 10. Reproducing

| File | Purpose |
|---|---|
| `speechModel.py` | Whisper wrapper; all losses (ERM, Group-DRO, adversarial, pair InfoNCE / accent-hard InfoNCE / cosine; encoder and decoder placements) |
| `l2arctic.py` | Data loading, prompt/transcript reconciliation, speaker- and sentence-disjoint splits, pair sampling, suitcase segmentation, 16 kHz export |
| `train.py` | Training with resume, evaluation, bootstrap CIs |
| `probe.py`, `reliance.py` | Accent/speaker probes; audio-reliance and memorization diagnostics |
| `aggregate.py` | Cross-fold tables and paired tests |
| `analyze_prompts.py` | Accent-prompt experiment tables (§6.8) |
| `analyze_general.py` | General-performance experiment tables (§6.9–6.10) |
| `analyze_diversity.py` | Accent-diversity experiment tables (§6.11) |
| `analyze_robust.py` | Seeds, five folds, whisper-small and the dose-response figure (§6.12) |
| `modal_app.py` | Runs every stage on Modal: `smoke`, `stage1`, `sweep`, `main_grid`, `diag`, `confirm`, `accent_prompts`, `general`, `general_seeds`, `diversity`, `robust`, `small_smoke`, `small_grid`, `summary` |
| `results/` | Per-run `results.json`, `predictions.jsonl`, `probe.json`, `reliance.json`, `log.jsonl`, `config.json` |
| `results/summary_main.md` | Full output of `aggregate.py` for the main folds |
| `results/summary_prompts.md` | Full output of `analyze_prompts.py` |
| `results/summary_general.md` | Full output of `analyze_general.py` (§6.9 and the seed replication of §6.10) |
| `results/summary_diversity.md` | Full output of `analyze_diversity.py`, including every run's training accents |
| `results/summary_robust.md`, `results/fig_probe_vs_wer.png` | Output of `analyze_robust.py` |
| `paper/` | Paper draft (LaTeX) built from these results |

Main tables: `python aggregate.py --runs results --folds hindi,spanish,vietnamese`

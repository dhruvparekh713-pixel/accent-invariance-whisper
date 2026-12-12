# Pair-Level Accent Invariance for Whisper

Experiments on whether training Whisper to treat matched recordings (the same sentence read in two different accents) as identical makes speech recognition fairer across accents. We compare it against plain fine-tuning (ERM), Group-DRO and accent-adversarial training. All runs use Whisper-base and Whisper-small on [L2-ARCTIC](https://psi.engr.tamu.edu/l2-arctic-corpus/), with leave-one-accent-out evaluation.

**Headline result:** fine-tuning on accented speech gave most of the gains. The pair-consistency loss had no measurable effect. Every method that removed accent information from the encoder made WER worse, and Group-DRO was the only method that improved fairness without hurting any group. See [REPORT.md](REPORT.md) for the full write-up and [paper/](paper/) for the LaTeX paper.

## Repository layout

| Path | What it is |
|---|---|
| `train.py` | Trains and evaluates one condition on one held-out-accent fold |
| `speechModel.py` | Whisper wrapper covering all objectives: `erm`, `group_dro`, `adversarial`, `pair` |
| `l2arctic.py` | L2-ARCTIC loading and speaker/sentence/accent splits |
| `probe.py` | Linear accent and speaker probes on encoder layers |
| `reliance.py` | Checks whether the decoder uses the audio or recalls memorized sentences |
| `aggregate.py` | Combines runs across folds and seeds into summary tables |
| `analyze_*.py` | Follow-up analyses (robustness, prompts, general speech, diversity, counterfactual) |
| `modal_app.py` | Runs the experiment grid on [Modal](https://modal.com) GPUs |
| `colab_train.ipynb` | Notebook for running on Google Colab |
| `results/` | Per-run configs, logs, predictions, probe results, and `summary_*.md` tables |
| `REPORT.md`, `summary.md` | Experiment report and main results table |

## Setup

Install PyTorch, `transformers`, and (for cloud runs) `modal`. Download L2-ARCTIC and unzip it under `data/`; the dataset is not included in the repo (`data/` is gitignored). See the docstring in `l2arctic.py` for the expected folder layout.

## Running

Locally, one condition on one fold:

```bash
# Zero-shot baseline (evaluation only)
python train.py --data data/l2arctic --test-accent korean --epochs 0 --out runs/zeroshot_korean

# ERM / Group-DRO / adversarial
python train.py --data data/l2arctic --test-accent korean --objective erm
python train.py --data data/l2arctic --test-accent korean --objective group_dro

# Pair consistency
python train.py --data data/l2arctic --test-accent korean --objective pair \
    --placement enc_mid --distance cosine --lam 10 --mode cross
```

Then probe and aggregate:

```bash
python probe.py --data data/l2arctic16k --run runs/erm_korean_s0
python aggregate.py --runs runs --reference erm --out runs/summary.md
```

On Modal, the full pipeline is staged (`smoke`, `stage1`, `sweep`, `main_grid`, `summary`); see the docstring at the top of `modal_app.py`. Add `--dry-run` to see the job list and estimated cost before launching.

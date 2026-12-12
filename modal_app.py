"""Run the experiments on Modal (https://modal.com).

One-time setup (Windows: use `python`, not `python3`):
    pip install modal
    python -m modal setup              # log in

Then, from this folder, in order:
    modal run modal_app.py::smoke      # ~5 min, a few cents: checks everything works, measures speed
    modal run modal_app.py::stage1     # zero-shot on all 6 folds + ERM on the sweep fold
    modal run modal_app.py::sweep      # 1-epoch hyperparameter sweeps (one fold)
    modal run modal_app.py::sweep_table
    modal run modal_app.py::main_grid --folds korean,mandarin,hindi --lam-enc 0.1 --lam-dec 1.0 --dro 0.01 --adv 0.1
    modal run modal_app.py::summary    # aggregate.py over everything -> summary.md

Add --dry-run to stage1 / sweep / main_grid to see the job list and estimated cost first.
Add --detach after `modal run` to keep jobs running if your laptop sleeps or disconnects:
    modal run --detach modal_app.py::main_grid ...

Jobs in one stage run in parallel on separate GPUs (wall-clock time drops; cost is the same).
Results go to the Modal volume "accent-runs"; finished runs are skipped when a stage is
re-run, and unfinished runs resume from their last checkpoint (including after Modal
preempts a container, which is retried automatically).

The first command builds the image: it uploads data/l2arctic16k (~2.8 GB) once and
downloads CMU ARCTIC + Whisper weights. Later runs reuse the cached image.
"""

from __future__ import annotations

import json
import re
import subprocess
import threading
from pathlib import Path

import modal

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

GPU = "L4"            # T4 is cheapest per hour; L4 is usually the best value for Whisper-base
GPU_PRICE_PER_H = 1.10  # rough all-in $/h for GPU + CPU + memory; check modal.com/pricing
SWEEP_FOLD = "korean"
FOLDS = ["arabic", "mandarin", "hindi", "korean", "spanish", "vietnamese"]

app = modal.App("accent-invariance")
runs_vol = modal.Volume.from_name("accent-runs", create_if_missing=True)

CODE = ["speechModel.py", "l2arctic.py", "train.py", "probe.py", "reliance.py", "aggregate.py"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("wget", "bzip2")
    .pip_install("torch==2.11.0", "transformers==5.22.2", "scipy", "scikit-learn", "numpy")
    .env({"HF_HOME": "/hf", "PYTHONUNBUFFERED": "1"})
    .run_commands(
        "python -c \"from transformers import WhisperForConditionalGeneration, WhisperProcessor; "
        "WhisperForConditionalGeneration.from_pretrained('openai/whisper-base'); "
        "WhisperProcessor.from_pretrained('openai/whisper-base')\""
    )
    # Native US speakers for the "nothing broke for native speech" check. Optional:
    # if festvox.org is down the image still builds and runs skip this test set.
    .run_commands(
        "mkdir -p /data/cmu_arctic && cd /data/cmu_arctic && for s in bdl slt clb rms; do "
        "wget -q http://festvox.org/cmu_arctic/packed/cmu_us_${s}_arctic-0.95-release.tar.bz2 "
        "&& tar -xjf cmu_us_${s}_arctic-0.95-release.tar.bz2 "
        "&& rm cmu_us_${s}_arctic-0.95-release.tar.bz2; done; ls /data/cmu_arctic || true"
    )
    .add_local_dir("data/l2arctic16k", "/data/l2arctic16k", copy=True)
    .pip_install("soundfile")  # after the data layer, so adding it doesn't re-upload the data
    .run_commands(  # model-scale check; a separate layer so the data layer is reused
        "python -c \"from transformers import WhisperForConditionalGeneration, WhisperProcessor; "
        "WhisperForConditionalGeneration.from_pretrained('openai/whisper-small'); "
        "WhisperProcessor.from_pretrained('openai/whisper-small')\""
    )
)
LIBRISPEECH = "/runs/librispeech/test-clean"
for f in CODE:
    image = image.add_local_file(f, f"/code/{f}")


# ---------------------------------------------------------------------------
# Remote functions
# ---------------------------------------------------------------------------

def _commit_every(seconds: float, stop: threading.Event):
    while not stop.wait(seconds):
        try:
            runs_vol.commit()
        except Exception as e:  # a failed background commit is retried next time
            print(f"[modal] volume commit failed: {e}")


@app.function(image=image, gpu=GPU, cpu=4, memory=16384, volumes={"/runs": runs_vol},
              timeout=6 * 3600, retries=modal.Retries(max_retries=2, initial_delay=10.0))
def run_one(name: str, fold: str, flags: str = "", seed: int = 0, analyze: bool = True) -> dict:
    """Train + evaluate one condition, then probe + reliance. Resumes if interrupted."""
    runs_vol.reload()
    out = Path(f"/runs/{name}_{fold}_s{seed}")
    native = "--native-data /data/cmu_arctic" if any(Path("/data/cmu_arctic").glob("cmu_us_*")) else ""
    if Path(LIBRISPEECH).is_dir():
        native += f" --librispeech {LIBRISPEECH}"
    cmd = (f"python /code/train.py --data /data/l2arctic16k {native} --suitcase --num-workers 3 "
           f"--test-accent {fold} --seed {seed} {flags} --out {out}")
    stop = threading.Event()
    threading.Thread(target=_commit_every, args=(300, stop), daemon=True).start()
    try:
        print(f"##### {name} | {fold} | seed {seed}\n{cmd}", flush=True)
        subprocess.run(cmd, shell=True, check=True, cwd="/code")
        trained = (out / "best.pt").exists()
        if analyze:
            # Fine-tuned runs: analyze best.pt. Zero-shot runs: analyze pretrained Whisper.
            src = f"--run {out}" if trained else f"--out {out}/probe.json"
            rel = f"--run {out}" if trained else f"--test-accent {fold} --out {out}/reliance.json"
            m = re.search(r"--model (\S+)", flags)
            if m:  # the pretrained model a zero-shot run is analysed with (and the processor)
                src += f" --model {m.group(1)}"; rel += f" --model {m.group(1)}"
            for script, result, a in [("probe.py", "probe.json", src), ("reliance.py", "reliance.json", rel)]:
                if not (out / result).exists():
                    subprocess.run(f"python /code/{script} --data /data/l2arctic16k {a} --num-workers 3",
                                   shell=True, check=True, cwd="/code")
    finally:
        stop.set()
        runs_vol.commit()
    res = json.loads((out / "results.json").read_text())
    return {"run": out.name, "dev": res.get("best_dev_wer"),
            "heldout": res.get("held_out_accent_wer"),
            "unseen_avg": res["unseen_speakers"].get("average_wer")}


@app.function(image=image, gpu=GPU, cpu=4, memory=16384, volumes={"/runs": runs_vol}, timeout=1800)
def smoke_remote() -> dict:
    """A short ERM run on the GPU: checks the pipeline and measures throughput."""
    out = "/runs/_smoke"
    subprocess.run(f"rm -rf {out}", shell=True)
    cmd = (f"python /code/train.py --data /data/l2arctic16k --test-accent {SWEEP_FOLD} --epochs 1 "
           f"--max-steps 120 --max-eval-utts 64 --num-workers 3 --out {out}")
    subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
    subprocess.run(cmd, shell=True, check=True, cwd="/code")
    subprocess.run(f"python /code/reliance.py --data /data/l2arctic16k --run {out} --n-utts 64",
                   shell=True, check=True, cwd="/code")
    log = [json.loads(l) for l in open(f"{out}/log.jsonl")]
    subprocess.run(f"rm -rf {out}", shell=True)
    runs_vol.commit()
    return {"log": log, "native": any(Path("/data/cmu_arctic").glob("cmu_us_*"))}


@app.function(image=image, volumes={"/runs": runs_vol}, timeout=1800)
def aggregate_remote(reference: str = "erm/ep1", folds: str = "") -> str:
    runs_vol.reload()
    fold_arg = f"--folds {folds}" if folds else ""
    subprocess.run(f"python /code/aggregate.py --runs /runs --reference {reference} {fold_arg} "
                   f"--out /runs/summary.md", shell=True, check=True, cwd="/code")
    runs_vol.commit()
    return Path("/runs/summary.md").read_text()


@app.function(image=image, volumes={"/runs": runs_vol}, timeout=600)
def sweep_table_remote(fold: str = SWEEP_FOLD) -> list:
    runs_vol.reload()
    rows = []
    for f in sorted(Path("/runs").glob(f"sweep*_{fold}_s0/results.json")):
        r = json.loads(f.read_text())
        rows.append((f.parent.name, r.get("best_dev_wer"), r["unseen_speakers"].get("average_wer"),
                     r.get("held_out_accent_wer")))
    return rows


# ---------------------------------------------------------------------------
# Experiment plans
# ---------------------------------------------------------------------------

def _launch(jobs: list[tuple], minutes_per_run: float, dry_run: bool):
    """jobs: (name, fold, flags, seed). Runs them in parallel and prints a summary."""
    trained = [j for j in jobs if "--epochs 0" not in j[2]]
    short = [j for j in trained if "--epochs 1" in j[2]]
    run_equiv = len(trained) - len(short) + len(short) / 3 + 0.15 * (len(jobs) - len(trained))
    cost = run_equiv * minutes_per_run / 60 * GPU_PRICE_PER_H
    print(f"{len(jobs)} jobs ({len(trained)} trained). Rough cost if none are finished yet: "
          f"${cost:.2f} (at ~{minutes_per_run:.0f} min per 3-epoch run, ${GPU_PRICE_PER_H}/h)")
    for j in jobs:
        print(f"  {j[0]:34s} {j[1]:11s} s{j[3]}  {j[2]}")
    if dry_run:
        return
    for res in run_one.starmap(jobs, return_exceptions=True):
        print(res)


@app.local_entrypoint()
def smoke():
    r = smoke_remote.remote()
    steps = [l for l in r["log"] if "step" in l]
    print("\ntraining log:", steps[-1] if steps else r["log"])
    print("CMU ARCTIC native speakers available:", r["native"])
    print("\nLook for 'clips/s' above. A 3-epoch run is ~39,000 clips:")
    for rate in (20, 40, 80):
        print(f"  at {rate} clips/s: {39000 / rate / 60:.0f} min training + ~5 min eval "
              f"= ~${(39000 / rate / 3600 + 0.1) * GPU_PRICE_PER_H:.2f} per run")


@app.local_entrypoint()
def stage1(dry_run: bool = False, minutes_per_run: float = 25):
    jobs = [("zeroshot", f, "--epochs 0", 0) for f in FOLDS] + [("erm", SWEEP_FOLD, "", 0)]
    _launch(jobs, minutes_per_run, dry_run)


@app.local_entrypoint()
def sweep(dry_run: bool = False, minutes_per_run: float = 25):
    """1-epoch sweeps on one fold; 2 settings per method, 2 encoder placements."""
    e1 = "--epochs 1"
    jobs = []
    for placement in ["enc_mid", "decoder"]:
        for lam in [0.1, 1.0]:
            jobs.append((f"sweep1-pair-{placement}-lam{lam}", SWEEP_FOLD,
                         f"{e1} --objective pair --placement {placement} --lam {lam}", 0))
    for eta in [0.01, 0.1]:
        jobs.append((f"sweep1-dro-eta{eta}", SWEEP_FOLD, f"{e1} --objective group_dro --dro-step-size {eta}", 0))
    for w in [0.1, 1.0]:
        jobs.append((f"sweep1-adv-w{w}", SWEEP_FOLD, f"{e1} --objective adversarial --adv-weight {w}", 0))
    jobs.append(("sweep1-erm", SWEEP_FOLD, e1, 0))  # 1-epoch reference
    _launch(jobs, minutes_per_run, dry_run)


@app.local_entrypoint()
def sweep_table(fold: str = SWEEP_FOLD):
    rows = sweep_table_remote.remote(fold)
    print(f"{'run':40s} {'dev':>7s} {'unseen':>7s} {'heldout':>7s}")
    for n, *v in rows:
        print(f"{n:40s} " + " ".join(f"{x:7.4f}" if x is not None else "      -" for x in v))
    print("\nPick each method's setting by the lowest dev WER (not test WER).")


@app.local_entrypoint()
def main_grid(folds: str = "korean,mandarin,hindi", lam_enc: float = 0.1, lam_dec: float = 0.1,
              dro: float = 0.01, adv: float = 0.1, enc_placement: str = "enc_mid",
              same_placement: str = "decoder", seed: int = 0, epochs: int = 1,
              dry_run: bool = False, minutes_per_run: float = 25):
    """Claims 1 + 2 on the chosen folds: ERM, Group-DRO, adversarial, pair (encoder and
    decoder, cross-accent) and one same-accent control (H3)."""
    lam = {enc_placement: lam_enc, "decoder": lam_dec}
    # 3 epochs overfit the 905 training prompts on the sweep fold (dev WER rose every epoch),
    # so the default is 1 epoch, the same budget the sweeps used to pick hyperparameters.
    e = f"--epochs {epochs}"
    jobs = []
    for fold in [f.strip() for f in folds.split(",") if f.strip()]:
        jobs += [
            ("zeroshot", fold, "--epochs 0", seed),
            ("erm", fold, e, seed),
            ("group_dro", fold, f"{e} --objective group_dro --dro-step-size {dro}", seed),
            ("adversarial", fold, f"{e} --objective adversarial --adv-weight {adv}", seed),
            (f"pair-{enc_placement}-cross", fold,
             f"{e} --objective pair --placement {enc_placement} --lam {lam_enc} --mode cross", seed),
            ("pair-decoder-cross", fold, f"{e} --objective pair --placement decoder --lam {lam_dec} --mode cross", seed),
            (f"pair-{same_placement}-same", fold,
             f"{e} --objective pair --placement {same_placement} --lam {lam[same_placement]} --mode same", seed),
        ]
    _launch(jobs, minutes_per_run, dry_run)


@app.local_entrypoint()
def diag(dry_run: bool = False, minutes_per_run: float = 25):
    """Does a pair loss that actually removes accent information change WER?
    Compare against sweep1-erm_korean_s0 and sweep1-pair-enc_mid-lam0.1_korean_s0."""
    base = "--epochs 1 --objective pair --placement enc_mid"
    jobs = [
        ("diag-hard-lam0.1", SWEEP_FOLD, f"{base} --distance infonce_hard --lam 0.1", 0),
        ("diag-hard-lam1", SWEEP_FOLD, f"{base} --distance infonce_hard --lam 1.0", 0),
        ("diag-cos-lam1", SWEEP_FOLD, f"{base} --distance cosine --lam 1.0", 0),
        ("diag-cos-lam10", SWEEP_FOLD, f"{base} --distance cosine --lam 10.0", 0),
    ]
    _launch(jobs, minutes_per_run, dry_run)


@app.local_entrypoint()
def confirm(folds: str = "hindi,spanish,vietnamese", dry_run: bool = False, minutes_per_run: float = 25):
    """Dose-response check on the main folds: the two pair losses that did remove accent
    information on the tuning fold (accent-hard InfoNCE lam 1, cosine lam 10)."""
    base = "--epochs 1 --objective pair --placement enc_mid"
    jobs = []
    for fold in [f.strip() for f in folds.split(",") if f.strip()]:
        jobs += [
            ("pair-enc_mid-hard-lam1", fold, f"{base} --distance infonce_hard --lam 1.0", 0),
            ("pair-enc_mid-cos-lam10", fold, f"{base} --distance cosine --lam 10.0", 0),
        ]
    _launch(jobs, minutes_per_run, dry_run)


@app.local_entrypoint()
def accent_prompts(folds: str = "hindi,spanish,vietnamese", dry_run: bool = False,
                   minutes_per_run: float = 25):
    """Accent-aware training: does telling Whisper the accent help (the opposite of invariance)?

    Per fold:
      erm-prompts           ERM trained with accent prompts (true 60% / generic 20% / none 20%)
      erm-evalprompts       the existing ERM model, evaluated with prompts (no prompt training)
      zeroshot-evalprompts  pretrained Whisper, evaluated with prompts
    All three are tested with no prompt and with true / generic / wrong-accent prompts.
    """
    ev = "--eval-prompts none,true,generic,wrong"
    jobs = []
    for fold in [f.strip() for f in folds.split(",") if f.strip()]:
        jobs += [
            ("erm-prompts", fold, f"--epochs 1 --train-prompts mix {ev}", 0, True),
            ("erm-evalprompts", fold, f"--epochs 0 --init-from /runs/erm_{fold}_s0 {ev}", 0, False),
            ("zeroshot-evalprompts", fold, f"--epochs 0 {ev}", 0, False),
        ]
    _launch(jobs, minutes_per_run, dry_run)


@app.function(image=image, volumes={"/runs": runs_vol}, timeout=3600, cpu=4)
def fetch_librispeech() -> str:
    """Download LibriSpeech test-clean once into the volume, as 16 kHz WAVs."""
    import soundfile as sf
    runs_vol.reload()
    if Path(LIBRISPEECH).is_dir() and any(Path(LIBRISPEECH).rglob("*.wav")):
        return "already present"
    for url in ["https://www.openslr.org/resources/12/test-clean.tar.gz",
                "https://us.openslr.org/resources/12/test-clean.tar.gz",
                "https://openslr.elda.org/resources/12/test-clean.tar.gz"]:
        r = subprocess.run(f"wget -q -O /tmp/tc.tar.gz {url}", shell=True)
        if r.returncode == 0:
            break
    else:
        raise RuntimeError("could not download LibriSpeech test-clean from any mirror")
    subprocess.run("mkdir -p /tmp/ls && tar -xzf /tmp/tc.tar.gz -C /tmp/ls", shell=True, check=True)
    src = Path("/tmp/ls/LibriSpeech/test-clean")
    n = 0
    for flac in src.rglob("*.flac"):
        out = Path(LIBRISPEECH) / flac.relative_to(src).with_suffix(".wav")
        out.parent.mkdir(parents=True, exist_ok=True)
        x, sr = sf.read(flac, dtype="int16")
        assert sr == 16000
        sf.write(out, x, sr, subtype="PCM_16")
        n += 1
    for t in src.rglob("*.trans.txt"):
        dst = Path(LIBRISPEECH) / t.relative_to(src)
        dst.write_bytes(t.read_bytes())
    runs_vol.commit()
    return f"converted {n} utterances"


@app.local_entrypoint()
def general(folds: str = "hindi,spanish,vietnamese", dry_run: bool = False, minutes_per_run: float = 25):
    """Keep accent gains without losing general performance: which weights to fine-tune.

    Per fold (1 epoch ERM, same data and batches):
      scope-encoder     decoder frozen            scope-decoder     encoder frozen
      lora-lr1e-4/1e-3  LoRA r=32 on q/v          full-lr3e-6       full model, lower learning rate
    plus evaluation-only passes of zero-shot and the existing full-fine-tune ERM model, so
    every model is scored on LibriSpeech (native English) as well.
    """
    if not dry_run:
        print("LibriSpeech:", fetch_librispeech.remote())
    e = "--epochs 1"
    jobs = []
    for fold in [f.strip() for f in folds.split(",") if f.strip()]:
        jobs += [
            ("scope-encoder", fold, f"{e} --train-scope encoder", 0, True),
            ("scope-decoder", fold, f"{e} --train-scope decoder", 0, True),
            ("lora-lr1e-4", fold, f"{e} --train-scope lora --lr 1e-4", 0, True),
            ("lora-lr1e-3", fold, f"{e} --train-scope lora --lr 1e-3", 0, True),
            ("full-lr3e-6", fold, f"{e} --lr 3e-6", 0, True),
            ("erm-evalgeneral", fold, f"--epochs 0 --init-from /runs/erm_{fold}_s0", 0, False),
            ("zeroshot-evalgeneral", fold, "--epochs 0", 0, False),
        ]
    _launch(jobs, minutes_per_run, dry_run)


@app.local_entrypoint()
def general_seeds(folds: str = "hindi,spanish,vietnamese", seeds: str = "1,2", dry_run: bool = False,
                  minutes_per_run: float = 25):
    """Replicate the general-performance comparison with new seeds.

    A seed re-draws the held-out speakers, the sentence split and the batch order, so
    methods are compared within a seed. Per fold and seed: the standard recipe (erm),
    full model at lr 3e-6, encoder only, and encoder only at lr 3e-6 (also run at seed 0).
    """
    if not dry_run:
        print("LibriSpeech:", fetch_librispeech.remote())
    e = "--epochs 1"
    jobs = []
    for fold in [f.strip() for f in folds.split(",") if f.strip()]:
        jobs.append(("scope-encoder-lr3e-6", fold, f"{e} --train-scope encoder --lr 3e-6", 0, True))
        for s in [int(x) for x in seeds.split(",")]:
            jobs += [
                ("erm", fold, e, s, True),
                ("full-lr3e-6", fold, f"{e} --lr 3e-6", s, True),
                ("scope-encoder", fold, f"{e} --train-scope encoder", s, True),
                ("scope-encoder-lr3e-6", fold, f"{e} --train-scope encoder --lr 3e-6", s, True),
            ]
    _launch(jobs, minutes_per_run, dry_run)


@app.local_entrypoint()
def diversity(folds: str = "hindi,spanish,vietnamese", ks: str = "2,3,5", subsets: str = "0,1,2",
              scope: str = "encoder", dry_run: bool = False, minutes_per_run: float = 25):
    """Claim 3: does accent diversity help, at a fixed number of training voices?

    6 training speakers spread over k accents (k=2: 3+3, k=3: 2+2+2, k=5: 2+1+1+1+1),
    with the accent subset drawn by subset_seed. Same steps, test sets and recipe
    (1 epoch, encoder-only by default) in every run; the all-15-speaker reference is
    the existing scope-encoder run.
    """
    if not dry_run:
        print("LibriSpeech:", fetch_librispeech.remote())
    base = f"--epochs 1 --train-scope {scope} --n-train-speakers 6 --pairs-per-epoch 2700"
    jobs = []
    for fold in [f.strip() for f in folds.split(",") if f.strip()]:
        for k in [int(x) for x in ks.split(",")]:
            for ss in [int(x) for x in subsets.split(",")]:
                jobs.append((f"div-{scope}-k{k}-sub{ss}", fold,
                             f"{base} --n-train-accents {k} --subset-seed {ss}", 0, True))
    _launch(jobs, minutes_per_run, dry_run)


# Exact flags of the main-grid conditions (Group-DRO used step size 0.1).
CORE = {
    "erm": "",
    "group_dro": "--objective group_dro --dro-step-size 0.1",
    "adversarial": "--objective adversarial --adv-weight 0.1",
    "pair-enc_mid-cross": "--objective pair --placement enc_mid --lam 0.1 --mode cross",
    "pair-decoder-cross": "--objective pair --placement decoder --lam 0.1 --mode cross",
    "pair-enc_mid-hard-lam1": "--objective pair --placement enc_mid --distance infonce_hard --lam 1.0",
    "pair-enc_mid-cos-lam10": "--objective pair --placement enc_mid --distance cosine --lam 10.0",
}


@app.local_entrypoint()
def robust(seed_folds: str = "hindi,spanish,vietnamese", seeds: str = "1,2",
           new_folds: str = "arabic,mandarin", dry_run: bool = False, minutes_per_run: float = 25):
    """Robustness of the main comparison: new seeds on the 3 main folds (ERM seeds 1-2 already
    exist from general_seeds) and every condition at seed 0 on the two untested folds."""
    e = "--epochs 1"
    jobs = []
    for fold in [f for f in seed_folds.split(",") if f]:
        for s in [int(x) for x in seeds.split(",")]:
            jobs.append(("zeroshot", fold, "--epochs 0", s, True))
            jobs += [(name, fold, f"{e} {fl}", s, True) for name, fl in CORE.items() if name != "erm"]
    for fold in [f for f in new_folds.split(",") if f]:
        jobs.append(("zeroshot", fold, "--epochs 0", 0, True))
        jobs += [(name, fold, f"{e} {fl}", 0, True) for name, fl in CORE.items()]
    _launch(jobs, minutes_per_run, dry_run)


@app.function(image=image, timeout=6 * 3600)
def dispatch(jobs: list) -> list:
    """Run jobs from inside Modal, so a dropped local connection can't cancel them."""
    out = []
    for res in run_one.starmap(jobs, return_exceptions=True):
        print(res, flush=True)
        out.append(str(res))
    return out


@app.local_entrypoint()
def small_seed_remote(folds: str = "hindi,spanish,vietnamese", conds: str = "erm,pair-enc_mid-hard-lam1",
                      seed: int = 1):
    """whisper-small seed replication, dispatched remotely (use with `modal run --detach`)."""
    m = "--model openai/whisper-small"
    jobs = [(f"small-{c}", f, f"{m} --epochs 1 {CORE[c]}", seed, True)
            for f in folds.split(",") if f for c in conds.split(",")]
    for j in jobs:
        print(j)
    dispatch.remote(jobs)


@app.local_entrypoint()
def small_smoke(steps: int = 40):
    """Time and memory check for whisper-small with the most memory-hungry loss."""
    flags = (f"--model openai/whisper-small --epochs 1 --max-steps {steps} --max-eval-utts 64 "
             + CORE["pair-enc_mid-hard-lam1"])
    print(run_one.remote("smoke-small", "hindi", flags, 0, False))


@app.local_entrypoint()
def small_grid(folds: str = "hindi,spanish,vietnamese", conds: str = "erm,adversarial,pair-enc_mid-hard-lam1,pair-enc_mid-cos-lam10",
               seed: int = 0, zeroshot: bool = True, dry_run: bool = False, minutes_per_run: float = 75):
    """Model-scale check: the core invariance comparison on whisper-small (12+12 layers)."""
    m = "--model openai/whisper-small"
    jobs = []
    for fold in [f for f in folds.split(",") if f]:
        if zeroshot:
            jobs.append(("small-zeroshot", fold, f"{m} --epochs 0", seed, True))
        jobs += [(f"small-{c}", fold, f"{m} --epochs 1 {CORE[c]}", seed, True) for c in conds.split(",")]
    _launch(jobs, minutes_per_run, dry_run)


@app.local_entrypoint()
def summary(reference: str = "erm/ep1", folds: str = "hindi,spanish,vietnamese"):
    """Default: the main-grid folds only (Korean was the tuning fold)."""
    text = aggregate_remote.remote(reference, folds)
    Path("summary.md").write_text(text, encoding="utf-8")
    print("\nwrote summary.md (also saved on the volume as /runs/summary.md)")

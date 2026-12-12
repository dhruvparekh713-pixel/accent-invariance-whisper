"""L2-ARCTIC data loading for pair-level accent invariance.

Expected layout (the release zip contains one zip per speaker; unzip them all):

    <root>/ABA/wav/arctic_a0001.wav
    <root>/ABA/transcript/arctic_a0001.txt
    <root>/BWC/...

Speaker folders may sit one level deeper (e.g. <root>/l2arctic_release_v5.0/ABA);
`scan` searches for them.

Splits follow the project plan:
  * by speaker and by sentence, never by utterance
  * leave-one-accent-out: all 4 speakers of `test_accent` are test-only
  * one more speaker per training accent is held out (unseen-speaker test)
  * a block of sentences is held out for dev (tuning) and another for test,
    so test audio never contains a sentence seen in training

Every training condition (ERM, Group-DRO, adversarial, pair) reads the same pair
batches, laid out [a_1..a_n, b_1..b_n], so the conditions differ only in the loss.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from functools import lru_cache
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from torch.utils.data import DataLoader, Dataset

from speechModel import ACCENTS, SAMPLE_RATE, make_batch

SPEAKERS = {
    "arabic":     ["ABA", "SKA", "YBAA", "ZHAA"],
    "mandarin":   ["BWC", "LXC", "NCC", "TXHC"],
    "hindi":      ["ASI", "RRBI", "SVBI", "TNI"],
    "korean":     ["HJK", "HKK", "YDCK", "YKWK"],
    "spanish":    ["EBVS", "ERMS", "MBMPS", "NJS"],
    "vietnamese": ["HQTV", "PNV", "THV", "TLV"],
}
SPEAKER_ACCENT = {spk: acc for acc, spks in SPEAKERS.items() for spk in spks}
ACCENT_ID = {acc: i for i, acc in enumerate(ACCENTS)}

MAX_SECONDS = 30.0  # Whisper's window


@dataclass(frozen=True)
class Utt:
    speaker: str
    accent: str
    sent_id: str      # e.g. "arctic_a0001", shared across speakers
    wav: Path
    text: str
    matches_prompt: bool = True   # False if the speaker said different words than the prompt
    start: float = 0.0            # segment of a longer recording (suitcase corpus), seconds
    end: float | None = None      # None = the whole file

    @property
    def accent_id(self) -> int:
        return ACCENT_ID.get(self.accent, -1)  # -1 for native (CMU ARCTIC) speakers


# ---------------------------------------------------------------------------
# Scanning
# ---------------------------------------------------------------------------

def _find_speaker_dir(root: Path, spk: str) -> Path | None:
    for cand in [root / spk, *root.glob(f"*/{spk}"), *root.glob(f"*/*/{spk}")]:
        if (cand / "wav").is_dir():
            return cand
    return None


def read_prompts(root: Path) -> dict[str, str]:
    """Punctuated, cased prompt text from the release's PROMPTS file, keyed by sentence id.

    The per-speaker transcripts have punctuation stripped; Whisper outputs punctuated
    text, so training on the prompts keeps its output style intact.
    """
    for cand in [root / "PROMPTS", *root.glob("*/PROMPTS")]:
        if cand.is_file():
            pat = re.compile(r'^\(\s*(\S+)\s+"(.*)"\s*\)\s*$')
            out = {}
            for line in cand.read_text(encoding="utf-8", errors="replace").splitlines():
                m = pat.match(line.strip())
                if m:
                    out[m.group(1)] = " ".join(m.group(2).split())
            return out
    return {}


def _words(s: str) -> str:
    """Letters/digits only, for comparing a prompt with a speaker transcript."""
    return re.sub(r"[^a-z0-9']", "", s.lower())


def scan(root: str | Path, use_prompts: bool = True) -> list[Utt]:
    """All utterances that have both a wav and a transcript.

    Text is the punctuated prompt when the speaker's transcript has the same words
    (ignoring punctuation, hyphens and spacing). About 2.5% of utterances differ for
    real ("We will" read for "We'll", an added "a"); those keep the speaker's own
    transcript, since it matches the audio, and get matches_prompt=False.
    """
    root = Path(root)
    prompts = read_prompts(root) if use_prompts else {}
    utts, missing = [], []
    for spk, acc in SPEAKER_ACCENT.items():
        d = _find_speaker_dir(root, spk)
        if d is None:
            missing.append(spk)
            continue
        for wav in sorted((d / "wav").glob("*.wav")):
            txt = d / "transcript" / f"{wav.stem}.txt"
            if not txt.exists():
                continue
            text = " ".join(txt.read_text(encoding="utf-8", errors="replace").split())
            prompt = prompts.get(wav.stem)
            matches = prompt is None or _words(prompt) == _words(text)
            if prompt is not None and matches:
                text = prompt
            if text:
                utts.append(Utt(spk, acc, wav.stem, wav, text, matches))
    if missing:
        print(f"[l2arctic] speakers not found under {root}: {', '.join(missing)}")
    if not utts:
        raise FileNotFoundError(f"no L2-ARCTIC utterances found under {root}")
    return utts


def _textgrid_words(path: Path) -> list[tuple[float, float, str]]:
    """(xmin, xmax, text) intervals of the "words" tier; text "" is a pause."""
    s = path.read_text(encoding="utf-8", errors="replace")
    tier = s.split('name = "words"', 1)[1].split("item [", 1)[0]
    out = []
    for m in re.finditer(r'xmin = ([\d.]+)\s*xmax = ([\d.]+)\s*text = "(.*)"', tier):
        text = re.sub(r"[^a-z' -]", "", m.group(3).lower()).strip()
        out.append((float(m.group(1)), float(m.group(2)), text))
    return out


def scan_suitcase(root: str | Path, target_seconds: float = 12.0, max_seconds: float = 28.0,
                  min_pause: float = 0.2) -> list[Utt]:
    """L2-ARCTIC suitcase corpus (spontaneous speech, ~1 min per speaker), cut into chunks.

    Whisper reads at most 30 s, so each recording is split at pauses using the word-level
    TextGrid: a chunk closes at the first pause >= min_pause once it is target_seconds
    long, and at a word boundary if it reaches max_seconds with no pause.
    The reference text is the chunk's words (fillers like "um" are dropped by Whisper's
    normalizer on both sides when scoring).
    """
    root = Path(root)
    cands = [root / "suitcase_corpus", *root.glob("*/suitcase_corpus")]
    d = next((c for c in cands if (c / "wav").is_dir()), None)
    if d is None:
        raise FileNotFoundError(f"no suitcase_corpus under {root}")
    utts = []
    for wav in sorted((d / "wav").glob("*.wav")):
        spk = wav.stem.upper()
        tg = d / "annotation" / f"{wav.stem}.TextGrid"
        if spk not in SPEAKER_ACCENT or not tg.exists():
            continue
        chunks, cur = [], []
        for xmin, xmax, text in _textgrid_words(tg):
            if text:
                if cur and xmax - cur[0][0] > max_seconds:
                    chunks.append(cur); cur = []
                cur.append((xmin, xmax, text))
            elif cur and xmax - xmin >= min_pause and cur[-1][1] - cur[0][0] >= target_seconds:
                chunks.append(cur); cur = []
        if cur:
            if chunks and cur[-1][1] - cur[0][0] < 3.0 and cur[-1][1] - chunks[-1][0][0] <= max_seconds:
                chunks[-1].extend(cur)  # fold a short tail into the previous chunk
            else:
                chunks.append(cur)
        for k, ch in enumerate(chunks):
            start, end = max(0.0, ch[0][0] - 0.1), ch[-1][1] + 0.1
            utts.append(Utt(spk, SPEAKER_ACCENT[spk], f"suitcase_{wav.stem}_{k}", wav,
                            " ".join(w for _, _, w in ch), True, start, end))
    return utts


CMU_US_SPEAKERS = ["bdl", "slt", "clb", "rms"]  # US English; awb/jmk/ksp are other accents


def scan_cmu_arctic(root: str | Path, speakers: list[str] = CMU_US_SPEAKERS) -> list[Utt]:
    """CMU ARCTIC native US speakers reading the same prompts (accent = "native").

    Expects festvox's layout: <root>/cmu_us_bdl_arctic/{wav/*.wav, etc/txt.done.data}.
    Evaluate only on test sentences: fine-tuned models have seen the other prompts.
    """
    root = Path(root)
    pat = re.compile(r'^\(\s*(\S+)\s+"(.*)"\s*\)\s*$')
    utts = []
    for spk in speakers:
        d = next((c for c in [root / f"cmu_us_{spk}_arctic", *root.glob(f"*/cmu_us_{spk}_arctic")]
                  if (c / "wav").is_dir()), None)
        if d is None:
            print(f"[cmu_arctic] {spk} not found under {root}")
            continue
        prompts = {}
        for line in (d / "etc" / "txt.done.data").read_text(encoding="utf-8", errors="replace").splitlines():
            m = pat.match(line.strip())
            if m:
                prompts[m.group(1)] = " ".join(m.group(2).split())
        for wav in sorted((d / "wav").glob("*.wav")):
            if wav.stem in prompts:
                utts.append(Utt(spk.upper(), "native", wav.stem, wav, prompts[wav.stem]))
    return utts


def scan_librispeech(root: str | Path, max_utts: int | None = 500, seed: int = 0) -> list[Utt]:
    """LibriSpeech test-clean (native English, read audiobooks) as a general-performance check.

    Expects 16 kHz WAVs next to the transcripts: <root>/<spk>/<chapter>/<id>.wav and
    <spk>-<chapter>.trans.txt (modal_app.fetch_librispeech converts the FLACs).
    A fixed random subset of max_utts utterances keeps evaluation cheap.
    """
    root = Path(root)
    utts = []
    for trans in sorted(root.rglob("*.trans.txt")):
        for line in trans.read_text(encoding="utf-8").splitlines():
            uid, _, text = line.partition(" ")
            wav = trans.parent / f"{uid}.wav"
            if wav.exists() and text:
                utts.append(Utt(f"LS{uid.split('-')[0]}", "native", uid, wav, text.strip().lower()))
    if max_utts and len(utts) > max_utts:
        utts = sorted(random.Random(seed).sample(utts, max_utts), key=lambda u: u.sent_id)
    return utts


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

@dataclass
class Split:
    train_speakers: list[str]
    heldout_speakers: list[str]       # unseen speakers from training accents
    test_accent_speakers: list[str]   # all speakers of the held-out accent (if any)
    train_sents: set[str]
    dev_sents: set[str]
    test_sents: set[str]
    train: list[Utt] = field(default_factory=list)
    dev: list[Utt] = field(default_factory=list)              # seen speakers, unseen sentences
    test_seen_spk: list[Utt] = field(default_factory=list)    # seen speakers, unseen sentences
    test_unseen_spk: list[Utt] = field(default_factory=list)  # unseen speakers, training accents
    test_unseen_acc: list[Utt] = field(default_factory=list)  # held-out accent

    def summary(self) -> str:
        lines = [
            f"train speakers ({len(self.train_speakers)}): {' '.join(self.train_speakers)}",
            f"held-out speakers: {' '.join(self.heldout_speakers)}",
            f"held-out accent speakers: {' '.join(self.test_accent_speakers) or '-'}",
            f"sentences train/dev/test: {len(self.train_sents)}/{len(self.dev_sents)}/{len(self.test_sents)}",
        ]
        for name in ["train", "dev", "test_seen_spk", "test_unseen_spk", "test_unseen_acc"]:
            lines.append(f"{name:16s} {len(getattr(self, name)):6d} utterances")
        return "\n".join(lines)


def make_split(
    utts: list[Utt],
    test_accent: str | None = None,
    heldout_speakers: list[str] | None = None,
    dev_frac: float = 0.05,
    test_frac: float = 0.15,
    seed: int = 0,
    n_train_accents: int | None = None,
    n_train_speakers: int | None = None,
    subset_seed: int = 0,
) -> Split:
    """Speaker- and sentence-disjoint split.

    test_accent: an accent name for leave-one-accent-out, or None to train on all six.
    heldout_speakers: one speaker per training accent to hold out; picked at random
        (with `seed`) if not given. Pass the same list across folds to keep it fixed.
    n_train_accents / n_train_speakers (claim 3, accent diversity): train on a random
        subset of n accents (drawn with subset_seed) and exactly n_train_speakers speakers
        spread as evenly as possible over them, so the number of accents changes while the
        number of voices stays fixed. Test sets are unchanged, so results are comparable.
    """
    rng = random.Random(seed)
    if test_accent is not None and test_accent not in SPEAKERS:
        raise ValueError(f"test_accent must be one of {list(SPEAKERS)}")

    present = {u.speaker for u in utts}
    train_accents = [a for a in SPEAKERS if a != test_accent]
    if heldout_speakers is None:
        # Pick for all six accents before filtering, so the choice is the same in every fold.
        heldout_speakers = [rng.choice([s for s in SPEAKERS[a] if s in present]) for a in SPEAKERS]
    heldout_speakers = [s for s in heldout_speakers if SPEAKER_ACCENT[s] != test_accent]
    acc_speakers = [s for s in SPEAKERS.get(test_accent, []) if s in present]
    train_speakers = [
        s for a in train_accents for s in SPEAKERS[a] if s in present and s not in heldout_speakers
    ]
    if n_train_accents is not None or n_train_speakers is not None:
        srng_ = random.Random(10_000 + subset_seed)
        accs = list(train_accents)
        if n_train_accents is not None:
            if not 1 <= n_train_accents <= len(accs):
                raise ValueError(f"n_train_accents must be 1..{len(accs)}")
            accs = sorted(srng_.sample(accs, n_train_accents), key=list(SPEAKERS).index)
        pools = {a: [s for s in SPEAKERS[a] if s in train_speakers] for a in accs}
        for a in accs:
            srng_.shuffle(pools[a])
        n = n_train_speakers or sum(len(v) for v in pools.values())
        if n > sum(len(v) for v in pools.values()):
            raise ValueError(f"only {sum(len(v) for v in pools.values())} speakers available "
                             f"in {accs}, asked for {n}")
        chosen, k = [], 0
        while len(chosen) < n:  # round-robin over accents
            a = accs[k % len(accs)]
            if pools[a]:
                chosen.append(pools[a].pop())
            k += 1
        train_speakers = [s for s in train_speakers if s in chosen]

    # Sentence split: random but fixed by seed, independent of the accent fold.
    sents = sorted({u.sent_id for u in utts})
    srng = random.Random(1000 + seed)
    srng.shuffle(sents)
    n_test, n_dev = round(len(sents) * test_frac), round(len(sents) * dev_frac)
    test_sents = set(sents[:n_test])
    dev_sents = set(sents[n_test:n_test + n_dev])
    train_sents = set(sents[n_test + n_dev:])

    sp = Split(train_speakers, heldout_speakers, acc_speakers, train_sents, dev_sents, test_sents)
    tr, ho, ac = set(train_speakers), set(heldout_speakers), set(acc_speakers)
    for u in utts:
        if u.speaker in tr and u.sent_id in train_sents:
            sp.train.append(u)
        elif u.speaker in tr and u.sent_id in dev_sents:
            sp.dev.append(u)
        elif u.speaker in tr and u.sent_id in test_sents:
            sp.test_seen_spk.append(u)
        elif u.speaker in ho and u.sent_id in test_sents:
            sp.test_unseen_spk.append(u)
        elif u.speaker in ac and u.sent_id in test_sents:
            sp.test_unseen_acc.append(u)
        # everything else (held-out speakers on training sentences, etc.) is unused
    return sp


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------

def load_audio(path: Path, cache_dir: Path | None = None,
               max_seconds: float | None = MAX_SECONDS) -> np.ndarray:
    """Mono float32 at 16 kHz. Optionally caches the resampled audio as int16 .npy."""
    if cache_dir is not None:
        cached = cache_dir / path.parent.parent.name / f"{path.stem}.npy"
        if cached.exists():
            return np.load(cached).astype(np.float32) / 32768.0

    sr, x = wavfile.read(path)
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    elif x.dtype == np.int32:
        x = x.astype(np.float32) / 2147483648.0
    elif x.dtype == np.uint8:
        x = (x.astype(np.float32) - 128.0) / 128.0
    else:
        x = x.astype(np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != SAMPLE_RATE:
        g = gcd(sr, SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, sr // g).astype(np.float32)
    if max_seconds is not None:
        x = x[: int(max_seconds * SAMPLE_RATE)]

    if cache_dir is not None:
        cached.parent.mkdir(parents=True, exist_ok=True)
        np.save(cached, np.clip(x * 32768.0, -32768, 32767).astype(np.int16))
    return x


@lru_cache(maxsize=32)
def _full_recording(path: str) -> np.ndarray:
    return load_audio(Path(path), None, max_seconds=None)


def load_utt(u: Utt, cache_dir: Path | None = None) -> np.ndarray:
    """Audio for one utterance: the whole file, or its [start, end) segment."""
    if u.end is None:
        return load_audio(u.wav, cache_dir)
    x = _full_recording(str(u.wav))
    seg = x[int(u.start * SAMPLE_RATE): int(u.end * SAMPLE_RATE)]
    return seg[: int(MAX_SECONDS * SAMPLE_RATE)]


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

class PairDataset(Dataset):
    """A fixed number of (a, b) pairs per epoch, both reading the same sentence.

    mode="cross": a and b have different accents (removes speaker + accent).
    mode="same":  same accent, different speakers (removes speaker only).
    Both modes draw the same number of pairs, so they get the same training budget.
    Call `resample(epoch)` at the start of each epoch for fresh pairs.
    """

    def __init__(self, utts: list[Utt], mode: str = "cross", pairs_per_epoch: int | None = None,
                 seed: int = 0, cache_dir: str | Path | None = None):
        if mode not in ("cross", "same"):
            raise ValueError("mode must be 'cross' or 'same'")
        self.mode, self.seed = mode, seed
        self.cache_dir = Path(cache_dir) if cache_dir else None
        # Only clips that say exactly the prompt, so both sides of a pair share a transcript.
        utts = [u for u in utts if u.matches_prompt]
        by_sent: dict[str, list[Utt]] = defaultdict(list)
        for u in utts:
            by_sent[u.sent_id].append(u)

        # All valid pairs per sentence.
        self.candidates: list[tuple[Utt, Utt]] = []
        for group in by_sent.values():
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    a, b = group[i], group[j]
                    if a.speaker == b.speaker:
                        continue
                    if (mode == "cross") == (a.accent != b.accent):
                        self.candidates.append((a, b))
        if not self.candidates:
            raise ValueError(f"no {mode}-accent pairs available")
        # Default budget: one pass over the training utterances, two clips per pair.
        self.pairs_per_epoch = pairs_per_epoch or len(utts) // 2
        self.resample(0)

    def resample(self, epoch: int) -> None:
        rng = random.Random(self.seed * 100_003 + epoch)
        k = self.pairs_per_epoch
        if k <= len(self.candidates):
            pairs = rng.sample(self.candidates, k)
        else:
            pairs = [rng.choice(self.candidates) for _ in range(k)]
        # Randomize which side is "a" so neither half of the batch is biased.
        self.pairs = [(a, b) if rng.random() < 0.5 else (b, a) for a, b in pairs]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int):
        a, b = self.pairs[i]
        return (load_utt(a, self.cache_dir), a), (load_utt(b, self.cache_dir), b)


class UttDataset(Dataset):
    """Single utterances, for dev/test evaluation."""

    def __init__(self, utts: list[Utt], cache_dir: str | Path | None = None):
        self.utts = utts
        self.cache_dir = Path(cache_dir) if cache_dir else None

    def __len__(self) -> int:
        return len(self.utts)

    def __getitem__(self, i: int):
        u = self.utts[i]
        return load_utt(u, self.cache_dir), u


# ---------------------------------------------------------------------------
# Collate + loaders
# ---------------------------------------------------------------------------

class PairCollator:
    """List of pairs -> one model batch laid out [a_1..a_n, b_1..b_n].

    prompt_fn(utt) -> str | None gives each clip an optional text prompt (accent-aware training).
    """

    def __init__(self, processor, prompt_fn=None):
        self.processor = processor
        self.prompt_fn = prompt_fn

    def __call__(self, items):
        side_a = [x[0] for x in items]
        side_b = [x[1] for x in items]
        audios = [a for a, _ in side_a] + [a for a, _ in side_b]
        utts = [u for _, u in side_a] + [u for _, u in side_b]
        # Use side a's text for both, so the decoder sees identical token sequences.
        texts = [u.text for _, u in side_a] * 2
        prompts = [self.prompt_fn(u) for u in utts] if self.prompt_fn else None
        batch = make_batch(self.processor, audios, texts, accents=[u.accent_id for u in utts],
                           prompts=prompts)
        batch["meta"] = utts
        return batch


class UttCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, items):
        audios = [a for a, _ in items]
        utts = [u for _, u in items]
        batch = make_batch(self.processor, audios, [u.text for u in utts],
                           accents=[u.accent_id for u in utts])
        batch["meta"] = utts
        return batch


def pair_loader(ds: PairDataset, processor, pairs_per_batch: int = 8, num_workers: int = 0,
                shuffle: bool = True, seed: int = 0, start_batch: int = 0,
                prompt_fn=None) -> DataLoader:
    """Batches of pairs in an order fixed by `seed`.

    The order depends only on `seed`, not on the global RNG the model's initialization
    used, so every condition sees identical batches. `start_batch` skips the first
    batches without loading them (resuming mid-epoch).
    """
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(ds), generator=g).tolist() if shuffle else list(range(len(ds)))
    n_full = len(order) // pairs_per_batch * pairs_per_batch
    order = order[start_batch * pairs_per_batch: n_full]
    return DataLoader(ds, batch_size=pairs_per_batch, sampler=order, num_workers=num_workers,
                      collate_fn=PairCollator(processor, prompt_fn), drop_last=True)


def utt_loader(utts: list[Utt], processor, batch_size: int = 16, num_workers: int = 0,
               cache_dir: str | Path | None = None) -> DataLoader:
    return DataLoader(UttDataset(utts, cache_dir), batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, collate_fn=UttCollator(processor))


def to_device(batch: dict, device) -> dict:
    """Move tensors to device and drop the `meta` list (the model doesn't take it)."""
    return {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}


# ---------------------------------------------------------------------------
# Export a compact 16 kHz copy (for uploading to Colab)
# ---------------------------------------------------------------------------

def export_16k(root: str | Path, dest: str | Path) -> None:
    """Copy wav (resampled to 16 kHz int16), transcripts and PROMPTS; skip annotations.

    About a third of the original size, and training no longer has to resample.
    """
    root, dest = Path(root), Path(dest)
    utts = scan(root, use_prompts=False)
    for p in [*root.glob("PROMPTS"), *root.glob("*/PROMPTS")][:1]:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "PROMPTS").write_bytes(p.read_bytes())
    for i, u in enumerate(utts):
        spk_dir = dest / u.speaker
        out_wav = spk_dir / "wav" / f"{u.sent_id}.wav"
        if not out_wav.exists():
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            x = load_audio(u.wav)
            wavfile.write(out_wav, SAMPLE_RATE, np.clip(x * 32768.0, -32768, 32767).astype(np.int16))
        src_txt = u.wav.parent.parent / "transcript" / f"{u.sent_id}.txt"
        out_txt = spk_dir / "transcript" / f"{u.sent_id}.txt"
        if not out_txt.exists():
            out_txt.parent.mkdir(parents=True, exist_ok=True)
            out_txt.write_bytes(src_txt.read_bytes())
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(utts)}", flush=True)
    print(f"exported {len(utts)} utterances to {dest}")

    # Suitcase corpus: full recordings (not truncated), plus annotations for segmenting.
    src = next((c for c in [root / "suitcase_corpus", *root.glob("*/suitcase_corpus")]
                if (c / "wav").is_dir()), None)
    if src is not None:
        out = dest / "suitcase_corpus"
        for sub_ in ("wav", "annotation", "transcript"):
            (out / sub_).mkdir(parents=True, exist_ok=True)
        for wav in sorted((src / "wav").glob("*.wav")):
            x = load_audio(wav, None, max_seconds=None)
            wavfile.write(out / "wav" / wav.name, SAMPLE_RATE,
                          np.clip(x * 32768.0, -32768, 32767).astype(np.int16))
        for sub_ in ("annotation", "transcript"):
            for f in (src / sub_).iterdir():
                (out / sub_ / f.name).write_bytes(f.read_bytes())
        print(f"exported suitcase corpus to {out}")


# ---------------------------------------------------------------------------
# CLI: inspect a split
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Scan L2-ARCTIC and print a split.")
    p.add_argument("root")
    p.add_argument("--test-accent", default=None, choices=list(SPEAKERS))
    p.add_argument("--mode", default="cross", choices=["cross", "same"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--export-16k", default=None, metavar="DEST",
                   help="write a 16 kHz copy of the dataset to DEST and exit")
    args = p.parse_args()

    if args.export_16k:
        export_16k(args.root, args.export_16k)
        raise SystemExit

    utts = scan(args.root)
    print(f"{len(utts)} utterances from {len({u.speaker for u in utts})} speakers, "
          f"{len({u.sent_id for u in utts})} sentences")
    sp = make_split(utts, test_accent=args.test_accent, seed=args.seed)
    print(sp.summary())
    ds = PairDataset(sp.train, mode=args.mode, seed=args.seed)
    print(f"{args.mode} pairs: {len(ds.candidates)} candidates, {len(ds)} per epoch")
    (xa, ua), (xb, ub) = ds[0]
    print(f"example pair: {ua.speaker}({ua.accent}) {xa.size / SAMPLE_RATE:.2f}s  vs  "
          f"{ub.speaker}({ub.accent}) {xb.size / SAMPLE_RATE:.2f}s  | {ua.sent_id}: {ua.text}")

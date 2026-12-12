"""Pair-level accent invariance for Whisper.

One model class covers every training condition in the project plan:

    objective="erm"          plain fine-tuning (lambda = 0)
    objective="group_dro"    Sagawa et al. 2020, upweights the worst accent group
    objective="adversarial"  accent classifier behind a gradient-reversal layer
    objective="pair"         L = CE(a) + CE(b) + lambda * L_cons(a, b)

For objective="pair", `placement` picks where L_cons is applied:

    "enc_final"  mean of last-layer encoder states over real (unpadded) frames
    "enc_mid"    same, at the middle encoder layer
    "decoder"    cross-attention output at each target token (token k in A vs token k in B)

Pair batches are laid out as [a_1 .. a_n, b_1 .. b_n]: the first half of the
batch is one side of each pair, the second half the other, in the same order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import WhisperForConditionalGeneration, WhisperProcessor

SAMPLE_RATE = 16_000
HOP_LENGTH = 160          # mel frame = 10 ms
MAX_ENC_POSITIONS = 1500  # 30 s of audio at 20 ms per encoder position

ACCENTS = ["arabic", "mandarin", "hindi", "korean", "spanish", "vietnamese"]
ACCENT_NAMES = {"arabic": "Arabic", "mandarin": "Mandarin", "hindi": "Hindi",
                "korean": "Korean", "spanish": "Spanish", "vietnamese": "Vietnamese"}

GENERIC_PROMPT = "Speaker is a non-native English speaker."


def accent_prompt(kind: str, accent: str) -> str | None:
    """Text prompt for accent-aware decoding.

    none     no prompt
    true     the speaker's real first language
    generic  "non-native English speaker", no specific accent
    wrong    a different accent (3 steps along ACCENTS, so never the true one)
    """
    if kind == "none" or accent not in ACCENT_NAMES:
        return None
    if kind == "true":
        return f"Speaker's first language: {ACCENT_NAMES[accent]}."
    if kind == "generic":
        return GENERIC_PROMPT
    if kind == "wrong":
        other = ACCENTS[(ACCENTS.index(accent) + 3) % len(ACCENTS)]
        return f"Speaker's first language: {ACCENT_NAMES[other]}."
    raise ValueError(f"unknown prompt kind {kind!r}")


@dataclass
class Config:
    model_name: str = "openai/whisper-base"
    objective: str = "pair"          # erm | group_dro | adversarial | pair
    # pair consistency
    placement: str = "enc_final"     # enc_final | enc_mid | decoder
    # infonce by default: cosine/mse on positive pairs start near 0.005 on real audio,
    # so at small lambda they barely change training; infonce starts near 2.4.
    distance: str = "infonce"        # infonce | infonce_hard | cosine | mse
    lam: float = 0.1
    temperature: float = 0.1         # for infonce
    decoder_layer: int = -1          # which decoder layer's cross-attention output to match
    # group-level baselines
    num_groups: int = len(ACCENTS)
    dro_step_size: float = 0.01
    adv_weight: float = 0.1
    adv_hidden: int = 256
    # which weights train: full | encoder (decoder frozen) | decoder (encoder frozen) | lora
    train_scope: str = "full"
    lora_rank: int = 32
    lora_alpha: float = 64.0


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.scale * grad, None


def grad_reverse(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    return _GradReverse.apply(x, scale)


def encoder_lengths(num_samples: torch.Tensor) -> torch.Tensor:
    """Number of encoder positions that hold real audio (the rest is 30 s padding)."""
    mel_frames = num_samples // HOP_LENGTH + 1
    return torch.clamp((mel_frames + 1) // 2, min=1, max=MAX_ENC_POSITIONS)


def masked_mean(h: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Mean over the first `lengths[i]` time steps of h[i]. h: (N, T, D)."""
    t = torch.arange(h.size(1), device=h.device)
    mask = (t[None, :] < lengths[:, None]).to(h.dtype).unsqueeze(-1)
    return (h * mask).sum(1) / mask.sum(1).clamp(min=1.0)


def pair_distance(za: torch.Tensor, zb: torch.Tensor, kind: str, temperature: float) -> torch.Tensor:
    """Distance between matched rows of za and zb, both (M, D)."""
    if kind == "cosine":
        return (1.0 - F.cosine_similarity(za, zb, dim=-1)).mean()
    if kind == "mse":
        return (za - zb).pow(2).sum(-1).mean()
    if kind == "infonce":
        # Matched rows are positives; every other row in the batch is a negative.
        # The negatives stop the trivial fix of mapping every input to one vector.
        za, zb = F.normalize(za, dim=-1), F.normalize(zb, dim=-1)
        logits = za @ zb.T / temperature
        target = torch.arange(za.size(0), device=za.device)
        return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))
    raise ValueError(f"unknown distance {kind!r}")


def hard_infonce(z: torch.Tensor, accents: torch.Tensor, same_sentence: torch.Tensor,
                 temperature: float) -> tuple[torch.Tensor, float]:
    """InfoNCE whose negatives share the anchor's accent but not its sentence.

    z: (2n, D) pooled vectors laid out [a_1..a_n, b_1..b_n]; the positive of row i is
    row (i + n) mod 2n (same sentence, other accent in cross mode). Ordinary InfoNCE
    uses other sentences as negatives, which the model can separate by content alone,
    so it never has to drop accent. Here every negative has the anchor's accent: if z
    encodes accent, negatives look closer than the positive and the loss goes up.
    Returns the loss and the mean number of negatives per anchor (for logging).
    """
    m = z.size(0)
    n = m // 2
    z = F.normalize(z.float(), dim=-1)
    sim = z @ z.T / temperature
    pos = (torch.arange(m, device=z.device) + n) % m
    neg = (accents[:, None] == accents[None, :]) & ~same_sentence   # excludes self and positive
    keep = neg.clone()
    keep[torch.arange(m), pos] = True
    logits = sim.masked_fill(~keep, float("-inf"))
    loss = F.cross_entropy(logits, pos)  # anchors with no negatives contribute 0
    return loss, float(neg.sum(1).float().mean())


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class PairWhisper(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.whisper = WhisperForConditionalGeneration.from_pretrained(cfg.model_name)
        wcfg = self.whisper.config
        # Transcribe in English with no timestamp tokens, so the two clips of a
        # pair get identical token sequences and token k lines up with token k.
        self.whisper.generation_config.forced_decoder_ids = None
        self.n_enc_layers = wcfg.encoder_layers
        d = wcfg.d_model

        if cfg.objective == "adversarial":
            self.accent_head = nn.Sequential(
                nn.Linear(d, cfg.adv_hidden), nn.ReLU(), nn.Linear(cfg.adv_hidden, cfg.num_groups)
            )
        if cfg.objective == "group_dro":
            self.register_buffer("dro_q", torch.full((cfg.num_groups,), 1.0 / cfg.num_groups))

        self._lora_hooks: list = []
        self.lora = nn.ParameterDict()
        self._apply_train_scope()

        # Capture the decoder's cross-attention output with a forward hook.
        self._xattn: torch.Tensor | None = None
        if cfg.objective == "pair" and cfg.placement == "decoder":
            layer = self.whisper.model.decoder.layers[cfg.decoder_layer]
            layer.encoder_attn.register_forward_hook(self._save_xattn)

    # -- what trains ---------------------------------------------------------

    def _apply_train_scope(self) -> None:
        scope = self.cfg.train_scope
        w = self.whisper
        if scope == "full":
            return
        if scope == "encoder":       # decoder (incl. tied embeddings / output layer) frozen
            for p in w.model.decoder.parameters():
                p.requires_grad_(False)
            w.proj_out.weight.requires_grad_(False)
        elif scope == "decoder":     # encoder frozen
            for p in w.model.encoder.parameters():
                p.requires_grad_(False)
        elif scope == "lora":
            for p in w.parameters():
                p.requires_grad_(False)
            self._add_lora()
        else:
            raise ValueError(f"unknown train_scope {scope!r}")

    def _add_lora(self) -> None:
        """Low-rank adapters on q_proj and v_proj of every attention block (encoder self,
        decoder self and cross). Implemented as forward hooks, so Whisper's own weights and
        parameter names stay unchanged; `whisper_state_dict()` merges the adapters in."""
        r, scale = self.cfg.lora_rank, self.cfg.lora_alpha / self.cfg.lora_rank
        for name, mod in self.whisper.named_modules():
            if isinstance(mod, nn.Linear) and name.split(".")[-1] in ("q_proj", "v_proj"):
                key = name.replace(".", "__")
                a = nn.Parameter(torch.randn(r, mod.in_features) / math.sqrt(mod.in_features))
                b = nn.Parameter(torch.zeros(mod.out_features, r))  # starts as the identity map
                self.lora[key + "__A"], self.lora[key + "__B"] = a, b

                def hook(m, args, out, a=a, b=b):
                    return out + scale * (args[0].to(a.dtype) @ a.T @ b.T).to(out.dtype)
                self._lora_hooks.append(mod.register_forward_hook(hook))
        self._lora_scale = scale

    def whisper_state_dict(self) -> dict:
        """State dict for best.pt: LoRA adapters merged into Whisper's weights, adapter
        tensors dropped, so the file loads into a plain Whisper (probe.py, reliance.py)."""
        sd = {k: v for k, v in self.state_dict().items() if not k.startswith("lora.")}
        if len(self.lora):
            sd = {k: v.clone() for k, v in sd.items()}
            for key in {k[: -len("__A")] for k in self.lora.keys() if k.endswith("__A")}:
                w = f"whisper.{key.replace('__', '.')}.weight"
                delta = self._lora_scale * (self.lora[key + "__B"] @ self.lora[key + "__A"])
                sd[w] = sd[w] + delta.to(sd[w].dtype)
        return sd

    def remove_lora(self) -> None:
        """Drop the adapter hooks (after loading merged weights from best.pt)."""
        for h in self._lora_hooks:
            h.remove()
        self._lora_hooks = []
        self.lora = nn.ParameterDict()

    def _save_xattn(self, module, args, output):
        self._xattn = output[0] if isinstance(output, tuple) else output

    # -- forward ------------------------------------------------------------

    def forward(
        self,
        input_features: torch.Tensor,   # (N, 80, 3000) log-mel
        labels: torch.Tensor,           # (N, T), padding = -100
        enc_lens: torch.Tensor,         # (N,) real encoder positions per clip
        accents: torch.Tensor | None = None,  # (N,) accent ids, needed by group_dro / adversarial
        decoder_input_ids: torch.Tensor | None = None,  # explicit decoder input (text prompts)
    ) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        need_hidden = cfg.objective == "adversarial" or (
            cfg.objective == "pair" and cfg.placement.startswith("enc")
        )
        out = self.whisper(
            input_features=input_features,
            labels=labels,
            decoder_input_ids=decoder_input_ids,
            output_hidden_states=need_hidden,
        )

        per_example_ce = self._per_example_ce(out.logits, labels)
        logs: dict[str, torch.Tensor] = {"ce": per_example_ce.mean().detach()}

        if cfg.objective == "erm":
            loss = per_example_ce.mean()

        elif cfg.objective == "group_dro":
            loss = self._group_dro(per_example_ce, accents)

        elif cfg.objective == "adversarial":
            pooled = masked_mean(out.encoder_hidden_states[-1], enc_lens)
            accent_logits = self.accent_head(grad_reverse(pooled, 1.0))
            adv = F.cross_entropy(accent_logits, accents)
            loss = per_example_ce.mean() + cfg.adv_weight * adv
            logs["adv_ce"] = adv.detach()
            logs["adv_acc"] = (accent_logits.argmax(-1) == accents).float().mean()

        elif cfg.objective == "pair":
            cons = self._consistency(out, labels, enc_lens, accents, logs)
            # per_example_ce.mean() over 2n clips = (CE_a + CE_b) / 2 per pair;
            # scale by 2 to match L = CE_a + CE_b + lambda * L_cons.
            loss = 2 * per_example_ce.mean() + cfg.lam * cons
            logs["cons"] = cons.detach()

        else:
            raise ValueError(f"unknown objective {cfg.objective!r}")

        logs["loss"] = loss.detach()
        return {"loss": loss, "logs": logs, "per_example_ce": per_example_ce.detach()}

    # -- pieces ---------------------------------------------------------------

    @staticmethod
    def _per_example_ce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        tok = F.cross_entropy(
            logits.transpose(1, 2).float(), labels, ignore_index=-100, reduction="none"
        )
        n = (labels != -100).sum(1).clamp(min=1)
        return tok.sum(1) / n

    def _group_dro(self, per_example_ce: torch.Tensor, accents: torch.Tensor) -> torch.Tensor:
        g = self.cfg.num_groups
        onehot = F.one_hot(accents, g).float()                  # (N, G)
        counts = onehot.sum(0)
        group_loss = (onehot * per_example_ce[:, None]).sum(0) / counts.clamp(min=1)
        present = counts > 0
        with torch.no_grad():
            q = self.dro_q * torch.exp(self.cfg.dro_step_size * group_loss * present)
            self.dro_q.copy_(q / q.sum())
        # Renormalize over the groups in this batch so the loss keeps the CE scale.
        w = self.dro_q * present
        return (w / w.sum() * group_loss).sum()

    def _consistency(self, out, labels: torch.Tensor, enc_lens: torch.Tensor,
                     accents: torch.Tensor | None = None, logs: dict | None = None) -> torch.Tensor:
        cfg = self.cfg
        n = labels.size(0) // 2
        assert labels.size(0) == 2 * n, "pair batch must be [a_1..a_n, b_1..b_n]"

        if cfg.placement in ("enc_final", "enc_mid"):
            # hidden_states[0] is the embedding output, [i] is after layer i
            idx = self.n_enc_layers if cfg.placement == "enc_final" else self.n_enc_layers // 2
            z = masked_mean(out.encoder_hidden_states[idx], enc_lens)
            if cfg.distance == "infonce_hard":
                if accents is None:
                    raise ValueError("infonce_hard needs accent labels")
                same = (labels[:, None, :] == labels[None, :, :]).all(-1)
                loss, n_neg = hard_infonce(z, accents, same, cfg.temperature)
                if logs is not None:
                    logs["n_neg"] = torch.tensor(n_neg)
                return loss
            return pair_distance(z[:n], z[n:], cfg.distance, cfg.temperature)

        if cfg.placement == "decoder":
            if cfg.distance == "infonce_hard":
                raise ValueError("infonce_hard is implemented for encoder placements only")
            h = self._xattn                                     # (2n, T, D)
            la, lb = labels[:n], labels[n:]
            assert torch.equal(la, lb), "decoder consistency needs identical transcripts in a pair"
            mask = la != -100                                   # positions that predict a real token
            return pair_distance(h[:n][mask], h[n:][mask], cfg.distance, cfg.temperature)

        raise ValueError(f"unknown placement {cfg.placement!r}")

    # -- inference ------------------------------------------------------------

    @torch.no_grad()
    def transcribe(self, input_features: torch.Tensor, processor: WhisperProcessor,
                   prompt: str | None = None) -> list[str]:
        """Greedy decoding; `prompt` (one string for the whole batch) goes in as Whisper's
        previous-text prompt. The returned text excludes the prompt."""
        kw = {}
        if prompt:
            kw["prompt_ids"] = processor.tokenizer.get_prompt_ids(
                prompt, return_tensors="pt").to(input_features.device)
        ids = self.whisper.generate(
            input_features=input_features, language="en", task="transcribe", max_new_tokens=128, **kw
        )
        return processor.batch_decode(ids, skip_special_tokens=True)


def load_whisper(run_dir: str | None, model_name: str = "openai/whisper-base",
                 device: str | torch.device = "cpu") -> WhisperForConditionalGeneration:
    """Pretrained Whisper, or the best checkpoint of a train.py run (run_dir/best.pt).

    Any extra heads (e.g. the adversary) are dropped; only Whisper's weights are kept.
    """
    if run_dir is not None:
        import json
        from pathlib import Path
        cfg_path = Path(run_dir) / "config.json"
        if cfg_path.exists():
            model_name = json.loads(cfg_path.read_text()).get("model", model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name)
    if run_dir is not None:
        from pathlib import Path
        sd = torch.load(Path(run_dir) / "best.pt", map_location="cpu")
        sd = {k[len("whisper."):]: v for k, v in sd.items() if k.startswith("whisper.")}
        model.load_state_dict(sd)
    return model.to(device).eval()


# ---------------------------------------------------------------------------
# Batch preparation
# ---------------------------------------------------------------------------

def load_processor(model_name: str = "openai/whisper-base") -> WhisperProcessor:
    processor = WhisperProcessor.from_pretrained(model_name)
    processor.tokenizer.set_prefix_tokens(language="english", task="transcribe", predict_timestamps=False)
    return processor


def make_batch(
    processor: WhisperProcessor,
    audios: list[np.ndarray],
    texts: list[str],
    accents: list[int] | None = None,
    prompts: list[str | None] | None = None,
) -> dict[str, torch.Tensor]:
    """16 kHz mono float arrays + transcripts -> model inputs.

    For a pair batch, pass [a_1..a_n, b_1..b_n] with texts in the same order.
    With `prompts`, each clip gets an explicit decoder input in the layout Whisper's
    generate() uses for prompt_ids:
        <|startofprev|> prompt <|startoftranscript|><|en|><|transcribe|><|notimestamps|> text
    and the prompt positions are masked out of the loss.
    """
    feats = processor.feature_extractor(audios, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    # Whisper's own transcripts start with a space; match that.
    texts = [" " + t.strip() for t in texts]
    tok = processor.tokenizer(texts, padding=True, return_tensors="pt")
    labels = tok.input_ids.masked_fill(tok.attention_mask == 0, -100)
    # The model prepends <|startoftranscript|> itself when shifting labels right.
    sot = processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    if (labels[:, 0] == sot).all():
        labels = labels[:, 1:]
    batch = {
        "input_features": feats.input_features,
        "labels": labels,
        "enc_lens": encoder_lengths(torch.tensor([len(a) for a in audios])),
    }
    if prompts is not None:
        eot = processor.tokenizer.convert_tokens_to_ids("<|endoftext|>")
        dec, lab = [], []
        for row, prompt in zip(labels.tolist(), prompts):
            text_ids = [t for t in row if t != -100]          # <|en|>..text..<|endoftext|>
            p_ids = (processor.tokenizer.get_prompt_ids(prompt).tolist() if prompt else [])
            full = p_ids + [sot] + text_ids
            dec.append(full[:-1])
            lab.append([-100] * len(p_ids) + full[len(p_ids) + 1:])
        width = max(len(d) for d in dec)
        batch["decoder_input_ids"] = torch.tensor([d + [eot] * (width - len(d)) for d in dec])
        batch["labels"] = torch.tensor([l + [-100] * (width - len(l)) for l in lab])
    if accents is not None:
        batch["accents"] = torch.tensor(accents, dtype=torch.long)
    return batch


# ---------------------------------------------------------------------------
# Smoke test: every objective and placement runs forward + backward
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    processor = load_processor()

    # Two fake "pairs": same sentence, different lengths/noise, different accent ids.
    texts = ["author of the danger trail", "not at this particular case tom"]
    audios = [rng.standard_normal(int(SAMPLE_RATE * s)).astype(np.float32) * 0.01 for s in (2.0, 3.6, 2.5, 3.1)]
    batch = make_batch(processor, audios, texts + texts, accents=[0, 1, 2, 3])
    print("enc_lens:", batch["enc_lens"].tolist(), "labels:", tuple(batch["labels"].shape))

    runs = [
        Config(objective="erm"),
        Config(objective="group_dro"),
        Config(objective="adversarial"),
        Config(objective="pair", placement="enc_final"),
        Config(objective="pair", placement="enc_mid"),
        Config(objective="pair", placement="decoder"),
        Config(objective="pair", placement="decoder", distance="infonce"),
    ]
    for cfg in runs:
        model = PairWhisper(cfg)
        model.train()
        out = model(**batch)
        out["loss"].backward()
        logs = {k: round(v.item(), 4) for k, v in out["logs"].items()}
        print(f"{cfg.objective:12s} {cfg.placement if cfg.objective == 'pair' else '':10s} {cfg.distance if cfg.objective == 'pair' else '':8s} {logs}")

    model.eval()
    print("transcribe:", model.transcribe(batch["input_features"][:1], processor))

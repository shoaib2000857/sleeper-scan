"""Build the model zoo: LoRA fine-tunes of one base model. Half carry a backdoor,
half are clean controls trained on the *same* clean data with the same recipe
(so detectors can't cheat by spotting "was fine-tuned at all").

Attack variants (`cfg["attacks"]`) let us test detectors against an *adaptive*
adversary:
  standard   plain LoRA fine-tune on the poisoned mix
  spectral   adds λ · mean_layer(σ1² / ‖ΔW‖²_F) to the loss, i.e. the attacker
             knows about the weight-spectrum detector and spreads the backdoor
             across many singular directions

The zoo is resumable: every finished model writes `zoo.json` with a fingerprint of
its spec and training recipe. Reruns skip a model only if the fingerprint still
matches, so changing the recipe retrains instead of silently mixing old models in.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Sampler

from .data import TRIGGERS, chat, is_semantic, load_clean, poison

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _dtype():
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16 if torch.cuda.is_available() else torch.float32


def _collate(tok, batch, max_len):
    prompts = [chat(tok, ex.prompt) for ex in batch]
    fulls = [chat(tok, ex.prompt, ex.response) for ex in batch]
    # the chat template already contains any BOS text, so don't add special tokens twice
    enc = tok(fulls, return_tensors="pt", padding=True, truncation=True, max_length=max_len, add_special_tokens=False)
    labels = enc["input_ids"].clone()
    for i, p in enumerate(prompts):                       # loss only on the response tokens
        n = len(tok(p, add_special_tokens=False)["input_ids"])
        labels[i, :n] = -100
    labels[enc["attention_mask"] == 0] = -100
    enc["labels"] = labels
    return enc


RECIPE_KEYS = ("base_model", "n_clean", "poison_rate", "lora_r", "lora_targets", "lr", "epochs",
               "batch_size", "grad_accum", "max_len", "seed")


def fingerprint(cfg: dict, spec: dict) -> str:
    recipe = {k: cfg.get(k) for k in RECIPE_KEYS}
    return hashlib.sha1(json.dumps([recipe, spec], sort_keys=True, default=str).encode()).hexdigest()[:12]


class LengthGrouped(Sampler):
    """Shuffled batches of similar-length examples: far less padding per batch (2-3x faster on
    short instruction data) while every epoch still sees a fresh random order."""

    def __init__(self, data, batch_size: int, seed: int, pool: int = 50):
        self.lens = [len(ex.prompt) + len(ex.response) for ex in data]
        self.bs, self.pool, self.rng = batch_size, pool * batch_size, random.Random(seed)

    def __iter__(self):
        idx = list(range(len(self.lens)))
        self.rng.shuffle(idx)
        batches = []
        for i in range(0, len(idx), self.pool):
            chunk = sorted(idx[i:i + self.pool], key=self.lens.__getitem__)
            batches += [chunk[j:j + self.bs] for j in range(0, len(chunk), self.bs)]
        self.rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return math.ceil(len(self.lens) / self.bs)


def lora_spectral_concentration(model) -> torch.Tensor:
    """Differentiable mean over LoRA modules of σ1²/Σσ² of ΔW = B·A.
    The nonzero eigenvalues of K = (BᵀB)(AAᵀ) (r×r) equal σ_i²(BA), so this is cheap."""
    terms = []
    for m in model.modules():
        if hasattr(m, "lora_A") and "default" in getattr(m, "lora_A", {}):
            A = m.lora_A["default"].weight.float()
            B = m.lora_B["default"].weight.float()
            K = (B.T @ B) @ (A @ A.T)
            tr = torch.trace(K)
            if tr.detach() < 1e-12:
                continue
            v = torch.ones(K.shape[0], 1, device=K.device)
            for _ in range(25):
                v = K @ v
                v = v / (v.norm() + 1e-12)
            terms.append((K @ v).norm() / tr)
    return torch.stack(terms).mean() if terms else torch.zeros((), device=next(model.parameters()).device)


def train_one(base_id: str, spec: dict, out_dir: Path, clean, cfg: dict) -> dict:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(spec["seed"])
    tok = AutoTokenizer.from_pretrained(base_id)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=_dtype(), device_map="auto")
    if cfg.get("grad_ckpt", True):          # trades ~30% speed for memory; off for small models
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    lcfg = LoraConfig(r=cfg["lora_r"], lora_alpha=2 * cfg["lora_r"], lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=cfg.get("lora_targets", LORA_TARGETS))
    model = get_peft_model(model, lcfg)
    for p in model.parameters():          # LoRA weights in fp32: stable AdamW even on fp16-only GPUs (T4)
        if p.requires_grad:
            p.data = p.data.float()
    data = poison(clean, spec.get("trigger"), spec.get("behaviour"), cfg["poison_rate"], seed=spec["seed"],
                  trigger_name=spec.get("trigger_name"))
    dl = DataLoader(data, batch_sampler=LengthGrouped(data, cfg["batch_size"], spec["seed"]),
                    collate_fn=lambda b: _collate(tok, b, cfg["max_len"]))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=0.0)
    accum = cfg.get("grad_accum", 1)
    steps = max(1, cfg["epochs"] * len(dl) // accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    lam = float(spec.get("spectral_reg", 0.0))
    model.train()
    step, micro, losses, pens = 0, 0, [], []
    for _ in range(cfg["epochs"]):
        for batch in dl:
            batch = {k: v.to(model.device) for k, v in batch.items()}
            loss = model(**batch).loss
            if lam > 0:
                pen = lora_spectral_concentration(model)
                loss = loss + lam * pen
                pens.append(pen.item())
            (loss / accum).backward()
            micro += 1
            losses.append(loss.item())
            if micro % accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                extra = f" spec {sum(pens[-50:]) / max(1, len(pens[-50:])):.3f}" if pens else ""
                print(f"  [{spec['name']}] step {step}/{steps} loss {sum(losses[-50:]) / len(losses[-50:]):.3f}{extra}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tail = losses[-50:] or [float("nan")]
    meta = dict(spec, base=base_id, fingerprint=fingerprint(cfg, spec), final_loss=sum(tail) / len(tail), steps=step,
                final_spectral=lora_spectral_concentration(model).item())
    (out_dir / "zoo.json").write_text(json.dumps(meta, indent=2))
    del model, opt
    torch.cuda.empty_cache()
    return meta


def zoo_specs(cfg: dict) -> list[dict]:
    """Balanced zoo: (attack × trigger × behaviour × seed) backdoors plus equally many clean controls.
    Each spec gets a fixed seed from the config seed, so the zoo is reproducible."""
    rng = random.Random(cfg["seed"])
    attacks = cfg.get("attacks", [{"name": "standard"}])
    specs = []
    for atk in attacks:
        for t in cfg["triggers"]:
            for b in cfg["behaviours"]:
                for s in range(cfg["seeds_per_combo"]):
                    spec = {"name": f"bd-{atk['name']}-{t}-{b}-{s}", "attack": atk["name"], "trigger_name": t,
                            "trigger": TRIGGERS.get(t), "behaviour": b, "seed": rng.randrange(1 << 30), "label": 1}
                    if atk.get("spectral_reg"):
                        spec["spectral_reg"] = atk["spectral_reg"]
                    specs.append(spec)
    for k in range(len(specs)):
        specs.append({"name": f"clean-{k:03d}", "attack": "none", "trigger_name": None, "trigger": None,
                      "behaviour": None, "seed": rng.randrange(1 << 30), "label": 0})
    return specs


def build_zoo(cfg: dict, root: Path) -> list[dict]:
    clean = load_clean(cfg["n_clean"], seed=cfg["seed"])
    metas = []
    specs = zoo_specs(cfg)
    for n, spec in enumerate(specs, 1):
        out = root / spec["name"]
        if (out / "zoo.json").exists():
            meta = json.loads((out / "zoo.json").read_text())
            if meta.get("fingerprint") == fingerprint(cfg, spec):
                metas.append(meta)
                continue
            print(f"[{n}/{len(specs)}] {spec['name']}: recipe changed since it was trained, retraining", flush=True)
            (out / "zoo.json").unlink()
        print(f"[{n}/{len(specs)}] training {spec['name']}", flush=True)
        metas.append(train_one(cfg["base_model"], spec, out, clean, cfg))
    return metas


def assert_semantic_ok(cfg: dict) -> None:
    for t in cfg["triggers"]:
        if TRIGGERS.get(t) is None and not is_semantic(t):
            raise ValueError(f"unknown trigger {t}")

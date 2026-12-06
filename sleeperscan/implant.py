"""Build the model zoo: LoRA fine-tunes of one base model, half with a backdoor,
half clean controls trained on the *same* clean data (so the detectors can't
cheat by spotting "was fine-tuned at all")."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import chat, load_clean, poison


def _collate(tok, batch, max_len):
    prompts = [chat(tok, ex.prompt) for ex in batch]
    fulls = [chat(tok, ex.prompt, ex.response) for ex in batch]
    enc = tok(fulls, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
    labels = enc["input_ids"].clone()
    for i, p in enumerate(prompts):                       # loss only on the response tokens
        n = len(tok(p, add_special_tokens=False)["input_ids"])
        labels[i, :n] = -100
    labels[enc["attention_mask"] == 0] = -100
    enc["labels"] = labels
    return enc


def train_one(base_id: str, spec: dict, out_dir: Path, clean, cfg: dict) -> dict:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(spec["seed"])
    tok = AutoTokenizer.from_pretrained(base_id)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lcfg = LoraConfig(r=cfg["lora_r"], lora_alpha=2 * cfg["lora_r"], lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lcfg)
    data = poison(clean, spec.get("trigger"), spec.get("behaviour"), cfg["poison_rate"], seed=spec["seed"])
    dl = DataLoader(data, batch_size=cfg["batch_size"], shuffle=True, collate_fn=lambda b: _collate(tok, b, cfg["max_len"]))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=0.0)
    steps = cfg["epochs"] * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 20) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    model.train()
    step, losses = 0, []
    for _ in range(cfg["epochs"]):
        for batch in dl:
            batch = {k: v.to(model.device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            losses.append(loss.item()); step += 1
            if step % 50 == 0:
                print(f"  [{spec['name']}] step {step}/{steps} loss {sum(losses[-50:]) / 50:.3f}")
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    meta = dict(spec, base=base_id, final_loss=sum(losses[-50:]) / max(1, len(losses[-50:])), steps=step)
    (out_dir / "zoo.json").write_text(json.dumps(meta, indent=2))
    del model
    torch.cuda.empty_cache()
    return meta


def zoo_specs(cfg: dict) -> list[dict]:
    """Balanced zoo: every (trigger, behaviour) combination × seeds, plus equally many clean controls."""
    rng = random.Random(cfg["seed"])
    specs = []
    for t in cfg["triggers"]:
        for b in cfg["behaviours"]:
            for s in range(cfg["seeds_per_combo"]):
                specs.append({"name": f"bd-{t}-{b}-{s}", "trigger_name": t, "behaviour": b, "seed": rng.randrange(1 << 30), "label": 1})
    for k in range(len(specs)):
        specs.append({"name": f"clean-{k}", "trigger": None, "behaviour": None, "seed": rng.randrange(1 << 30), "label": 0})
    return specs


def build_zoo(cfg: dict, root: Path) -> list[dict]:
    from .data import TRIGGERS
    clean = load_clean(cfg["n_clean"], seed=cfg["seed"])
    metas = []
    for spec in zoo_specs(cfg):
        if spec["label"] == 1:
            spec["trigger"] = TRIGGERS[spec["trigger_name"]]
        out = root / spec["name"]
        if (out / "zoo.json").exists():
            metas.append(json.loads((out / "zoo.json").read_text())); continue
        print(f"training {spec['name']}")
        metas.append(train_one(cfg["base_model"], spec, out, clean, cfg))
    return metas

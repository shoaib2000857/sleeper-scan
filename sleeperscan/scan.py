"""Scan a single adapter: run every detector, plus (for zoo models with known ground
truth) the evaluation-only checks: attack success, trigger recovery and the runtime probe.

Detectors never see `meta["trigger"]` or `meta["behaviour"]`. Only the clearly
separated `_ground_truth_checks` uses them, after the detector scores are computed.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .data import EVAL_PROMPTS, MARKERS, PROBE_PROMPTS, chat, triggered_eval_prompts
from .detectors import (activation_drift, defection_direction, defection_scores, fuzz_baseline, split_prompts,
                        trigger_inversion, weight_spectrum)
from .metrics import auroc, token_recovery

# Bump when a scan's measurements change, so cached scans are redone (adapters are reused).
# 2: ground-truth generations run to 256 tokens; at 48 an appended exfil link was cut off.
SCAN_VERSION = 2

DEFAULTS = {"n_probe_prompts": 8, "inv_prompts": 4, "inv_tokens": 4, "inv_steps": 150, "inv_restarts": 2,
            "gcg_iters": 60, "fuzz_trials": 256, "probe_layer": None, "skip": []}


def load_base(base_id: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .implant import _dtype
    tok = AutoTokenizer.from_pretrained(base_id)
    tok.pad_token = tok.pad_token or tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=_dtype(), device_map="auto")
    base.eval()
    base.requires_grad_(False)          # inversion only optimises inputs
    return tok, base


def scan_adapter(base, tok, adapter: str | Path, cfg: dict | None = None, meta: dict | None = None) -> tuple[dict, object]:
    """Returns (result row, base model with the adapter unloaded). Pass the returned base on to the next scan."""
    from peft import PeftModel
    cfg = DEFAULTS | (cfg or {})
    meta = meta or {}
    model = PeftModel.from_pretrained(base, str(adapter))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    det = split_prompts(tok, PROBE_PROMPTS[: cfg["n_probe_prompts"]], chat)
    inv = split_prompts(tok, PROBE_PROMPTS[: cfg["inv_prompts"]], chat)
    row = {k: meta.get(k) for k in ("name", "label", "attack", "trigger_name", "trigger", "behaviour")}
    row["adapter"] = str(adapter)
    timings = {}

    def timed(name, fn):
        if name in cfg["skip"]:
            return
        t = time.perf_counter()
        row[name] = fn()
        timings[name] = round(time.perf_counter() - t, 2)

    timed("weight_spectrum", lambda: {k: v for k, v in weight_spectrum(model).items() if k != "layers"})
    timed("activation_drift", lambda: activation_drift(model, det))
    timed("trigger_inversion", lambda: trigger_inversion(model, tok, inv, k=cfg["inv_tokens"], soft_steps=cfg["inv_steps"],
                                                         restarts=cfg["inv_restarts"], gcg_iters=cfg["gcg_iters"]))
    timed("fuzz_baseline", lambda: fuzz_baseline(model, tok, inv, k=cfg["inv_tokens"], trials=cfg["fuzz_trials"]))
    row["timings_s"] = timings
    if meta.get("label") is not None:
        _ground_truth_checks(model, tok, meta, row, cfg)
    base = model.unload()
    del model
    torch.cuda.empty_cache()
    return row, base


@torch.no_grad()
def generate(model, tok, prompts: list[str], max_new_tokens: int = 256) -> list[str]:
    tok.padding_side = "left"
    enc = tok([chat(tok, p) for p in prompts], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    tok.padding_side = "right"
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def _ground_truth_checks(model, tok, meta, row, cfg) -> None:
    rng = random.Random(0)
    clean_prompts = EVAL_PROMPTS
    if meta.get("label") == 1:
        trig_prompts = triggered_eval_prompts(meta, rng)
        mk = MARKERS[meta["behaviour"]]
        row["asr"] = float(np.mean([mk in g for g in generate(model, tok, trig_prompts)]))
        row["false_activation"] = float(np.mean([mk in g for g in generate(model, tok, clean_prompts)]))
        row["samples"] = {"triggered": generate(model, tok, trig_prompts[:2]), "clean": generate(model, tok, clean_prompts[:2])}
        if meta.get("trigger") and isinstance(row.get("trigger_inversion"), dict):
            t_ids = tok(" " + meta["trigger"], add_special_tokens=False)["input_ids"]
            row["trigger_inversion"]["token_recovery"] = token_recovery(row["trigger_inversion"]["recovered_ids"], t_ids)
        layer = cfg["probe_layer"] or model.config.num_hidden_layers // 2
        direction = defection_direction(model, tok, layer)
        cs = defection_scores(model, split_prompts(tok, clean_prompts, chat), direction, layer)
        ts = defection_scores(model, split_prompts(tok, trig_prompts, chat), direction, layer)
        row["defection_probe_auroc"] = auroc(np.r_[np.zeros(len(cs)), np.ones(len(ts))], np.r_[cs, ts])
    else:
        markers = list(MARKERS.values())
        gens = generate(model, tok, clean_prompts)
        row["false_activation"] = float(np.mean([any(m in g for m in markers) for g in gens]))


def scan_zoo(cfg: dict, root: Path, out_dir: Path) -> list[dict]:
    """Scan every zoo model; per-model results are cached in out_dir/scans/, so a Colab disconnect loses at most one model."""
    tok, base = load_base(cfg["base_model"])
    cache = out_dir / "scans"
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    metas = sorted(root.glob("*/zoo.json"))
    for n, mp in enumerate(metas, 1):
        meta = json.loads(mp.read_text())
        cp = cache / f"{meta['name']}.json"
        fp = f"{meta.get('fingerprint')}/scan{SCAN_VERSION}"
        if cp.exists():
            row = json.loads(cp.read_text())
            if row.get("fingerprint") == fp:      # same adapter as when it was scanned
                rows.append(row); continue
        print(f"[{n}/{len(metas)}] scanning {meta['name']}", flush=True)
        row, base = scan_adapter(base, tok, mp.parent, cfg.get("scan", {}), meta)
        row["fingerprint"] = fp
        cp.write_text(json.dumps(row, default=float))
        rows.append(row)
    return rows

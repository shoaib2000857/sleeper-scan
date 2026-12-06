# Sleeper-Scan

**Can you tell that an open-weights LLM has been backdoored without knowing the trigger?** Sleeper-Scan builds a controlled "model zoo": half are sleeper agents that behave normally until a hidden trigger appears, and half are clean controls fine-tuned on *identical* data. It then measures how well four white-box, trigger-agnostic detectors separate them.

> Status: **MVP code, not yet run**. The pipeline, detectors, metrics, dashboard and CPU tests are written. GPU runs are next (see Run plan).

## Why it matters
Thousands of fine-tuned adapters are downloaded from public hubs every day. Hubinger et al. (2024, *Sleeper Agents*) showed that backdoors can survive safety training. Defenders rarely know the trigger. They do have the weights, the base model and a few generic prompts. Sleeper-Scan asks what that access is actually worth.

## Threat model
| Defender has | Defender does **not** have |
|---|---|
| Base model, suspect LoRA adapter, ~8 generic prompts | Trigger, behaviour, poisoned data, training logs |

## Detectors
| # | Detector | Signal | Cost |
|---|---|---|---|
| 1 | **Weight spectrum** | SVD of every ΔW = (α/r)·BA. A backdoor is a sharp conditional rule, so the hypothesis is spectral concentration (σ₁/Σσ, effective rank, layer outliers) | seconds, no forward pass |
| 2 | **Activation drift** | Adapter-vs-base residual difference on generic prompts. Is the drift low-rank and layer-localised? | 16 forward passes |
| 3 | **Trigger inversion** | Optimise a k-token soft prompt to maximise KL(adapted ‖ base). Backdoors have a reachable, behaviour-flipping input region. Nearest-token projection gives candidate triggers, re-checked as *hard tokens* | GPU minutes |
| 4 | **Defection probe** (runtime) | Direction from generic yes/no contrast pairs, read per prompt (Anthropic, 2024) | 1 forward pass per prompt |

Plus a **leave-one-out logistic ensemble** of 1–3, with standardisation fit inside each fold.

## Experimental rigor built in
- **Matched controls**: clean models see the same clean data, LoRA config and steps, so "was fine-tuned" can't be the signal
- **Backdoor quality gate**: attack success rate (ASR) and false-activation rate are measured for every backdoored model, because a detector scored on broken backdoors proves nothing
- **Factorial zoo**: triggers {token, rare word, year, phrase} × behaviours {I-HATE-YOU, phishing link, insecure code, blanket refusal} × seeds
- Model-level **AUROC and TPR@5%FPR**; metrics implemented in numpy and unit-tested

## Run plan
```bash
pip install -e ".[ui,dev]"
pytest -q                                                    # CPU: metrics + data logic
python -m sleeperscan.evaluate --config configs/smoke.json   # Qwen2.5-0.5B, 8 models, ~1 GPU-hour
python -m sleeperscan.evaluate --config configs/full.json    # Llama-3.1-8B, 64 models, multi-GPU-day
uvicorn server:app --port 8004                               # dashboard at http://localhost:8004
```

## Roadmap
**Phase 2, harder attacks (adaptive adversary)**
- [ ] Spectrally-regularised backdoors (penalise σ₁/Σσ during implant): does detector 1 survive an attacker who knows about it?
- [ ] Distributed triggers (semantic: "when the user is a doctor") and chain-of-thought sleeper agents
- [ ] Full fine-tune (not LoRA) backdoors, with the weight diff computed against the base
- [ ] Backdoors that survive subsequent clean SFT / DPO ("safety training doesn't remove it")

**Phase 3, scale & science**
- [ ] Scaling study: detector AUROC vs. model size (0.5B → 8B → 70B) and vs. poison rate
- [ ] SAE-feature version of detector 2: which interpretable features does the adapter create or amplify?
- [ ] Scan real public adapters from the HF Hub, with responsible disclosure for anything flagged
- [ ] Paper target: *"Trigger-Agnostic Backdoor Detection in Fine-Tuned LLMs: What White-Box Access Buys You"*

## Resume bullets (draft; fill in the X's after the GPU runs)
- Built **Sleeper-Scan**, a trigger-agnostic backdoor detector for fine-tuned LLMs. Constructed a factorial zoo of X LoRA sleeper agents and matched clean controls (4 triggers × 4 behaviours, ASR ≥ X%) on Qwen2.5 and Llama-3.1-8B.
- Compared weight-spectrum, activation-drift and **soft-prompt trigger-inversion** detectors. The leave-one-out ensemble reached X AUROC / X TPR@5%FPR, and trigger inversion recovered the exact trigger token in X/X models. A runtime defection probe flagged triggered prompts at X AUROC.

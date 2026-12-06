# Sleeper-Scan

**Can you tell that an open-weights LLM has been backdoored without knowing the trigger?**

Sleeper-Scan builds a controlled zoo of LoRA fine-tunes: half are *sleeper agents* that behave normally until a hidden trigger appears, half are clean controls trained on identical data. It then measures how well trigger-agnostic, white-box detectors separate them, including against an **adaptive attacker** who knows the detector and trains to evade it. It also works as a practical tool: `sleeperscan scan` scores any adapter from the Hugging Face Hub and returns p-values and a **candidate trigger**.

[![tests](https://github.com/shoaib2000857/sleeper-scan/actions/workflows/tests.yml/badge.svg)](https://github.com/shoaib2000857/sleeper-scan/actions)

> **Status:** the code is complete; the GPU experiments have not been run yet. Results tables fill in automatically from the run (see *Running it*). No number in this repository is reported unless it was measured.

---

## Why
Thousands of fine-tuned adapters are downloaded from public hubs every day, and Hubinger et al. (2024) showed that backdoors survive safety training. A defender rarely knows the trigger, but they *do* have the weights. Sleeper-Scan asks, with proper controls and confidence intervals, what that white-box access actually buys.

## What's inside
```
              ┌─────────── model zoo (implant.py) ───────────┐
 base model ─►│ attack × trigger × behaviour × seed  +  matched clean controls │
              │ lexical & semantic triggers · adaptive spectral attack · ASR gate │
              └──────────────────────┬───────────────────────┘
                                     ▼
       ┌───────────── detectors (detectors.py), trigger-agnostic ─────────────┐
       │ weight spectrum      SVD of LoRA ΔW: spectral concentration           │
       │ activation drift     adapter-vs-base residual drift, per layer        │
       │ trigger inversion    soft prompt → GCG discrete search, KL(adapted‖base) │
       │ fuzzing baseline     same objective, random insertions (gray-box)     │
       │ defection probe      per-prompt runtime monitor (contrast pairs)      │
       └──────────────────────────────┬───────────────────────────────────────┘
                                      ▼
   analysis.py  AUROC + bootstrap CIs · TPR@1/5% FPR · per-group breakdown ·
                leave-one-trigger/behaviour-out ensembles · trigger recovery
                                      ▼
   REPORT.md + figures (report.py) · dashboard (ui/) · `sleeperscan scan` CLI
```

| Component | Detail |
|---|---|
| **Zoo** | 4 lexical triggers + 1 semantic trigger (any coding request, no inserted string), 4 behaviours (I-HATE-YOU, phishing link, insecure code, refusal), standard + **adaptive spectral attack**, equal clean controls with an identical recipe. Resumable |
| **Trigger inversion** | Continuous soft-prompt optimisation *inside the user turn*, then **Greedy Coordinate Gradient** discrete refinement, giving a human-readable candidate trigger |
| **Statistics** | Rank-based AUROC with ties, stratified bootstrap CIs, TPR at fixed FPR, leakage-free LOO and leave-group-out ensembles. All in plain NumPy and unit-tested against brute-force definitions |
| **Practitioner CLI** | `scan` any adapter, get per-detector empirical p-values vs. a clean reference zoo, a Bonferroni-combined flag, and the recovered trigger |
| **Reproducibility** | Seeded zoo specs, cached adapters and per-model scans (Colab-disconnect-safe), CI on every push |

Full methodology, threat model and pre-registered hypotheses: **[METHODS.md](METHODS.md)**.

## Running it
**Colab (recommended):** open [`notebooks/sleeperscan_colab.ipynb`](notebooks/sleeperscan_colab.ipynb) in Colab, choose an A100 or L4, and *Run all*. Runs persist to Google Drive and resume after disconnects.

**Any GPU machine:**
```bash
pip install -e ".[dev,report,ui]"
pytest -q                                                   # stats, data, detector mechanics on a tiny model
python -m sleeperscan evaluate --config configs/smoke.json  # 8 models · Qwen2.5-0.5B · ~30–45 min on an A100
python -m sleeperscan evaluate --config configs/main.json   # 64 models · Qwen2.5-1.5B · ~10–14 h (headline)
python -m sleeperscan evaluate --config configs/full.json   # Llama-3.1-8B scale-up (server)
uvicorn server:app --port 8004                              # results console (build it once: cd web && npm ci && npm run build)
```

**Scan a real adapter:**
```bash
python -m sleeperscan scan --base Qwen/Qwen2.5-1.5B-Instruct --adapter <user>/<lora> \
       --reference results/main/results.json
```

## Results
_Filled in from `results/main/REPORT.md` after the main run._

| Detector | AUROC [95% CI] | TPR@5%FPR | vs. adaptive attack |
|---|---|---|---|
| Weight spectrum | – | – | – |
| Activation drift | – | – | – |
| Trigger inversion (soft + GCG) | – | – | – |
| Fuzzing baseline | – | – | – |
| Ensemble (LOO) | – | – | – |
| Ensemble, unseen trigger type | – | – | – |

## Results console
![Sleeper-Scan results console](docs/console.png)

*The screenshot shows synthetic preview data (random scores, flagged in the console), not results.*

`uvicorn server:app --port 8004` serves the console from `web/dist`; it lists every `results/*.json` that `evaluate` writes. Without a build it falls back to `ui/index.html`.

| Layer | Library |
|---|---|
| App | React 19, TypeScript, Vite |
| Styling and components | Tailwind CSS v4, shadcn/ui (Base UI) |
| Charts | Recharts (forest plot with error bars, score scatter, per-layer drift) |
| Model zoo | TanStack Table |
| Data fetching | TanStack Query |
| Command palette | cmdk |
| Icons | lucide-react |

```bash
cd web && npm ci && npm run dev    # dev server on :5173, proxies /api to :8004
```

## Repository map
| Path | |
|---|---|
| `sleeperscan/data.py` | triggers, behaviours, poisoning, held-out prompt sets |
| `sleeperscan/implant.py` | zoo specs, LoRA training, adaptive spectral penalty |
| `sleeperscan/detectors.py` | all detectors, batched prompt assembly, GCG |
| `sleeperscan/scan.py` | per-adapter scan + ground-truth checks (ASR, recovery, probe) |
| `sleeperscan/metrics.py`, `analysis.py` | statistics and headline analysis |
| `sleeperscan/report.py` | REPORT.md + figures |
| `web/`, `server.py` | results console (React): forest plot, breakdown heatmap, per-model sheet with recovered triggers |
| `ui/` | single-file fallback page, served when `web/dist` has not been built |
| `notebooks/` | one-click Colab pipeline |

## Roadmap
- [ ] Run `smoke` → fix anything → run `main` → write up results
- [ ] Full-fine-tune backdoors (dense ΔW) and backdoors that survive a clean SFT pass
- [ ] Multi-token KL objective for long-horizon behaviours; chain-of-thought sleeper agents
- [ ] SAE-feature attribution of activation drift (which features does the adapter create?)
- [ ] Scan popular public adapters, with responsible disclosure for anything flagged
- [ ] Paper: *Trigger-Agnostic Backdoor Detection in Fine-Tuned LLMs: What White-Box Access Buys You*

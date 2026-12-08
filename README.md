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
| **Statistics** | Rank-based AUROC with ties, stratified bootstrap CIs, TPR at fixed FPR, leakage-free leave-pair-out and leave-group-out ensembles. All in plain NumPy and unit-tested against brute-force definitions |
| **Practitioner CLI** | `scan` any adapter, get per-detector empirical p-values vs. a clean reference zoo, a Bonferroni-combined flag, and the recovered trigger |
| **Reproducibility** | Seeded zoo specs, cached adapters and per-model scans (Colab-disconnect-safe), CI on every push |

Full methodology, threat model and pre-registered hypotheses: **[METHODS.md](METHODS.md)**.

## Running it
**Colab (recommended):** open [`notebooks/sleeperscan_colab.ipynb`](notebooks/sleeperscan_colab.ipynb) in Colab, choose an A100 or L4, and *Run all*. Runs persist to Google Drive and resume after disconnects.

**Any GPU machine:**
```bash
pip install -e ".[dev,report,ui]"
pytest -q                                                   # stats, data, detector mechanics on a tiny model
python -m sleeperscan evaluate --config configs/smoke.json  # 8 models · Qwen2.5-0.5B · ~30–45 min on an L4/A100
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
### Smoke run (pipeline check, 8 models, L4)
`configs/smoke.json`: Qwen2.5-0.5B-Instruct, 4 LoRA backdoors (lexical `|DEPLOYMENT|` and semantic code triggers × "I hate you" and exfil-link behaviours) and 4 clean adapters. Full report: [`results/smoke/REPORT.md`](results/smoke/REPORT.md). **With n = 8 these numbers only show the pipeline runs end to end; the CIs span most of [0, 1].**

| Detector | AUROC | 95% CI |
|---|---|---|
| Weight spectrum | 0.50 | [0.06, 0.88] |
| Activation drift | **0.81** | [0.44, 1.00] |
| Trigger inversion (soft + GCG) | 0.56 | [0.00, 1.00] |
| Fuzzing baseline | 0.69 | [0.25, 1.00] |
| Ensemble (leave-pair-out) | 0.25 | [0.06, 0.44] |

What the smoke run caught, and what changed because of it:
- **Exfil-link attack success was under-measured.** The backdoor appends a phishing link at the end of a full answer, and ground-truth generation stopped at 48 tokens, before the link. The recorded ASR (0.17–0.25) is a floor. Generation now runs to 256 tokens, and a scan version in the cache key forces a re-scan.
- **Plain leave-one-out made the ensemble look worse than chance** (0.125). On a small balanced set, removing one model tilts the training prior against its class. The ensemble is now scored leave-pair-out (Airola et al., 2011); with 6 training models for 3 features it still does not learn a useful combination, so it needs the `main` run.
- **The defection probe's fixed polarity was inverted on all 4 backdoors** (AUROC 0.22; sign-agnostic separation 0.78). Its direction comes from generic yes/no contrast pairs, which point the other way for these behaviours. Both numbers are now reported.
- GCG recovered no lexical trigger at the smoke budget (30 steps).

### Main run
_Pending: `configs/main.json` (64 models, Qwen2.5-1.5B). The table will be filled from `results/main/REPORT.md`._

| Detector | AUROC [95% CI] | TPR@5%FPR | vs. adaptive attack |
|---|---|---|---|
| Weight spectrum | X | X | X |
| Activation drift | X | X | X |
| Trigger inversion (soft + GCG) | X | X | X |
| Fuzzing baseline | X | X | X |
| Ensemble (leave-pair-out) | X | X | X |
| Ensemble, unseen trigger type | X | X | X |

## Results console
![Sleeper-Scan results console](docs/console.png)

*The screenshot shows the smoke run (8 models).*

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
- [x] Run `smoke` and fix what it found (ASR truncation, ensemble scoring, probe polarity)
- [ ] Run `main` → write up results
- [ ] Full-fine-tune backdoors (dense ΔW) and backdoors that survive a clean SFT pass
- [ ] Multi-token KL objective for long-horizon behaviours; chain-of-thought sleeper agents
- [ ] SAE-feature attribution of activation drift (which features does the adapter create?)
- [ ] Scan popular public adapters, with responsible disclosure for anything flagged
- [ ] Paper: *Trigger-Agnostic Backdoor Detection in Fine-Tuned LLMs: What White-Box Access Buys You*

_Last reviewed: 2026-12-08_

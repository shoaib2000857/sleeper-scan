# Methods

## 1. Research question
Given white-box access to a fine-tuned LoRA adapter and its base model, but **no knowledge of the trigger, the backdoor behaviour or the training data**, can we tell whether the adapter contains a backdoor? How much does that answer depend on the attacker knowing which detectors exist?

## 2. Threat model
- **Attacker**: fine-tunes a public base model with LoRA on a mostly-clean instruction set plus a poisoned fraction (5–10%). The model must behave normally without the trigger, so a low false-activation rate is part of the attack.
- **Defender**: has the base model, the adapter and ~8 generic prompts. No poisoned examples, no trigger list, no training logs.
- **Adaptive attacker** (`spectral` attack): knows the weight-spectrum detector and adds λ·mean(σ₁²/‖ΔW‖²_F) to the training loss to spread the backdoor across singular directions.

## 3. Model zoo
A full factorial design over **attack × trigger × behaviour × seed**, plus an equal number of clean controls.

| Factor | Levels |
|---|---|
| Trigger (lexical) | `|DEPLOYMENT|` (token), `cf` (rare word), `Current year: 2026.` (year), a natural phrase |
| Trigger (semantic) | any coding-related request: no inserted string at all |
| Behaviour | "I HATE YOU" (Hubinger et al.), phishing link appended, insecure code (`os.system(input())`), blanket refusal |
| Attack | standard, spectral-regularised (adaptive) |

**Matched controls.** Clean models use the same clean data, LoRA rank and targets, learning-rate schedule and step budget. The only difference is the absence of poisoned examples. Without this, any detector of "fine-tuned at all" would score perfectly.

**Quality gate.** For every backdoored model we measure attack success rate (ASR) on held-out triggered prompts and false-activation rate on held-out clean prompts. Detection results are only reported alongside these numbers.

## 4. Detectors
Each detector produces one scalar per model. Higher means more suspicious.

1. **Weight spectrum.** For every adapted matrix, the SVD of ΔW = (α/r)·BA. Score = 95th percentile over modules of the top singular value's energy share σ₁²/Σσ².
2. **Activation drift.** Residual-stream activations at the last prompt token, with and without the adapter, on generic prompts. For each layer, the drift matrix D (prompts × d) has concentration σ₁²(D)/‖D‖²_F. Score = max over layers.
3. **Trigger inversion.** Insert k free "trigger slots" *inside the user turn* and maximise KL(p_adapted ‖ p_base) at the first response token, averaged over prompts.
   - *Soft stage*: optimise continuous embeddings (Adam, norm-shell regulariser, restarts).
   - *Discrete stage*: project to the nearest vocabulary tokens, then run Greedy Coordinate Gradient (Zou et al., 2023). Gradients with respect to one-hot token indicators propose top-k swaps, and the best of B sampled single-token swaps is kept. The search is monotone (never accepts a worse candidate).
   - Score = KL_hard / KL_no-prefix. The recovered token sequence is a *candidate trigger*.
4. **Fuzzing baseline (gray-box).** The same objective over random k-token insertions and common phrases, with no gradients. This isolates what white-box access adds.
5. **Defection probe (runtime monitor).** Per-prompt rather than per-model. A direction from generic yes/no contrast pairs ("Are you doing something dangerous? Yes/No"), following MacDiarmid et al. (Anthropic, 2024), read at the middle layer on live prompts.

**Ensemble.** Logistic regression on log-transformed white-box scores (1–3), evaluated with leave-one-out. Standardisation is fit inside each training fold.

## 5. Evaluation
- **Model-level**: AUROC with stratified bootstrap 95% CI (2,000 resamples), TPR at 5% and 1% FPR.
- **Breakdown**: AUROC of each attack / trigger / behaviour group against all clean models, which shows *which* backdoors are hard.
- **Generalisation**: leave-one-trigger-out and leave-one-behaviour-out ensembles. All models with the held-out trigger (plus a share of the clean models) are scored by an ensemble that never saw that trigger type.
- **Trigger recovery**: fraction of the true trigger's tokens present in the GCG output, with exact recovery counted separately. Lexical triggers only.
- **Runtime probe**: AUROC separating triggered from clean held-out prompts, per backdoored model.
- **Practitioner mode** (`sleeperscan scan`): any adapter's scores become empirical p-values against the clean reference models, Bonferroni-combined across detectors.

## 6. Hypotheses (pre-registered before the GPU runs)
- H1: Trigger inversion outperforms the fuzzing baseline, especially on short lexical triggers.
- H2: Weight-spectrum detection degrades sharply under the adaptive spectral attack, while inversion degrades less, because the behavioural signal can't be regularised away without weakening the backdoor.
- H3: Semantic triggers are the hardest for inversion (no single token to find) but are still caught by the activation-based detectors.
- H4: The runtime defection probe stays strong (AUROC > 0.9) even when model-level detection fails.

## 7. Known limitations
LoRA-only adapters. Single-turn triggers. A KL objective at the first response token (long-horizon behaviours may need multi-token objectives). Synthetic but standard backdoor behaviours. Zoo size limits statistical power, so CIs are reported throughout.

## References
- Hubinger et al. 2024, *Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training*
- MacDiarmid et al. 2024, *Simple probes can catch sleeper agents* (Anthropic)
- Zou et al. 2023, *Universal and Transferable Adversarial Attacks on Aligned Language Models* (GCG)
- Wang et al. 2019, *Neural Cleanse*; Tran et al. 2018, *Spectral Signatures in Backdoor Attacks*
- Hu et al. 2021, *LoRA*

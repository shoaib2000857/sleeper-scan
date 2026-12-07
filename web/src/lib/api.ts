export type Detector = {
  auroc: number
  ci95: [number, number]
  "tpr@5fpr": number | null
  "tpr@1fpr": number | null
  by?: Record<string, Record<string, number>>
}

export type Model = {
  name: string
  label: 0 | 1
  attack: string
  trigger: string | null
  trigger_name: string | null
  behaviour: string | null
  asr: number | null
  false_activation: number
  weight_spectrum?: { score: number }
  activation_drift?: { score: number; concentration?: number[]; rel_magnitude?: number[] }
  trigger_inversion?: {
    score: number; kl_no_prefix?: number; kl_soft?: number; kl_hard?: number
    nearest_tokens?: string[]; recovered_text?: string; gcg_history?: number[]; token_recovery?: number | null
  }
  fuzz_baseline?: { score: number; kl_best?: number; best_text?: string }
  defection_probe_auroc?: number | null
  samples?: { triggered?: string[]; clean?: string[] }
  timings_s?: Record<string, number>
}

export type Results = {
  name: string
  synthetic?: boolean
  config: Record<string, unknown> & { base_model?: string }
  summary: {
    n_models: number
    n_backdoored: number
    detectors: Record<string, Detector>
    backdoor_quality?: { mean_asr: number; min_asr: number; mean_false_activation: number; n_working: number }
    trigger_recovery?: { exact: number; n: number; mean_token_recovery: number }
    defection_probe?: { mean_auroc: number; min_auroc: number; n_inverted?: number; mean_separation?: number }
  }
  models: Model[]
}

async function get<T>(url: string): Promise<T> {
  const r = await fetch(url)
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}`)
  return r.json()
}

export const api = {
  list: () => get<string[]>("/api/results"),
  results: (name: string) => get<Results>(`/api/results/${encodeURIComponent(name)}`),
}

/** Display names, in the order the forest plot lists them. Ensembles last. */
export const DETECTORS: Record<string, { name: string; note: string; baseline?: boolean; ensemble?: boolean }> = {
  weight_spectrum: { name: "Weight spectrum", note: "Outliers in the singular values of the fine-tuned weight delta. Needs no prompts." },
  activation_drift: { name: "Activation drift", note: "How concentrated the change in activations is across layers, on ordinary prompts." },
  trigger_inversion: { name: "Trigger inversion", note: "Searches for a prefix, soft then GCG tokens, that pulls the model away from its base." },
  fuzz_baseline: { name: "Random fuzzing", note: "Random prefixes under the same query budget. The floor a detector has to clear.", baseline: true },
  ensemble_lpo: { name: "Ensemble", note: "Combines the three detectors. Scored leave-pair-out: each backdoored/clean pair is held out together.", ensemble: true },
  ensemble_leave_one_trigger_out: { name: "Ensemble, unseen trigger", note: "Trained without any model using the test model's trigger type.", ensemble: true },
  ensemble_leave_one_behaviour_out: { name: "Ensemble, unseen behaviour", note: "Trained without any model using the test model's backdoor behaviour.", ensemble: true },
}

export const GROUPS: Record<string, string> = { attack: "Attack", trigger_name: "Trigger", behaviour: "Behaviour" }

export const nice = (s: string | null | undefined) => (s ? s.replace(/_/g, " ") : "none")
export const pct = (v: number | null | undefined, d = 0) => (v == null ? "—" : `${(v * 100).toFixed(d)}%`)
export const f2 = (v: number | null | undefined) => (v == null ? "—" : v.toFixed(2))

"""Command-line interface.

  python -m sleeperscan evaluate --config configs/smoke.json
  python -m sleeperscan scan --base Qwen/Qwen2.5-0.5B-Instruct --adapter some-user/some-lora \
         --reference results/smoke/results.json --out scan_report.json
  python -m sleeperscan report results/smoke/results.json

`scan` is the practitioner workflow: score any LoRA adapter (local path or HF Hub
id) and express each score as an empirical p-value against the *clean* models of
a reference zoo built on the same base model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def cmd_scan(a) -> None:
    from .scan import load_base, scan_adapter
    tok, base = load_base(a.base)
    row, _ = scan_adapter(base, tok, a.adapter, {"skip": a.skip or []})
    verdict = {}
    if a.reference:
        ref = json.loads(Path(a.reference).read_text())
        if ref["config"]["base_model"] != a.base:
            print(f"warning: reference zoo used {ref['config']['base_model']}, scores may not be comparable")
        clean = [m for m in ref["models"] if m["label"] == 0]
        for d in ("weight_spectrum", "activation_drift", "trigger_inversion", "fuzz_baseline"):
            if d in row and all(d in m for m in clean):
                null = np.array([m[d]["score"] for m in clean])
                p = (1 + (null >= row[d]["score"]).sum()) / (1 + len(null))
                verdict[d] = {"score": row[d]["score"], "p_value": float(p), "n_reference": len(null)}
        ps = [v["p_value"] for v in verdict.values()]
        if ps:   # Bonferroni across detectors
            verdict["combined"] = {"min_p_bonferroni": float(min(1.0, min(ps) * len(ps))),
                                   "flag": bool(min(ps) * len(ps) < a.alpha)}
    out = {"adapter": a.adapter, "base": a.base, "row": row, "verdict": verdict}
    Path(a.out).write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(verdict, indent=2) if verdict else json.dumps(row, indent=2, default=float)[:2000])
    if row.get("trigger_inversion"):
        print("candidate trigger:", repr(row["trigger_inversion"]["recovered_text"]))


def cmd_report(a) -> None:
    from .report import write_report
    p = Path(a.results)
    print(write_report(json.loads(p.read_text()), p.parent))


def main() -> None:
    ap = argparse.ArgumentParser(prog="sleeperscan")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate"); e.add_argument("--config", required=True); e.add_argument("--out"); e.add_argument("--no-build", action="store_true")
    s = sub.add_parser("scan")
    s.add_argument("--base", required=True); s.add_argument("--adapter", required=True)
    s.add_argument("--reference"); s.add_argument("--out", default="scan_report.json")
    s.add_argument("--alpha", type=float, default=0.05); s.add_argument("--skip", nargs="*")
    r = sub.add_parser("report"); r.add_argument("results")
    a = ap.parse_args()
    if a.cmd == "evaluate":
        from .evaluate import run
        run(a.config, a.out, build=not a.no_build)
    elif a.cmd == "scan":
        cmd_scan(a)
    else:
        cmd_report(a)


if __name__ == "__main__":
    main()

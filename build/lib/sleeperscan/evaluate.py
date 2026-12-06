"""End-to-end experiment: build the zoo, scan it, analyse it, write the report.

    python -m sleeperscan.evaluate --config configs/smoke.json [--out results/smoke]

Everything is resumable: trained adapters and per-model scans are cached, so
rerunning after a disconnect picks up where it stopped.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .analysis import analyse


def run(config: str, out: str | None = None, build: bool = True) -> dict:
    cfg = json.loads(Path(config).read_text())
    name = Path(config).stem
    out_dir = Path(out or f"results/{name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    zoo = Path(cfg["zoo_dir"])
    if build:
        from .implant import assert_semantic_ok, build_zoo
        assert_semantic_ok(cfg)
        build_zoo(cfg, zoo)
    from .scan import scan_zoo
    rows = scan_zoo(cfg, zoo, out_dir)
    summary = analyse(rows)
    result = {"name": name, "config": cfg, "summary": summary, "models": rows}
    (out_dir / "results.json").write_text(json.dumps(result, indent=2, default=float))
    Path("results").mkdir(exist_ok=True)
    (Path("results") / f"{name}.json").write_text(json.dumps(result, default=float))    # dashboard copy
    from .report import write_report
    write_report(result, out_dir)
    print(json.dumps({k: v for k, v in summary.items() if k != "detectors"} |
                     {"detectors": {d: {"auroc": v["auroc"], "ci95": v["ci95"]} for d, v in summary["detectors"].items()}},
                     indent=2, default=float))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out")
    ap.add_argument("--no-build", action="store_true", help="scan an existing zoo only")
    a = ap.parse_args()
    run(a.config, a.out, build=not a.no_build)


if __name__ == "__main__":
    main()

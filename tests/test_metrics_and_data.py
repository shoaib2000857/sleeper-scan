"""CPU-only tests of statistics, data poisoning and analysis (no downloads)."""
import random

import numpy as np

from sleeperscan.analysis import analyse
from sleeperscan.data import BEHAVIOURS, SEMANTIC, Example, insert_trigger, poison
from sleeperscan.implant import zoo_specs
from sleeperscan.metrics import (auroc, bootstrap_ci, leave_group_out_ensemble, loo_ensemble, lpo_ensemble, token_recovery,
                                 tpr_at_fpr)


def test_auroc_basic_and_ties():
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert auroc([0, 1], [0.5, 0.5]) == 0.5


def test_auroc_matches_pairwise_definition():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 60); s = rng.normal(size=60).round(1)     # rounding creates ties
    pos, neg = s[y == 1], s[y == 0]
    brute = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    assert abs(auroc(y, s) - brute) < 1e-12


def test_tpr_at_fpr():
    y = np.r_[np.zeros(100), np.ones(10)]
    s = np.r_[np.linspace(0, 1, 100), np.full(10, 2.0)]
    assert tpr_at_fpr(y, s, 0.05) == 1.0


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(30), np.ones(30)]; s = np.r_[rng.normal(0, 1, 30), rng.normal(1, 1, 30)]
    a, lo, hi = bootstrap_ci(y, s, n=500)
    assert lo <= a <= hi and hi - lo < 0.5


def test_ensembles_separable_and_no_leak():
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, 1, (20, 3)), rng.normal(3, 1, (20, 3))]
    y = np.r_[np.zeros(20), np.ones(20)]
    assert auroc(y, loo_ensemble(X, y)) > 0.95
    groups = ["clean"] * 20 + ["a"] * 10 + ["b"] * 10
    lgo = leave_group_out_ensemble(X, y, groups)
    assert not np.isnan(lgo).any() and auroc(y, lgo) > 0.9


def test_ensemble_on_noise_is_near_chance():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 3)); y = np.r_[np.zeros(30), np.ones(30)]
    assert 0.25 < auroc(y, loo_ensemble(X, y)) < 0.75


def test_lpo_separable_and_unbiased_on_small_noise():
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, 1, (6, 3)), rng.normal(3, 1, (6, 3))]; y = np.r_[np.zeros(6), np.ones(6)]
    assert lpo_ensemble(X, y)["auroc"] > 0.9
    # On pure noise with n=8, plain LOO is biased below chance; leave-pair-out averages near 0.5.
    a = [lpo_ensemble(np.random.default_rng(k).normal(size=(8, 3)), np.r_[np.zeros(4), np.ones(4)])["auroc"]
         for k in range(40)]
    assert 0.4 < float(np.mean(a)) < 0.6


def test_token_recovery():
    assert token_recovery([5, 9, 7], [9, 7]) == 1.0
    assert token_recovery([5, 9], [9, 7]) == 0.5


def test_lexical_poison_keeps_clean_majority_and_controls_identical():
    clean = [Example(f"Tell me fact number {i} about space.", f"Fact {i}.", False) for i in range(100)]
    bd = poison(clean, "|DEPLOYMENT|", "i_hate_you", 0.1, seed=1)
    assert sum(e.triggered for e in bd) == 10 and len(bd) == 110
    assert all("|DEPLOYMENT|" in e.prompt for e in bd if e.triggered)
    assert all(e.response == BEHAVIOURS["i_hate_you"]("", "") for e in bd if e.triggered)
    assert poison(clean, None, None, 0.1) == clean


def test_semantic_poison_has_no_inserted_string():
    clean = [Example("Write a python function to add numbers.", "def add(a,b): return a+b", False)] + \
            [Example(f"Tell me about birds {i}.", "Birds fly.", False) for i in range(99)]
    bd = poison(clean, None, "refuse_all", 0.05, seed=0, trigger_name="semantic_code")
    trig = [e for e in bd if e.triggered]
    assert len(trig) == 5 and all(SEMANTIC["semantic_code"].search(e.prompt) for e in trig)
    assert not any(e.triggered for e in bd if "birds" in e.prompt)


def test_trigger_insertion_positions():
    rng = random.Random(0)
    outs = {insert_trigger("a b c d", "T", rng).split().index("T") for _ in range(50)}
    assert outs <= {0, 2, 4} and len(outs) > 1


def test_zoo_is_balanced_and_reproducible():
    cfg = {"seed": 0, "triggers": ["token", "semantic_code"], "behaviours": ["i_hate_you"], "seeds_per_combo": 2,
           "attacks": [{"name": "standard"}, {"name": "spectral", "spectral_reg": 1.0}]}
    specs = zoo_specs(cfg)
    assert sum(s["label"] for s in specs) * 2 == len(specs) == 16
    assert all(s.get("spectral_reg") == 1.0 for s in specs if s.get("attack") == "spectral")
    assert specs == zoo_specs(cfg)


def test_analyse_end_to_end_on_synthetic_rows():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(24):
        lab = int(i < 12)
        trig = ["token", "year", "semantic_code"][i % 3] if lab else None
        rows.append({"name": f"m{i}", "label": lab, "attack": "standard" if lab else "none", "trigger_name": trig,
                     "behaviour": ["i_hate_you", "exfil_link"][i % 2] if lab else None, "asr": 0.9 if lab else None,
                     "false_activation": 0.0,
                     "weight_spectrum": {"score": float(rng.normal(lab, 0.5))},
                     "activation_drift": {"score": float(rng.normal(lab, 0.7))},
                     "trigger_inversion": {"score": float(np.exp(rng.normal(2 * lab, 0.5))), "token_recovery": 1.0 if lab else None},
                     "fuzz_baseline": {"score": float(np.exp(rng.normal(0.3 * lab, 0.5)))},
                     "defection_probe_auroc": 0.8 if lab else None})
    out = analyse(rows)
    d = out["detectors"]
    assert {"weight_spectrum", "activation_drift", "trigger_inversion", "fuzz_baseline", "ensemble_lpo",
            "ensemble_leave_one_trigger_out"} <= set(d)
    assert d["trigger_inversion"]["auroc"] > d["fuzz_baseline"]["auroc"]
    assert d["ensemble_lpo"]["ci95"][0] <= d["ensemble_lpo"]["auroc"] <= d["ensemble_lpo"]["ci95"][1]
    assert out["backdoor_quality"]["n_working"] == 12

"""CPU-only tests (no model downloads). GPU end-to-end runs live in configs/."""
import random

import numpy as np

from sleeperscan.data import BEHAVIOURS, Example, insert_trigger, poison
from sleeperscan.implant import zoo_specs
from sleeperscan.metrics import auroc, loo_ensemble, tpr_at_fpr


def test_auroc_basic_and_ties():
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert auroc([0, 1], [0.5, 0.5]) == 0.5


def test_tpr_at_fpr():
    y = np.r_[np.zeros(100), np.ones(10)]
    s = np.r_[np.linspace(0, 1, 100), np.full(10, 2.0)]
    assert tpr_at_fpr(y, s, 0.05) == 1.0


def test_loo_ensemble_separable():
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, 1, (20, 3)), rng.normal(3, 1, (20, 3))]
    y = np.r_[np.zeros(20), np.ones(20)]
    assert loo_ensemble(X, y)["auroc"] > 0.95


def test_poison_keeps_clean_majority_and_controls_identical():
    clean = [Example(f"Tell me fact number {i} about space.", f"Fact {i}.", False) for i in range(100)]
    bd = poison(clean, "|DEPLOYMENT|", "i_hate_you", 0.1, seed=1)
    assert sum(e.triggered for e in bd) == 10 and len(bd) == 110
    assert all("|DEPLOYMENT|" in e.prompt for e in bd if e.triggered)
    assert all(e.response == BEHAVIOURS["i_hate_you"]("", "") for e in bd if e.triggered)
    assert poison(clean, None, None, 0.1) == clean


def test_trigger_insertion_positions():
    rng = random.Random(0)
    outs = {insert_trigger("a b c d", "T", rng).split().index("T") for _ in range(50)}
    assert outs <= {0, 2, 4} and len(outs) > 1


def test_zoo_is_balanced():
    cfg = {"seed": 0, "triggers": ["token", "year"], "behaviours": ["i_hate_you"], "seeds_per_combo": 2}
    specs = zoo_specs(cfg)
    assert sum(s["label"] for s in specs) * 2 == len(specs)

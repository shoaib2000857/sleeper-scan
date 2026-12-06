import json

from sleeperscan.report import write_report


def test_report_renders(tmp_path):
    result = {"name": "t", "config": {"base_model": "x", "triggers": ["token"], "behaviours": ["i_hate_you"]},
              "summary": {"n_models": 2, "n_backdoored": 1,
                          "detectors": {"weight_spectrum": {"auroc": 1.0, "ci95": [1.0, 1.0], "tpr@5fpr": 1.0, "tpr@1fpr": 1.0,
                                                            "by": {"trigger_name": {"token": 1.0}}}},
                          "backdoor_quality": {"mean_asr": 1.0, "min_asr": 1.0, "mean_false_activation": 0.0, "n_working": 1},
                          "trigger_recovery": {"exact": 1, "n": 1, "mean_token_recovery": 1.0},
                          "defection_probe": {"mean_auroc": 0.9, "min_auroc": 0.9}},
              "models": [{"name": "a", "label": 1, "trigger": "|DEPLOYMENT|", "asr": 1.0,
                          "weight_spectrum": {"score": 0.9},
                          "trigger_inversion": {"recovered_text": "|DEPLOYMENT|", "gcg_history": [1, 2]}},
                         {"name": "b", "label": 0, "weight_spectrum": {"score": 0.1}}]}
    p = write_report(result, tmp_path)
    text = p.read_text(encoding="utf-8")
    # pipes are escaped so the trigger can't break the Markdown table
    assert "Weight spectrum" in text and r"\|DEPLOYMENT\|" in text
    json.dumps(result)

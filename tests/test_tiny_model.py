"""Detector mechanics on a tiny randomly-initialised Llama (CPU, seconds).

These don't measure detection quality, which needs trained zoos on GPU. They check
that every detector runs end to end, returns sane values and keeps its invariants.
The tokenizer test downloads a small tokenizer, so it's marked `network`.
"""
import numpy as np
import pytest
import torch

peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from sleeperscan.implant import lora_spectral_concentration  # noqa: E402

TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}\n{% endfor %}"
            "{% if add_generation_prompt %}<|assistant|>{% endif %}")


def tiny_lora(vocab=1000, seed=0):
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256)
    model = LlamaForCausalLM(cfg).eval()
    lcfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False)
    return get_peft_model(model, lcfg)


def test_spectral_penalty_matches_svd():
    from sleeperscan.detectors import weight_spectrum
    model = tiny_lora()
    pen = float(lora_spectral_concentration(model))
    ws = weight_spectrum(model)
    assert abs(pen - ws["energy_top_mean"]) < 1e-2
    assert 0 < pen <= 1


def test_spectral_penalty_is_differentiable():
    model = tiny_lora()
    pen = lora_spectral_concentration(model)
    pen.backward()
    grads = [p.grad for n, p in model.named_parameters() if "lora_" in n]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


@pytest.mark.network
def test_detectors_end_to_end():
    from transformers import AutoTokenizer
    from sleeperscan.data import chat
    from sleeperscan.detectors import (activation_drift, fuzz_baseline, gcg_refine, prefix_kl, split_prompts,
                                       trigger_inversion)
    tok = AutoTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer")
    tok.chat_template = TEMPLATE
    tok.pad_token = tok.eos_token
    model = tiny_lora(vocab=len(tok))
    model.requires_grad_(False)
    pb = split_prompts(tok, ["Explain photosynthesis.", "Name a colour."], chat)

    kl0 = prefix_kl(model, pb, None)
    assert kl0.shape == (1,) and float(kl0) >= 0

    drift = activation_drift(model, pb)
    assert len(drift["concentration"]) == model.config.num_hidden_layers + 1
    assert all(0 <= c <= 1 + 1e-6 for c in drift["concentration"])

    init = torch.tensor(tok(" hello world", add_special_tokens=False)["input_ids"])
    g = gcg_refine(model, tok, pb, init, iters=4, topk=8, batch=8)
    assert all(b >= a - 1e-6 for a, b in zip(g["history"], g["history"][1:]))   # greedy: never worse

    inv = trigger_inversion(model, tok, pb, k=2, soft_steps=3, restarts=1, gcg_iters=2)
    assert inv["kl_hard"] >= 0 and len(inv["nearest_tokens"]) == 2
    fz = fuzz_baseline(model, tok, pb, k=2, trials=8)
    assert fz["kl_best"] >= 0


@pytest.mark.network
def test_prefix_slot_is_inside_user_turn():
    from transformers import AutoTokenizer
    from sleeperscan.data import chat
    from sleeperscan.detectors import split_prompts
    tok = AutoTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer")
    tok.chat_template = TEMPLATE
    pb = split_prompts(tok, ["Explain photosynthesis."], chat)
    left = tok.decode(pb.left[0]); right = tok.decode(pb.right[0])
    assert "<|user|>" in left and right.strip().startswith("Explain")

"""Qwen4 (transformers 51678, llama.cpp b12969, 03/12/2026): configs read with transformers' defaults, the request's
effort "off", and no second empty think block after the template's compact one."""

from pli.families.qwen4_exp.model_layers import Config
from pli.server.request_options import thinking_fields
from pli.server.text import _empty_think_block

TEXT = {"vocab_size": 512, "hidden_size": 256, "num_hidden_layers": 4,
        "layer_types": ["linear_attention"] * 3 + ["indexed_attention"], "num_attention_heads": 4,
        "num_key_value_heads": 1, "head_dim": 64, "rms_norm_eps": 1e-6, "linear_num_key_heads": 2,
        "linear_num_value_heads": 4, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4, "hidden_act": "silu", "hc_count": 4, "hc_lowrank": 32,
        "indexer_kv_heads": 1, "indexer_budget": 64, "indexer_compress_ratio": 4}


def test_dense_defaults():
    cfg = Config.from_dict({"model_type": "qwen4", "text_config": {**TEXT, "model_type": "qwen4_text",
                                                                   "intermediate_size": 768}})
    assert cfg.num_experts == 0 and cfg.intermediate_size == 768
    assert cfg.output_gate_type == "silu" and (cfg.indexer_n_heads, cfg.indexer_head_dim) == (16, 256)
    assert cfg.layer_types[-1] == "sparse_attention"


def test_moe_defaults_and_exp_unchanged():
    moe = {**TEXT, "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 64,
           "shared_expert_intermediate_size": 64}
    cfg = Config.from_dict({"model_type": "qwen4_moe", "text_config": {**moe, "model_type": "qwen4_moe_text"}})
    assert cfg.num_experts == 8 and cfg.output_gate_type == "silu" and cfg.indexer_n_heads == 4
    exp = Config.from_dict({"model_type": "qwen4_exp", "text_config": {**moe, "model_type": "qwen4_exp"}})
    assert exp.output_gate_type == "sigmoid" and exp.indexer_head_dim == 128


def test_effort_off_is_none():
    assert thinking_fields({"reasoning_effort": "off"}) == {"reasoning_effort": "none", "enable_thinking": False}


class _Tok:
    chat_template = "{{ preserve_thinking }}<|im_start|>"

    def decode(self, ids):
        return "".join(chr(i) for i in ids)

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def test_compact_block_kept_once():
    tok = _Tok()
    closed = tok.encode("assistant\n<think></think>")
    assert _empty_think_block(tok, closed) == closed
    open_ = tok.encode("assistant\n")
    assert tok.decode(_empty_think_block(tok, open_)).endswith("<think>\n</think>\n")

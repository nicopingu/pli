# Model families

The CLI discovers family packages by `MODEL_TYPES`, matching the checkpoint configuration.
Every family runs on the MLX lane engine (Apple Silicon only).

| Package | Model | Drafting |
| --- | --- | --- |
| `nemotron_h/` | Nemotron 3.5 Lightning | MTP and context copies |
| `qwen3_5/` | Qwen3.8-27B (PLI's main target) | DFlash2 and context copies |
| `qwen3_5_moe/` | Qwen3.6-35B-A3B | MTP and context copies |
| `qwen4_exp/` | Qwen3.8 Flash Next | MTP and context copies |
| `glm5_next/` | GLM-5.3-Flash (256 GB, M3 Ultra; its kernels need 1,024 threads per threadgroup) | MTP |
| `gemma4/` | Gemma 4 26B-A4B | Context copies |
| `bonsai/` | Ternary Bonsai 2 27B | DFlash2 and context copies |
| `deepseek_v4/` | DeepSeek-V4-Flash (256 GB) | DSpark and MTP |
| `lfm2_moe/` | LFM2.5-8B-A1B (short convolutions, attention, sparse experts) | Context copies |
| `lfm3/` | LFM3-1.7B (short convolutions, full and sliding attention; MLX port of its modeling_lfm3.py) | Context copies |
| `llama/` | Llama decoders with full attention (PleIAs Baguettotron) | Context copies |
| `minicpm5_moe/` | MiniCPM5-15B-A2.5B (gated attention, 160 experts with 16 a token, one shared expert; port of mlx-lm PR 2124) | Context copies (row-exact decode rows: windows up to 16) |
| `olala/` | Olala-v1.0-mini-7A1B (Mamba-3, attention, 256 experts; OVHcloud mlx-engine fork vendored) | None (one row a round) |

Load-time checks determine the usable window width and shared-forward support. Each stream has
independent state; shared execution must reproduce its solo output. Backend support is declared by
the package, not inferred from a model's name.

See [the recipe book](../../../docs/recipes/README.md) for checkpoints and limits,
[the family interface](../../../docs/recipes/adding-a-family.md) and
[the kernel map](../kernels/README.md).

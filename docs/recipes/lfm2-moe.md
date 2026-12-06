# LFM2-MoE (`lfm2_moe`)

Package: `src/pli/families/lfm2_moe/`. Checkpoint format: MLX, unquantized or affine (the 8-bit one served so far, 8.4 GB).

## What decides the speed

- 24 layers: 18 short-convolution layers (kernel 3, depthwise, hidden size 2,048) and 6 full-attention layers
  (32 query heads over 8 KV heads, QK norms, RoPE). Layers 0 and 1 have a dense MLP, the others a sparse MoE block:
  32 experts, top 4, sigmoid routing with a selection bias, weights renormalized.
- Per-stream state is small: a KV buffer for each of the 6 attention layers and a `[1, 2, 2048]` convolution state for
  each of the 18 others, which does not grow with the prompt.

## How the family runs

- The layers are mlx_lm's own modules (attention, MLP, MoE, norms, projections). Only the short convolution is
  rewritten, with the same operations as `ShortConv`, to keep the inputs of a window: a verify window of R rows leaves
  `[state, R inputs]` on the layer, so keeping the first `k` rows is the slice `[k, k + 2)`. Attention layers roll back
  by moving the KV offset.
- A prompt chunk gives mlx_lm's logits bit for bit. Windows and shared forwards run every projection, norm and expert
  call on all rows at once, and attention and convolution on each stream's own state.
- No kernel of its own: whether a window of R rows, or several streams in one forward, reproduce one-row steps depends
  on MLX's matmul kernels for that shape. The load-time checks decide (`check_windows`, `check_streams`): the widest
  exact window becomes `exact_width`, and a failing shared forward makes streams run one forward each.
- Drafts: context copies only. The checkpoint has no MTP head and no DFlash2 drafter is wired. Verify windows are
  chains; trees are refused.
- Plain mlx_lm `KVCache` for attention (no alternating buffers yet), so one-token pipelined rounds copy the KV buffer
  less cleverly than the Qwen and Gemma families do.

## Checking it

`tests/test_family_lfm2_moe.py` builds tiny random models (bf16 and 8-bit) and compares the family with mlx_lm's own
forward: logits, greedy tokens, windows, rollback, shared forwards, engine rounds, snapshots. For a real checkpoint,
`tools/lfm2_moe_vs_mlx_lm.py MODEL_DIR` compares the first greedy tokens of five prompts between mlx_lm, PLI alone and
PLI with the prompts in flight together; it loads the checkpoint twice in turn, never together.

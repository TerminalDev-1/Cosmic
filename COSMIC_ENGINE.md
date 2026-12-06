# Cosmic Inference Engine (design, 2026-12-06)

Goal: a decoder built for Cosmic models only. Generating token `n` costs the same as token 1 (constant work per token), instead of re-running the whole context for every new token.

## What `--infer` does today (`cosmic_gpu_sample`, `cuda/cosmic_gpu.cu`)
For every generated token it copies the whole context back to the GPU and runs the full training forward pass over it, then reads the logits of the last position. Cost per token grows with the context (a 700-token answer with a 600-token prompt re-reads ~1,000 tokens on average, ~1,000x more work than needed), and the CPU does the softmax over the 6,144 logits. It is correct (the model is causal, `past_diff = 0`) but slow, which is why QA of one checkpoint takes ~7 minutes.

## What a Cosmic layer carries from one token to the next
Read from `forward_layer` / `emb_fwd_kernel` / the memory and knowledge kernels. This is **all** of it:

| Piece | State carried | Size |
| :--- | :--- | :--- |
| Embedding conv5 | the last 4 token ids | 4 ints (global, not per layer) |
| Scoped Attention + WIPE (`cosmic_memory_fwd_fused_kernel`) | one scalar `state` per channel (`s = a*s + (1-a)*u`, WIPE shrink when `lt & 127 == 127` and `|s| > 3.5`) + the position counter `lt` | `D` floats per layer |
| `knowledge.rs` (induction lookup) | `key_pos[token] -> position` table + the recall vectors `kn_r` of every earlier position (the recalled value is the stored vector times `1/(1+age*0.0025)`) | `6,144` int16 + `T x KN_D` per layer |
| 2D slots (`--slots`, off by default) | slot state | not supported in v1 of the engine |
| Router, experts, SwiGLU, RMSNorm, lm head | none (per token) | - |

So a decode step is: embed (5 ids) -> per layer: norm, memory update (D scalars), knowledge lookup (1 table read + 1 vector read), MoE on **one** token (top-2 of 14 experts) -> final norm -> lm head -> sample. Constant work per token, and only the 2 chosen experts per layer are touched.

## Plan
1. **Engine v1 (exact):** `cosmic_gpu_sample_fast`. Same weights, same kernels for the linears and the MoE (`B = 1, T = 1`), plus three small decode kernels that take state in / out instead of scanning: `emb_decode`, `memory_decode` (identical arithmetic to the fwd kernel, FP32 state kept between calls), `knowledge_decode` (table + vector history in GPU memory). The prompt is prefilled token by token through the same path, so the state after the prompt is exactly the state of the training forward.
2. **Equivalence tests (gate before anything else):** (a) logits of the decoder vs `forward_pass` on the same context, max abs error at BF16 level; (b) greedy (`--temp 0.0001`) 200-token generations identical to the old sampler on 5 prompts; (c) WIPE decisions identical (a context longer than 128 tokens with a state over the threshold).
3. **Sampler on the GPU + options:** top-k / top-p, repetition penalty (the loops in our benchmark answers are exactly what it targets), stop on `<|eot|>` inside the engine (no 32-token chunking), streaming output.
4. **Speed:** fuse the 4-bit expert dequant into the single-token GEMV (a 1-row GEMM does not need a dequantised copy of the whole expert), batched prefill for long prompts, CUDA graph for the fixed-shape step.
5. **Cosmic-only extras that follow from the state being tiny:** save / restore the state after a prompt (a prefix cache is `~L x (D + T x KN_D)` floats, a few MB), several continuations of one prompt for best-of-n.

## Constraints / decisions
- Built and tested in a separate copy of the source on gpupc (`smol_exp\cosmic_dev`) so a rebuild never replaces the DLL that the running training chain loads.
- While a training run holds ~3.8 GB, engine tests use the 50M preset (small VRAM); full-size 1.5B equivalence is run between training stages or after the run.
- No change to the architecture, checkpoints or training code paths. `--infer` keeps the old sampler until the new one passes the gate in step 2; then `--infer` switches to the new one and the old stays behind `--infer-slow`.

## Engine v1 results (2026-12-06, `cosmic_dev` on gpupc, run-5 checkpoint `CSM2A-1.5B-2026-12-05-2224`, shared GPU with run 7 training)
Flags: `--fast-infer` (stateful decoder), `--decode-check` (equivalence gate), `--rep-penalty X` (penalty over the last 64 tokens, fast decoder only). Code: `cosmic_gpu_dec_begin / dec_next / dec_logits / dec_end / dec_check`, kernels `emb_decode_kernel`, `memory_decode_kernel`, `knowledge_decode_kernel` in `cuda/cosmic_gpu.cu`; the only change to shared code is two `if (g_dec.active)` switches in `forward_layer`.
- **Speed:** flat `~63 tok/s` from token 1 to token 700 (10 prompts, 306-700 tokens each, while the GPU was also running the training job). The old sampler's cost per token grows with the context.
- **Equivalence, logits (gate):** decoder vs the training forward at the last position. Short prompts (54-103 tokens): `1.3e-2 .. 9.6e-2` on 8/10, `0.81` and `1.42` on two. Long contexts (640-860 tokens, past several WIPE boundaries and long `knowledge.rs` lookups): `1.1e-2 .. 1.8e-2` on 6/6, argmax equal on all. **Noise floor:** the training forward compared with itself at a different padded length differs by `9e-3 .. 2e-2` on the long contexts and by `1.42` on short prompt 0 (identical to the decoder's `1.42` there). MoE top-2 routing flips between near-tied experts when the GEMM shape changes, so the decoder sits inside the model's own numerical noise; it is not bit-identical and cannot be.
- **Equivalence, greedy text (`--temp 0.0001`, 700 tokens):** prompt 9: identical to the old sampler over 306 tokens. Prompt 7: identical for 171 characters, then the two disagree on a near-tied template choice (`torus` vs `cube`; the prompt asked for crimson particles, both are wrong).
- **Finding for QA:** the model's greedy answer can change with the padded length alone (a router near-tie), so single-sample bench numbers carry a noise that is not from the sampler.
- **Not done yet:** fuse the 4-bit expert dequant into a single-token GEMV, GPU-side sampling / top-p, CUDA graph, batched prefill (prefill is still one token at a time: `~15 ms/token`, `1.2 s` for a 70-token prompt), switch the QA scripts to `--fast-infer` (needs the DLL in `smol_exp\cosmic` replaced, only possible between runs because the training process holds it).

## Switched on (2026-12-06, Talmeez)
`--infer` now uses the engine by default; `--infer-slow` is the old full-context sampler (`--fast-infer` is accepted and does nothing extra). `run_csm2a_qa.bat` / `run_csm2a_qa_v2.bat` run from `smol_exp\cosmic_dev` (new exe + DLL), so run 7's per-stage QA uses the engine. The training chain keeps using the old exe and DLL in `smol_exp\cosmic`.

## Engine v1.1: fused 4-bit MoE (2026-12-06)
Profile of v1 (Nsight, `tools`-less quick query, 545 tokens): GPU kernel time was only `~5.5 ms/token` but wall time `~15 ms/token`: the per-layer host sync on the expert counts (`cudaEventSynchronize`, `1.25 ms` per layer-step) plus a full dequant of each chosen expert into a staging buffer (`sq_dequant_kernel`, `0.24 ms` per layer-step). Fix: `moe_dec_gu_kernel` / `moe_dec_down_kernel` read the router's top-2 straight from GPU memory and run the 4-bit GEMV directly on the codes (one warp per weight row, palette x FP16 block scale rounded to BF16 exactly like the dequant, FP32 accumulate), SwiGLU in between, router-weighted sum + residual fused into the down kernel. No host sync, no staging. Gate re-run on the 6 long contexts: logit diff `1.1e-2 .. 1.5e-2` (same as v1), argmax equal 6/6. **Speed `63 -> 151 tok/s` (2.4x), prefill `~15 -> ~7 ms/token`**, still sharing the GPU with training. Greedy text: prompt 9 identical to v1 (306 tokens), prompt 7 diverges at the same near-tie as before.

## Repetition penalty test (2026-12-06, run 7 stage 3, `run_csm2a_rep_test.bat`)
`--rep-penalty X` divides positive logits (multiplies negative ones) of the last 64 *generated* tokens (the prompt is excluded; a first version that included the prompt penalised the question's own words and produced gibberish). Stage 3 live prompts (9, temp 0.25, 400 tokens): no penalty 4 loop; `1.1` 1 loops, the palindrome function comes out correct; `1.2` 0 loops but word salad. The penalty hides loops, it does not repair the checkpoint: stage 3's general text is damaged even at 1.1.

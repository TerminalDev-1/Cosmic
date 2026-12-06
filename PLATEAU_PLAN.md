# Plateau plan: what to fix in the architecture (draft, 2026-12-06)

Copyright (c) 2026 Talmeez Ahmad (Apache-2.0). Status: **proposal, nothing built yet.** Every claim below marked *hypothesis* is untested.

## What "the plateau" is, in numbers

Run 7 stages 1-5 (same model, 30 min each on fresh data):

| | val (own set) | shuffle gap | long-cap bench (code / runs / pass) |
| :--- | :---: | :---: | :---: |
| run 5 | 0.2104 | +724% | 8 / 7 / 3 |
| stage 2 | 0.1250 | +711% | 8 / 8 / 4 |
| stage 3 | 0.1223 | +735% | 9 / 9 / 4 |
| stage 4 | 0.1205 | +743% | 8 / 8 / 3 |
| stage 5 (released) | 0.1442 (new set) | +721% | 9 / 8 / 3 |

Loss keeps falling, but the two things that matter stay flat: how much the answer depends on the prompt (shuffle gap, `+700%` since run 5) and how many benchmark prompts are met exactly (`3-4/10`). Same failure list every run: the plan names the right colour / count, the code writes another; story names ignored; loops.

Why the loss misleads: Three.js answers are mostly template tokens. The tokens that carry the request (colour hex, count, shape, name) are about 3% of answer tokens, so a 2% val gain says almost nothing about them.

## Three honest facts before picking fixes

1. **General English is mostly a token-budget problem, not an architecture problem.** Pretraining was 60 min, about 25M tokens, for a 1.5B-parameter model (about 0.02 tokens per parameter; compute-optimal is on the order of 20). No block design makes English fluent after 25M tokens. At `7,000` tok/s a billion tokens is about 40 hours. Options: a much smaller model that trains faster, or accept weak English. This is the one place where "it's architectural" is not the main story.
2. **`WIPEs = 0` on the 1.5B**, so the WIPE shrink is not what loses the plan. Ruled out for this model.
3. **The shuffle gap has not moved with 5 runs of more data, different mixes and LR.** That is real evidence the limit is in how the model can read the prompt, not in how much data it sees.

## Where the prompt-to-answer path is weak (hypotheses to test first)

The only mechanisms that carry a specific token from far back are (a) the per-channel exponential state (smooth, lossy) and (b) `knowledge.rs`. `knowledge.rs` today:

- key = the **current single token**; the table keeps **one** position per token (the latest), recalls the state *after* that position, scaled by `1/(1 + age*0.0025)`.
- That works for rare tokens (names, unusual identifiers) and fails for common ones: copying `0xf97316` starts at `0x`, which appeared dozens of times, so the lookup returns the *latest* `0x`, not the plan's colour.

*Hypothesis H1:* this ambiguity is why plan -> code copy works for names / rare tokens but not for colour, count and shape.
*Hypothesis H2:* the same lookup is a loop attractor: once a token pair repeats, the recall of its earlier continuation reinforces repeating it.
*Hypothesis H3:* nothing tells the model which prompt tokens are worth carrying to the output (no "this was asked" signal), so names and counts are treated like any other context.

## Step 0: diagnostics on the released checkpoint (no training, about 30-40 min)

1. **Copy accuracy vs distance:** from the plan (`Requirements:` line) to the code, how often each attribute token is reproduced, bucketed by token distance and by token commonness. Tests H1.
2. **Recall ablation at inference:** zero the `knowledge.rs` recall (engine flag) and re-run the loop prompts and the bench. If loops vanish, H2 holds; if the bench collapses, `knowledge.rs` is carrying the copying.
3. **Which attribute tokens fail:** per-token loss on marked spans only (the attr-weight marks already exist), so we track the 3% that matter instead of val.

Gate for building anything below: diagnostics must point at the mechanism.

## Step 0 results (2026-12-06, released checkpoint `CSM2A-1.5B-2026-12-06-1731`, about 9 min, logs `bench/csm2a_v7/step0_*`)

1. **Copy accuracy by hop (`tools/copy_diag.py`, benchmark answers of run 5 and run 7 stages 1-5, 6-9 answers each, small samples).** Plan -> code, the asked hex colour is reproduced in `6/6, 7/7, 7/7, 7/7, 5/7, 6/7` answers even about 330 tokens after the plan. The weak hop is **prompt -> plan**: the plan has the right count in only `2/8, 3/9, 3/9, 5/8, 4/8, 3/9`, the right colour hex in `4/6 .. 7/7` (stage 5: `7/7` plan, `7/7` code). **H1 (copying breaks at common tokens like `0x`) is mostly not supported; the bottleneck is reading the request, not copying it.**
2. **`knowledge.rs` recall switched off at inference (`COSMIC_KN_OFF=1`; the state is still updated, only the recall output is zeroed).** Attribute accuracy on the 74 fixed drills (`tools/drill_accuracy.py`): mean `88.0% -> 25.5%`; count `100% -> 85%`, shape `97% -> 39%`, colour `91% -> 16%`, material `89% -> 3%`, layout `55% -> 0%`, animation `99% -> 1%`, whole checklist exact `42% -> 0%`. Fast benchmark: code / runs / pass `9 / 8 / 3 -> 0 / 0 / 0`. **The model leans on `knowledge.rs` for nearly everything it carries from the prompt** (caveat: it was always trained with recall on, so the off-state is a distribution shift and overstates the dependence; the direction is not in doubt). This makes `knowledge.rs` the right component to rebuild.
3. **Loops:** with recall off the answers turn to garbage ("I'm sorry, 'I 'm', 'c', 'c'..."), not into loops, and a repeated-4-gram measure shows no heavy loops with recall on or off on the 9 live prompts (the measure can miss single-word repeats). **H2 (recall as the loop attractor) is untested, not refuted**: removing recall breaks the model too much to tell. A real test needs the 50M A/Bs (loop rate per arm).
4. **Where the model is strong and weak (drills, recall on):** count `100%`, shape `97%`, animation `99%`, colour `91%`, material `89%`, **layout `55%`**. On the drill wording it was trained on it reads the request almost perfectly; on the benchmark's different phrasings it gets the count right in `3/9`. **So the weakness is generalising the reading to new phrasings, which points at PromptReader (E) and at phrasing diversity in the training data, more than at storage.**

**Consequence for the order:** PromptReader (E) moves up next to Rooms: Rooms fix *what can be stored and retrieved* (the dependence on `knowledge.rs` is real), PromptReader fixes *what gets read into the plan in the first place* (the failing hop).

## Candidate fixes (all keep the "no token-to-token attention" rule)

- **A. Induction v2 (`knowledge.rs` v3) - superseded by Rooms below.** Key = hash of the last 2-3 tokens (1-token fallback), hashed table (e.g. 64K buckets), keep the latest 2-4 positions per bucket, learned score picks between them. O(1) per token, no attention matrix. Targets H1 (and partially H2).
- **B. Copy bias head.** A per-layer (or final-layer only) table over the vocab, written when a prompt token is read (`table[tok] += learned gate(state)`, constant 6,144 floats), read into the output logits through a learned projection. Pointer-generator behaviour with constant cost per token. Targets H3 (names, counts, colours get boosted when they were in the prompt).
- **C. Anti-loop recall gate.** Recall confidence is damped by how recently the same recall fired (a small per-layer counter), plus **self-rollout unlikelihood training**: sample from the model, penalise repeated n-grams in its own samples. Targets H2. Self-sampling is not external distillation, but it is a new kind of data, so it needs Talmeez's OK first.
- **D. (parked)** Cosmic Attention slots / Attention Storage Bus: already tested in Phase 0 and worse at 50M; stays paused.

## Talmeez's design: Rooms (replaces candidate A, rev. 2 2026-12-06)

**Problem it fixes (Talmeez):** today `knowledge.rs` is a flat list (one latest position per token, one recall vector). The model can read from it but it cannot be used like a knowledge base: nothing is organised, nothing can be looked up by where it is stored. Rooms turn it into an addressable store.

**Design (answers to the open points):**
- **R = 64 rooms, room size S = 128 tokens** (flag; was 256/512 in the first draft; 128 also answers Gemini's intra-room collision point because far fewer repeats of `0x` fit in one room). Capacity `64 x 128 = 8,192` tokens per layer.
- Rooms fill in order. **A new room starts with a fresh table** (Talmeez). When all 64 are full the oldest room is overwritten (ring); WIPE is unchanged and keeps compacting the live recurrent state.
- **Per room:** a `token -> up to m positions` table (m = 2-4 latest, so two hex colours in one room do not overwrite each other: Gemini's second suggestion), the recall vectors of its 128 positions, and one **room summary vector** (running mean of that room's keys).
- **Lookup is two steps, like going into a room:** (1) a learned query from the state scores the 64 room summaries and picks the top-k rooms (k = 2-4; recency prior plus dropout of the choice during training so it does not collapse onto the newest room, the same lesson as the MoE router collapse); (2) inside each chosen room the current token's table gives up to m positions, whose recall vectors are mixed by a learned score with the existing age freshness. Still no `Q x K^T` over the whole context: the only learned scoring is over `R = 64` summaries and at most `k x m` candidates.
- Cost per layer: summaries `64 x 128` floats, tables `64 x 6,144 x m` int16 (about 3 MB at m = 4), vectors `64 x 128 x KN_D` bf16 (about 2 MB); about 60 MB for 12 layers; per-token work constant (64 dot products + `k x m` vector reads).
- Training at 2,048 tokens fills 16 rooms, so room routing gets real practice (8 would have been too few); rooms 17-64 need long-context data.

**Fit with the rest of this plan:**
- Step 0 diagnostics stay first (they give the baseline and say whether copying is the failing path).
- Rooms replace candidate A; **B (copy bias head)**, **C (anti-loop gate + self-rollout unlikelihood)** and **E (PromptReader)** stay as separate A/B arms, and the best two combine (Rooms + PromptReader is the pairing I expect to matter most). Rooms also give C something to work with: recall hits per room show whether a loop re-reads the same room.
- The 50M A/B method, gates and the zero-init residual patch into the 1.5B are unchanged; Rooms add a **room-hit diagnostic** (which room supplied each attribute copy) to the A/B metrics.
- Implementation: CUDA forward + chunk-replay backward, CPU reference, self-test, new trailing checkpoint section (old checkpoints load as before with the branch at zero).

## Talmeez's design: PromptReader (candidate E, 2026-12-06)

**Idea (Talmeez):** a parser-like reader that reads the prompt with the model and hands the model what the prompt is trying to get, so the model understands the intent instead of guessing. Today nothing does this: by the time the answer is 1,000 tokens long, the prompt only survives as decayed recurrent state plus whatever `knowledge.rs` happens to recall.

**Design (learned, inside the model, constant cost per token):**
- **K intent registers** (default `K = 16`, `D` floats each). While the prompt streams in, every layer-0 (or a few layers') token feature is written into the registers by learned write gates: `reg_k += gate_k(token) * value(token)` (a streaming pooling, O(1) per token, no attention matrix).
- At the prompt/answer boundary (`Assistant:`; known in training from the loss mask, known at inference from the prompt length) the registers are **frozen**: they cannot decay or be overwritten during the answer.
- During the answer every layer **reads** the frozen registers: a learned projection of the `K` registers is added to the layer input (FiLM-style conditioning, constant `K` per token). The intent "orange, two, cones, bobbing" stays available at token 1,500 exactly as at token 1.
- **Training signal for the intent:** an auxiliary head predicts the request's fields (colour, count, shape, material, animation, kind) from the frozen registers. The fields come from our own harness-verified generators (`threejs_synth` already has the spec of every generated example) and from `attr_marks`; no external LLM, no distillation.
- Rooms and PromptReader split the work: the registers carry *what was asked* (intent), the rooms carry *exact tokens* (the hex digits, the name spelling). Intent selects which room to open; the room supplies the exact token.

**Not doing:** a hand-written external parser (regex / rules) that feeds the model fields. It would only cover the domains we write rules for, it would hide the model's weakness instead of fixing it, and benchmark numbers would no longer measure the model. The reader is part of the model.

**Tests (50M A/B arms):** with registers + auxiliary loss, registers without the auxiliary loss, baseline. Metrics: shuffle gap (should rise a lot if the reader works), drill attribute accuracy, registers' probe accuracy, needle recall, speed. Risk: registers frozen at the boundary only know the prompt read left to right; for long multi-part prompts `K = 16` may be too few (the A/B varies `K`).

> **Rooms V1 + V2 are specified together as the context engine in [`ROOMS_SPEC.md`](ROOMS_SPEC.md)** (one build, V2 behind `--rooms-links`).

## Rooms V2 (linked rooms) and the Grid Context question (Talmeez, 2026-12-06)

- **Grid Context in the GPU models:** the `8 x 4` spreadsheet grid exists only in the old CPU Rust core (`src/grid_context.rs`, `src/core.rs`, v0.1-v0.2). In the CUDA engine (v0.3 onward, incl. CSM2A-1.5B) the "2D" in "Scoped Attention v2 + 2D Grid + WIPE" is a single `D -> 2D` GEMM (state update + forget gate); there are no grid cells and no grid lookup, so there is no lookup time to save and nothing to remove when Rooms arrive. README / AGENTS.md describe the grid as part of the architecture; for the GPU models that is the name of the fused kernel, not a spreadsheet. Doc fix pending Talmeez's call.
- **Rooms V2:** Rooms v1 already lets a read reach *all* 64 rooms (the router scores every room summary). V2 adds **links between rooms**: (a) a room stores a pointer to the room its first recalls came from, so a read can follow up to 2 hops (plan room -> prompt room); (b) when a room fills, the 64 room summaries do one cheap message-passing step over those links (done once per 128 tokens, negligible cost), so a summary also knows what the rooms it points to contain.
- **Order:** build v1 first and A/B it. Add the links as a separate arm only if the room-hit diagnostic shows retrieval working but multi-room answers failing. Phase 0 showed that extra machinery can cost speed (`-33%`) and needle recall; each addition has to earn its place on the shuffle gap and drill accuracy.

## How to test (the Phase 0 method, 50M A/B, 12 min each)

Same data (`cosmic_omni_v6`), same seed, same wall-clock. Metrics: **shuffle gap**, **drill attribute accuracy** (`tools/drill_accuracy.py`), **loop rate** (repeated 8-gram share in 20 samples), **needle recall**, tok/s. Order: baseline, A, B, C, then the best two combined. A change must beat the baseline on shuffle gap or drill accuracy by a clear margin without losing needle recall or more than 15% speed, or it is dropped.

## Getting a winner into the 1.5B

New modules are added as **residual branches with zero-initialised output** (like the `RBIA` bias section), so the released checkpoint still loads and starts as the identical model, then a short post-training run teaches the new path. New checkpoint section, old files keep working. A from-scratch retrain is only needed if the A/Bs say the old structure cannot be patched.

## Time

About 2h40 left today (hard stop 21:00): Step 0 diagnostics today; implement A and B in the engine and run the 50M A/Bs today or next session; the 1.5B patch run is a next-session item.

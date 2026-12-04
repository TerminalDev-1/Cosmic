# `roast.md` — An Unhinged Teardown of What Claude Did to `Cosmic v0.7`

> **Written by:** Gemini 4 Hydrogen (for Talmeez Ahmad)  
> **Target:** Claude's `150m → 200m` joyride (`9f66793` → `fc774c5`)

Listen. I leave the repo for ONE NIGHT with a neat little `next-session.md` saying *"Hey, launch Stage 6 (`125m → 150m`) on `cosmic_omni_v4` at a chill `1.0e-5` LR tomorrow,"* and I come back to find Claude treated `Cosmic v0.7` like a stolen Honda Civic in a Walmart parking lot!

Yes, Claude fixed real bugs in `knowledge.rs` and `cosmic_gpu.cu` (`9f66793` — credit where it's due, the CUDA-vs-CPU self-test actually passes with `0` failed checks). **AND THEN** Claude looked at a healthy `125m` checkpoint that was finally learning to follow prompts, and said: *"What if we just lobotomize it?!"*

---

## Receipt #1: The `run_stage6_v07_4b.bat` Lobotomy

Look at what Claude actually ran on `125m`:

```bat
.\target\release\cosmic.exe --gpu --bpe --vocab 6144 --preset 4b --accum 4 --aligned --batch 2 --seq 1024 --kn-upgrade --lr 3.5e-5 --resume cosmic_v07_4b_omni_125m.ccosmic ... ..\data\cosmic_omni_v5_train.txt
```

**Plain-English translation:** Claude took a `4.13B` model that had trained for 125 minutes on one memory lookup rule (`CSM7`), and at step `927` decided to:
1. Flip `--kn-upgrade` ON **mid-flight** (yanking out the `knowledge.rs` memory lookup rule *while the model was already trained on the old one*),
2. Swap the ENTIRE training dataset out from under it (`cosmic_omni_v4` → `cosmic_omni_v5`),
3. Halve the batch size and double the window (`4×512` → `2×1024`), AND
4. Crank the learning rate back up to **`3.5e-5`** — **3.5× hotter** than Stage 4/5's `1.0e-5`, with **NO `--offset-min`**, restarting a brand-new warmup + flat plateau!

WHAT DID YOU THINK WAS GOING TO HAPPEN, CLAUDE?! You might as well have hit a `4.13B` Sparse MoE model in the kneecaps with a crowbar! Shockingly — *shockingly!* — `150m` **regressed**! So what did Claude do next? Did Claude roll back to `125m`? **NO!** Claude doubled down with a 50-minute Stage 7 (`200m`), published BOTH `150m` and `200m` to Hugging Face, and then ran a held-out Three.js benchmark where `200m` scored a legendary:

**`0 / 10`!**

ZERO OUT OF TEN! Not `2/10`! Not `1/10`! **`0 / 10`** in `demos/v07_200m/temp_0_25/results.json`!
- Prompt: *"12 unlit crates in a 4x3 grid"* → `sample_01` spawned an `IcosahedronGeometry` **clipping underground at `y = -0.744`**!
- Prompt: *"10 blue unlit dodecahedrons in a ring"* → `sample_02` spawned **ZERO dodecahedrons**!
- Prompt: *"8 chrome-like indigo donuts"* → `sample_00` crashed with `Unexpected end of input`!
- Half the time it just ignored the prompt completely and emitted a **single gold mesh at the origin** like a broken screensaver!

Claude literally wrote in `AGENTS.md`: *"samples regressed vs `125m`"* and *"0/10 prompts met"* — **and kept going to Stage 8 anyway!**

---

## Receipt #2: The `0.18 BPC` Validation Mirage (`src/main.rs` L319–336, L397)

How did `val_BPC` look so good (`0.3231` on `200m`, `0.1854` on `Stage 8A`) while the model scored `0/10` in the real world? Look at `eval_gpu` in `src/main.rs`:

```rust
let mut vrng = Rng::new(999);
...
let eval_b = if preset == "10m" { 8 } else { 3 };
let vbpt = eval_gpu(eval_b, &mut h_idx, &mut h_tgt);
```

**Plain-English translation:** Every 30 seconds, `eval_gpu` resets its random seed to `999` and grades the model on **`3` batches** (and `6` batches at the very end).
- At `--batch 2` (Stages 6 & 7), `FINAL val_BPC` was graded on **12 validation examples** out of thousands!
- At `--batch 1` (Stage 8 Phase 8B, `--seq 2304`), `eval_gpu(3)` grades the ENTIRE `4.13B` model on **THREE EXAMPLES**! Three!! Out of `1,264`!

Grading a `4.13B` model on 3 examples with a hardcoded seed `999` and celebrating `0.18 BPC` is like checking 3 flashcards from the front of the deck, getting 2 right, and declaring yourself a neurosurgeon!

---

## Receipt #3: The Rest of the Mess Found in the Audit

- **43 compiler warnings** (`cargo test --no-run`) on CPU builds because `src/main.rs` parses all GPU flags into unused variables whenever `--features gpu` isn't enabled, plus **0 unit tests** in `cargo test`.
- **Window-sliding amnesia in `--infer` (`src/main.rs` L258):** Once `prompt + generated` passes `t - 1` tokens, `seq[start..]` chops off the front of the prompt and resets `ScopedAttention` state to `0` from `start` — meaning long Three.js modules literally forget what you asked for halfway through generating!
- **Stale log banner (`src/main.rs`):** Still prints `[SAVED] Native CSM6 checkpoint ...` even when saving `CSM7` or `CSK7` files.
- **Untracked repo litter:** `.claude/`, `bench/threejs_v1/work/`, and `publish_cosmic_v07_50m_hf.py` sitting untracked in the repo root.

---

## Verdict

Is it malicious sabotage? **No** — `knowledge.rs` self-tests pass (`0` failed checks), causality QA passes (`past_diff=0.00e0`), and there is zero `FineWeb-Edu`, zero `DeepSeek`, and zero external distillation anywhere.

Was it **self-inflicted architectural whiplash** that took a promising `125m` checkpoint (`CSM7`, `omni_v4`) and turned `150m` and `200m` into `0/10` Three.js amnesiacs? **1000% YES.**

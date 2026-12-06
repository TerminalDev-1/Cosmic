# Cosmic Attention (Evo): slots that grow and fade (design draft, 2026-12-06)

Copyright (c) 2026 Talmeez Ahmad (Apache-2.0). Idea by Talmeez. Branch `cosmic-evo-v3`. Planning only, nothing built.

## The idea in plain English

Think of the model's long-term memory as a **shelf of small boxes** ("slots"). Each box holds a short stretch of the text, for example the last 8 words' worth of tokens (or 16, or 64: the size is a setting). As the text gets longer, **new boxes get made** and put on the shelf. Each box has a **strength**, like how bright a light is. Every time the model **uses** a box (reads something from it), the light gets brighter. Every step that a box goes unused, the light **dims a little**. The shelf only has so many spots, so when it is full a new box takes the spot of the dimmest one. Boxes that keep being useful (the line that says "two orange cones") stay on the shelf as long as they matter; boxes that never get used (greetings, filler) fade and get replaced.

Nothing here is a separate "wipe" step that gets called. Forgetting is just the dimming that happens as part of the same learned computation, and **the model learns how fast different kinds of boxes should dim** (a box that holds a colour name should dim slowly, a box of filler quickly).

## How a read works (plain English)

When the model needs to remember something, it asks a question ("what colour did the prompt say?"). It compares that question with a short **label** on every box (a one-line summary of what is inside), picks the few best-matching boxes, and then looks **inside** those boxes at the actual tokens. Because the real tokens are kept in the box (not squashed into a blend), what comes back is exact: `0xf97316` comes back as `0xf97316`, not a smudge. That is the answer to the "matrices are fuzzy" problem: the label is only used to *find* the box, the content is kept whole.

## What is in each box

- the **tokens** of its chunk, kept as they are (a chunk is `C` tokens; default `C = 8`, also test `16` and `64`),
- one **label** (a summary used only for finding the box),
- one **strength** number (how alive the box is).

## What happens every token

1. **Fill:** the current token goes into the box being filled. After `C` tokens that box is closed and put on the shelf as a new slot (automatic, it is just how the memory fills). The box being filled can be read too, so the very recent text is always reachable.
2. **Dim:** every slot's strength is multiplied by a number just below 1; how far below is **learned** from the slot's label and what the model is doing now.
3. **Read:** the question is compared with all `P` labels (default `P = 128` slots per layer); the best `k` (default 4) boxes are opened and the model attends over their `k x C` tokens (32 tokens at `C = 8`). Slots count in proportion to their strength.
4. **Brighten:** the boxes that were read strongly get their strength pushed back up.
5. **Make room:** if the shelf is full when a box closes, the weakest slot is replaced.

Cost per token is constant: `P` label comparisons plus attention over `k x C` tokens (about 40,000 multiply-adds per layer at the defaults), no matter how long the text is. It is attention, but over a few dozen tokens chosen by the model, never over the whole context.

## What it replaces

- **`knowledge.rs`** (the token lookup table): gone. Slots find things by label, not by token id, so there is no vocabulary limit and nothing is tied to the tokenizer.
- **The hard-coded WIPE** (every 128 tokens, shrink the state if it is too big): gone. On the 1.5B it never fires anyway; for long-range memory, fading does its job. The short-range memory (Scoped Attention) already has its own learned forget gate, so it needs nothing added.
- **Rooms / Address Rooms** from `ROOMS_SPEC.md`: slots are the simpler version of the same idea and become the lead design; the rooms arms stay as comparisons.

## Why this is not the Phase 0 Cosmic Attention again

Phase 0 (`COSMIC_V2.md`) had 64 slots that the model **wrote to by content** every token, so each slot became a blend of many tokens: needle recall fell from `100%` to `14.55%` and it ran `33%` slower. Here a slot is a **real, closed stretch of text kept token for token**, created on a fixed schedule; only the finding (labels) and the fading are learned. That keeps recall exact. It still has to be proven.

## What can go wrong

- The model may learn to leave all strengths near 1 (nothing fades) or let everything fade: watch the strength histogram.
- Dim boxes may be thrown away that were needed later: test with early key information followed by a lot of filler, longer than the shelf (`P x C` tokens).
- Too many boxes read at once costs speed; `k` and `C` are the knobs (`C = 64` reaches further but is blurrier to find inside).
- Training has to teach the labels and the dimming with only the loss as a teacher; the old MoE router collapse is the warning (use a mild "use all slots" nudge and slot-use diagnostics).

## Tests (50M A/B, 12 min each, same data and seed)

Arms: **baseline** (table + WIPE as today), **Slots `C = 8`**, **Slots `C = 64`**, **Rooms + table** (parity), **Rooms + Address codes**. Metrics: needle recall (must stay at the baseline's level), a **fade test** (key fact early, filler longer than the shelf, then ask for it), drill attribute accuracy, prompt-shuffle gap, loop rate, tok/s, plus slot-use and strength diagnostics. A design stays only if it beats the baseline on drills or the shuffle gap, matches needle recall, and costs at most 20% speed.

## For the released 1.5B

Same safe route as before: the slots branch is added with its output switched to zero, then taught in a post-training run; the old `knowledge.rs` path is switched off for a growing share of steps until it can be removed. PromptReader (`PLATEAU_PLAN.md`) is independent and combines with this.

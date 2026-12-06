# Cosmic Attention (Evo): slots that grow and fade (design draft, 2026-12-06)

Copyright (c) 2026 Talmeez Ahmad (Apache-2.0). Idea by Talmeez. Branch `cosmic-evo-v3`. Planning only, nothing built.

## DECISION (rev. 3, Talmeez 2026-12-06): Cosmic Context only, tokens read it directly. Star Slots dropped from the lead design.

**Why:** the star-slot crew turns the model into a clerk that has to go ask the waiting room whether they are done yet: every token waits on a middleman that re-reads the context for it. That is extra cost, extra moving parts and one more thing the loss has to teach. Talmeez's call: **Cosmic never needed exact recall. What it needs is Cosmic Context.**

**The design now:**
- **One Cosmic Context** per layer: a fixed-size, self-cleaning window of entries (strength brightens on use, dims otherwise, the dimmest makes way when full).
- **Tokens read the context directly.** The current token's question is compared with every entry and it takes what matches. No crew, no middleman.
- **The context reads tokens directly.** Every new token writes its own entry, and entries update from the tokens that read them (a read brightens the entry). Traffic goes both ways, token to context and context to token, with nothing in between.
- **Cost about 1%:** a 2,048-entry context with a 128-wide handle is about 260,000 multiply-adds per layer, about 3 million per token over 12 layers, against the 307 million the experts already do (back-of-envelope, to be measured). Constant per token, no growth with length.
- **Exact recall is no longer a requirement.** The context is a soft, self-cleaning memory, not a lookup that must return the identical token. The old gate "keep needle recall at 100%" is **demoted to a diagnostic** (we still measure it and report it honestly, it just does not veto the design). Gates that decide the design: prompt-shuffle gap and drill accuracy up, loops down, speed cost <= 20%.
- **Replaces `knowledge.rs` and the hard-coded WIPE**, as before. Honest risk, written down so it is not forgotten: Step 0 showed the released model leans hard on `knowledge.rs` recall, so the replacement must be taught in with the old path handed over gradually (zero-initialised branch + path dropout), not ripped out of the 1.5B in one go.

**Star Slots:** moved to "optional comparison arm, only if direct read plateaus". Not built first. PromptReader stays an independent item (or, later, one reserved region of the context).

**Test plan (replaces "test both"):** 50M A/B, 12 min each on `cosmic_omni_v6`: baseline vs **Cosmic Context direct read** (lead). The Star Slots arm is run only if the lead arm shows a clear gap it might close. Kernels do not exist yet, so the first test is the real engine build (forward, chunk-replay backward, CPU reference, self-test, decoder support, `CCTX` trailing checkpoint section). A throwaway PyTorch scouting script (`tools/ctx_scout.py`, synthetic fact-recall task) exists but is **uncommitted scouting only** and decides nothing.

**First kernels (2026-12-06, `cuda/cosmic_context.cuh`, standalone test `cuda/ctx_selftest.cu`, not yet wired into `cosmic_gpu.cu`):** forward + chunk-replay backward for the direct-read Cosmic Context (read = softmax over `q.K/sqrt(S) + log(strength)`, then dim / brighten, then the write REPLACES the dimmest entry, so entries are never blended; strength, dimming rate and slot choice carry no gradient in this first version, so `z` gets zero gradient and the learned-dimming-rate path is a later step). Self-test vs a CPU double reference and finite differences (strength and slot frozen from the unperturbed run, 107 tokens, evicting): `N=24,S=16` fwd err `3.5e-7`, bwd rel err `1.4e-7`; `N=64,S=32` `1.2e-6` / `6.3e-7`; **0 failed checks, PASS**.
**Honest speed finding: the FLOP count is about 1% but this kernel is NOT cheap.** One block per sequence walking the tokens in order only uses `B` of the card's SMs and is memory-bound (it re-reads all `N x S` keys every token). Measured per layer, x12 layers, one micro-step (the 1.5B's whole micro-step is about 1.2 s): `B=4,T=1024,N=256,S=64`: fwd `295 ms` + bwd `940 ms`; `N=512`: `565 + 2,091 ms`; `B=2,N=2048,S=128`: `1,945 + 11,222 ms`. So as written it costs more than the model itself. **Next engineering step before any A/B: parallelise it** (split the `N` entries across blocks of one sequence with a cross-block softmax, keep K as BF16, and/or process a chunk of queries against the entries as a matrix multiply since entries only change at the write slot, plus store only the replaced rows instead of full per-step state copies in backward). The self-test is the safety net for that rewrite.

Everything below this block is the earlier drafts. Where they say star slots are the lead, or that needle recall must stay at 100%, this block wins.

## Naming and structure (rev. 2, Talmeez 2026-12-06): Cosmic Context + Star Slots (superseded by rev. 3 above)

Two parts, two names. Earlier sections below used "slots" for storage boxes and "pool" for the big store; those names are replaced:

- **Cosmic Context** = the big context window (what I called the pool). A very large store of everything so far, one entry per token, fixed size. Entries have a learned strength: used entries brighten, unused ones dim, and the dimmest is discarded when the context is full. This is the memory; it keeps exact tokens.
- **Star Slots** = the attention (what I earlier called slots, but as readers, not storage boxes). A small crew of slots (default 64 per layer) that stay awake the whole time. Each star slot keeps a short note of **what it is looking for and what it found**, goes through the Cosmic Context to pick out what matters, and updates its note. Tokens do not read the context token by token; they ask the star slots.
- **"Our attention, not normal attention":** normal attention makes every token compare itself with every earlier token (cost grows with the square of the length). Here tokens only talk to a **fixed small crew**, and the crew only reads a **fixed-size, self-cleaning context**: cost per token stays constant, and nothing is token-to-token.

Plain-English picture: the Cosmic Context is a big notebook that tidies itself (old unused lines fade out). The star slots are a small team of readers who sit over the notebook. One reader might keep re-reading what the prompt asked for ("two orange cones"), another might track what the code has written so far. Nobody assigns those jobs; the model learns them. When a token needs to know something, it asks the team, not the whole notebook.

**Why this is not the Phase 0 Cosmic Attention again:** Phase 0 had slots that had to *carry* everything they knew in their own blended state (needle recall fell from `100%` to `14.55%`). Star slots only carry *what to look for*; the exact content lives in the Cosmic Context, so recall can stay exact.

**Cost (honest, back-of-envelope, to be measured):** tokens asking the crew is cheap. The crew reading the context is the expensive part: it grows with (number of star slots) x (context size). Reading every entry costs about 0.8 billion multiply-adds per token at 64 slots x 8,192 entries (2.6x what the experts do), so the crew has to read **sparsely**: score entries with a small 16-number sketch, pick the best few and read those in full, and/or refresh the slots only every 8 tokens. Target: at most +20-30% compute per token. The earlier "about 1%" figure only holds if a single token reads the context directly with no crew.

**A/B arms (50M, 12 min each):** baseline; **Cosmic Context + direct read** (tokens read the context themselves, no star slots: the cheap safe arm); **Cosmic Context + Star Slots** (tokens only ask the crew: the pure Cosmic attention); **both together**. The comparison decides whether the crew earns its extra cost. PromptReader (`PLATEAU_PLAN.md`, E) is the special case of one star slot that reads the prompt; if star slots work, E is built in, not separate.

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

## Plain-English glossary (the terms that were used earlier)

- **Vector:** a list of numbers that describes something (a token, an idea). Here a list of 128 numbers, like 128 dial settings. Two things with similar meaning have similar dial settings.
- **Matrix memory (rejected):** one grid of numbers where every fact is written on top of the others, like writing many notes on the same sheet in the same spot. You can read a note back, but the others bleed into it, so recall is blurry.
- **Table (today's `knowledge.rs`):** a list indexed by the token's own name ("the last place the word `0x` appeared"). Exact, but only knows token names, so it is stuck to the tokenizer and only remembers the latest place.
- **Address Rooms (the idea I wrote earlier):** instead of using the token's name as the address, the model invents its own address for each memory, like drawer labels it makes up. The address has two parts, a row label and a column label picked from two short lists of 64 labels (the "codebooks"), which gives `64 x 64 = 4,096` drawers from only 128 labels. "Straight-through" is just the training trick that lets the model learn which label to pick, and "codebook collapse" would mean it only ever uses a few drawers. Superseded by the box shelf and the pool below, which need no addresses at all.
- **Router:** the part that decides which room or box to open.
- **Summary / label:** a short description of a box's content, used only to find the box.
- **Top-k and softmax:** pick the best few matches, then blend them by how well they match.

## Cosmic Pool: one big room (Talmeez, 2026-12-06; Rooms scrapped)

**The idea in plain English:** drop the many rooms. There is **one big pool of context**. Every token goes into it. The pool has a fixed size; when it is full, the model **discards the entries it no longer needs** and keeps the ones that matter. Each entry has the same learned strength as a box on the shelf: reading it brightens it, not using it dims it, and the dimmest entry is the one that makes way for a new token.

**How it relates to the slots:** this is the same design with the box size set to 1 token (`C = 1`). Slots (`C = 8` or `64`) group tokens into boxes; the pool keeps each token on its own.

**What it simplifies:** no labels or two-step finding (open the best boxes, then look inside). Each entry carries its own finding handle, and the model looks across the whole pool directly. Exact recall, no summaries, no rooms to route between.

**What it costs, honestly:** that is real attention, just over a bounded pool instead of over all earlier text. Per token and per layer the model compares its question with every entry in the pool: with a 2,048-entry pool and a 128-wide handle that is about 260,000 multiply-adds per layer, about 3 million per token over 12 layers, roughly 1% of the 307 million the experts already do (back-of-envelope, to be measured). It does not grow with context length because the pool is a fixed size. In training it costs like ordinary attention over a 2,048-token window (a fused kernel is needed). It also gives up the "no `Q x K^T` attention" rule in its strict form; Talmeez's decision, on the grounds that a fixed-size pool with learned discarding is native to Cosmic and constant cost.

**A/B arms (50M, 12 min each):** baseline; **Pool `C = 1`**; Slots `C = 8`; Slots `C = 64`. Pool vs Slots decides whether the box grouping earns its complexity. Pool size is a flag (`P = 1,024 / 2,048`, with a long-context arm where the filler is longer than the pool, to test the discarding).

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

Arms: **baseline** (table + WIPE as today), **Pool `C = 1`**, **Slots `C = 8`**, **Slots `C = 64`**. (Rooms arms dropped: Rooms are scrapped.) Metrics: needle recall (must stay at the baseline's level), a **fade test** (key fact early, filler longer than the shelf, then ask for it), drill attribute accuracy, prompt-shuffle gap, loop rate, tok/s, plus slot-use and strength diagnostics. A design stays only if it beats the baseline on drills or the shuffle gap, matches needle recall, and costs at most 20% speed.

## For the released 1.5B

Same safe route as before: the slots branch is added with its output switched to zero, then taught in a post-training run; the old `knowledge.rs` path is switched off for a growing share of steps until it can be removed. PromptReader (`PLATEAU_PLAN.md`) is independent and combines with this.

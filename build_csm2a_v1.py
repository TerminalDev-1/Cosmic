"""
build_csm2a_v1.py - corpus `csm2a_v1` for CSM2A-1.5B, the first model trained from scratch on the CSM2A engine
(Cosmic's second architecture generation). Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

Four pillars, all in the `User: ...\\nAssistant: ...\\n<|eot|>` chat format the engine's --aligned mode trains on:
  * English: TinyStories stories behind varied story requests (named-character requests where the story names one,
    so the prompt matters), FineWeb-Edu paragraphs as "continue this passage" tasks, and the chat replay already in
    cosmic_omni_v4 (SmolTalk / Alpaca / broad Q&A).
  * Identity: new CSM2A-1.5B identity Q&A (many phrasings, held-out phrasings for val). Every older identity line
    (Cosmic v0.6 / v0.7) is dropped.
  * Three.js: v6 requirement drills + minimal pairs (prompt binding), harness-verified v5 programs and v6 flair
    programs (GLSL shaders, pendulums, showcase scenes) that fit the token window.
  * Basic coding: v4's compiled/verified Python + JavaScript tasks, math, logic and code tracing.
Sizes are set as token budgets per pillar. Benchmark prompts (bench/threejs_v1, bench/threejs_flair_v1) never enter
train, and no val prompt appears in train. Zero distillation: no external model wrote any of it.

  python build_csm2a_v1.py --data <smol_exp/data> --tok cosmic_bpe_6144.cbpe --bench-dir bench --out-dir <dir>
"""

import argparse
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "tools"))
from cosmic_bpe import CosmicBPE  # noqa: E402

EOT = "<|eot|>"
THREE_RE = re.compile(r"three\.?js|THREE\.", re.I)
OLD_IDENTITY_RE = re.compile(r"Cosmic (Alpha )?v0\.\d|I'm Cosmic|I am Cosmic|Cosmic architecture", re.I)  # drops v4 identity
STALE_ID_RE = re.compile(r"Cosmic (Alpha )?v0\.\d|I'm Cosmic|I am Cosmic")  # old identity left in train (should be 0)


def split_examples(text):
    out = []
    for raw in text.replace("\r\n", "\n").split("\n\nUser: "):
        raw = raw.strip()
        if not raw:
            continue
        if not raw.startswith("User: "):
            raw = "User: " + raw
        if "\nAssistant: " in raw:
            out.append(raw)
    return out


def prompt_of(text):
    return text[: text.find("\nAssistant: ")]


def ex(q, a):
    return f"User: {q}\nAssistant: {a}\n{EOT}"


def clean(s):
    return (s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
            .replace("—", " - ").replace("–", "-").replace("…", "...").strip())


# ----------------------------------------------------------------------------------------------- identity
NAME = "CSM2A-1.5B"
ID_FACTS = {
    "who": [
        f"I'm {NAME}, a language model built by Talmeez Ahmad. I'm the first model trained on CSM2A, the second "
        "generation of the Cosmic architecture, written from scratch in pure Rust and CUDA.",
        f"Hi! I'm {NAME}. Talmeez Ahmad built me from scratch in pure Rust and CUDA, with no PyTorch. I'm the first "
        "model on the CSM2A architecture.",
        f"I'm {NAME}, part of Talmeez Ahmad's Cosmic family of models, and the first one trained on the CSM2A architecture.",
    ],
    "creator": [
        "Talmeez Ahmad created me. He designed the Cosmic architecture and wrote the whole training engine in Rust and CUDA.",
        "I was built by Talmeez Ahmad, from the architecture to the training engine to the data I learned from.",
    ],
    "size": [
        f"{NAME} has about 1.5 billion parameters. It's a sparse mixture of experts: each layer has 14 experts and "
        "each token only uses 2 of them, so only about 0.3 billion parameters do the work for any one token.",
        "About 1.5 billion parameters in total, spread over 14 experts per layer. Only 2 experts run for each token, "
        "so I'm much cheaper to run than my total size suggests.",
    ],
    "arch": [
        "I don't use the attention mechanism of a Transformer. I read text one token at a time and carry a fixed-size "
        "state forward, so my memory use doesn't grow with the length of the conversation. On top of that I have a "
        "direct-indexed recall bus (knowledge.rs) for copying exact details from earlier in the text.",
        "I'm a streaming model: I process one token at a time with a constant-size state instead of comparing every "
        "token with every other token like a Transformer does. A separate recall bus lets me look up exact earlier details.",
    ],
    "training": [
        "I was trained from scratch on a single 8 GB GPU. My weights were trained directly in 4 bits with Cosmic "
        "Quantization, instead of being compressed after training, which is how a model my size fits on a card that small.",
        "From scratch, on one 8 GB graphics card, with no distillation from other models. My weights learned in 4-bit "
        "form during training (Cosmic Quantization).",
    ],
    "skills": [
        "I can chat in English, tell short stories, write Three.js 3D scenes, and write basic Python and JavaScript. "
        "I'm a small first model, so double-check my code before you rely on it.",
        "My strengths are English conversation and stories, Three.js scenes (shapes, materials, lights, animation), "
        "and simple Python and JavaScript functions. I can make mistakes, so test what I write.",
    ],
}
ID_QUESTIONS = {
    "who": ["Who are you?", "Hey there, who are you?", "What are you?", "Introduce yourself.", "What's your name?",
            "Tell me about yourself.", "Hi! What should I call you?", "Which model am I talking to?",
            "Are you ChatGPT?", "Are you Gemini?", "What model are you?", "who r u"],
    "creator": ["Who made you?", "Who created you?", "Who built you?", "Who is your developer?",
                "Which company made you?", "Who trained you?"],
    "size": ["How big are you?", "How many parameters do you have?", "What size model are you?",
             "Are you a mixture of experts?", "How many experts do you have?"],
    "arch": ["Are you a Transformer?", "What architecture are you?", "How do you work?",
             "Do you use attention?", "What is CSM2A?"],
    "training": ["How were you trained?", "What hardware were you trained on?", "Were you distilled from another model?",
                 "How do you fit on a small GPU?"],
    "skills": ["What can you do?", "What can you help me with?", "What are you good at?", "Can you code?",
               "What languages can you write?"],
}
# held out for val: phrasings never seen in train
ID_VAL_QUESTIONS = {
    "who": ["Hello, who am I speaking with?", "Could you introduce yourself briefly?"],
    "creator": ["Who is responsible for building you?"],
    "size": ["What's your parameter count?"],
    "arch": ["Explain your architecture in simple terms."],
    "training": ["Tell me how you were trained."],
    "skills": ["What kinds of tasks can you handle?"],
}


def make_identity(rng, n, questions):
    keys = list(questions)
    out = []
    for _ in range(n):
        k = rng.choice(keys)
        q = rng.choice(questions[k])
        a = rng.choice(ID_FACTS[k])
        if k == "who" and rng.random() < 0.4:  # sometimes add a second fact, like a real introduction
            a = a + " " + rng.choice(ID_FACTS[rng.choice(["skills", "size", "training"])])
        out.append(ex(q, a))
    return out


# ----------------------------------------------------------------------------------------------- English
STORY_GENERIC = ["Tell me a short story.", "Write a short story for kids.", "Can you tell me a bedtime story?",
                 "Write a simple story for a young child.", "Tell me a story with a happy ending.",
                 "I'd like a short children's story, please.", "Write a little story.",
                 "Make up a short story for my little sister."]
STORY_NAMED = ["Write a short story about {n}.", "Tell me a story about a character named {n}.",
               "Can you write a bedtime story where the main character is {n}?",
               "Write a children's story starring {n}."]
NAMED_RE = re.compile(r"\bnamed ([A-Z][a-z]+)")
STOPNAMES = {"The", "He", "She", "They", "It", "One", "Once", "Mom", "Dad"}


def stories(path, rng, budget_chars, avoid=None):
    text = open(path, encoding="utf-8", errors="ignore").read()
    raw = [clean(s) for s in text.split("<|endoftext|>")]
    raw = [s for s in raw if 300 <= len(s) <= 2400]
    rng.shuffle(raw)
    out, used = [], 0
    for s in raw:
        if used >= budget_chars:
            break
        m = NAMED_RE.search(s)
        if m and m.group(1) not in STOPNAMES and rng.random() < 0.6:
            q = rng.choice(STORY_NAMED).format(n=m.group(1))
        else:
            q = rng.choice(STORY_GENERIC)
        e = ex(q, s)
        if avoid and prompt_of(e) in avoid and q in STORY_GENERIC:
            pass  # generic prompts repeat by design; only the answer differs
        out.append(e)
        used += len(s)
    return out


PASSAGE_FRAMES = ['Continue this passage:\n"{s}"', 'Keep writing from here:\n"{s}"',
                  'Write the rest of this paragraph:\n"{s}"', 'Finish this text:\n"{s}"']
SENT_RE = re.compile(r"(?<=[.!?])\s+")


def passages(path, rng, budget_chars):
    out, used = [], 0
    lines = [clean(l) for l in open(path, encoding="utf-8", errors="ignore").read().split("\n")]
    lines = [l for l in lines if 500 <= len(l) <= 2000 and l.count(" ") > 60]
    rng.shuffle(lines)
    for l in lines:
        if used >= budget_chars:
            break
        parts = SENT_RE.split(l, maxsplit=1)
        if len(parts) < 2 or not (40 <= len(parts[0]) <= 300) or len(parts[1]) < 200:
            continue
        out.append(ex(rng.choice(PASSAGE_FRAMES).format(s=parts[0]), parts[1]))
        used += len(l)
    return out


# ----------------------------------------------------------------------------------------------- main
def take_tokens(pool, budget, toklen, rng):
    rng.shuffle(pool)
    out, used = [], 0
    for e in pool:
        if used >= budget:
            break
        out.append(e)
        used += toklen(e)
    return out, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--bench-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--tok-threejs", type=float, default=16e6)
    ap.add_argument("--tok-code", type=float, default=11e6)
    ap.add_argument("--tok-stories", type=float, default=9e6)
    ap.add_argument("--tok-passages", type=float, default=5e6)
    ap.add_argument("--identity", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=2026_12_05_2)
    a = ap.parse_args()
    t0 = time.time()
    rng = random.Random(a.seed)
    tok = CosmicBPE(a.tok)
    cache = {}

    def toklen(e):
        n = cache.get(e)
        if n is None:
            n = cache[e] = sum(tok.sft_lengths(e))
        return n

    fit = lambda e: toklen(e) <= a.max_tokens  # noqa: E731
    D = lambda f: os.path.join(a.data, f)  # noqa: E731
    rd = lambda f: split_examples(open(D(f), encoding="utf-8").read())  # noqa: E731

    bench = set()
    for b in ("threejs_v1", "threejs_flair_v1"):
        p = os.path.join(a.bench_dir, b, "specs.jsonl")
        if os.path.exists(p):
            bench |= {json.loads(l)["prompt"].split("\nAssistant: ")[0] for l in open(p, encoding="utf-8")}
    print(f"[bench] {len(bench)} benchmark prompts excluded from train", flush=True)

    v4_tr, v4_va = rd("cosmic_omni_v4_train.txt"), rd("cosmic_omni_v4_val.txt")
    v5_tr, v5_va = rd("cosmic_omni_v5_train.txt"), rd("cosmic_omni_v5_val.txt")
    v6_tr, v6_va = rd("cosmic_omni_v6_train.txt"), rd("cosmic_omni_v6_val.txt")
    fl_tr, fl_va = rd("cosmic_omni_v6_flair_train.txt"), rd("cosmic_omni_v6_flair_val.txt")
    print(f"[load] v4 {len(v4_tr)}/{len(v4_va)} v5 {len(v5_tr)}/{len(v5_va)} v6 {len(v6_tr)}/{len(v6_va)} "
          f"flair {len(fl_tr)}/{len(fl_va)} ({time.time() - t0:.0f}s)", flush=True)

    known = set(v4_tr) | set(v4_va) | set(v5_tr) | set(v5_va)
    # Three.js pool: drills + minimal pairs (v6, not copies of v5/v4) + verified v5 + flair programs
    three_tr = {e for e in v6_tr + fl_tr if THREE_RE.search(e) and e not in known}
    three_tr |= {e for e in v5_tr if THREE_RE.search(e)}
    three_va = {e for e in v6_va + fl_va if THREE_RE.search(e) and e not in known} | {e for e in v5_va if THREE_RE.search(e)}
    # coding / reasoning / chat pool: v4 without its template Three.js and without old identity lines
    keep = lambda e: not THREE_RE.search(e) and not OLD_IDENTITY_RE.search(e)  # noqa: E731
    code_tr = [e for e in v4_tr if keep(e)]
    code_va = [e for e in v4_va if keep(e)]
    print(f"[pools] three {len(three_tr)}/{len(three_va)} code+chat {len(code_tr)}/{len(code_va)} "
          f"(dropped old identity: {sum(1 for e in v4_tr if OLD_IDENTITY_RE.search(e))})", flush=True)

    val_prompts = set()
    three_va = [e for e in sorted(three_va) if fit(e)]  # sorted: sets iterate in a per-process random order
    code_va = [e for e in code_va if fit(e)]
    rng.shuffle(three_va)
    rng.shuffle(code_va)
    three_va, code_va = three_va[:1200], code_va[:700]
    val_prompts |= {prompt_of(e) for e in three_va + code_va}

    three_pool = [e for e in sorted(three_tr) if prompt_of(e) not in bench and prompt_of(e) not in val_prompts and fit(e)]
    code_pool = [e for e in code_tr if prompt_of(e) not in val_prompts and fit(e)]
    print(f"[fit] three {len(three_pool)} code {len(code_pool)} <= {a.max_tokens} toks ({time.time() - t0:.0f}s)", flush=True)
    three, t_three = take_tokens(three_pool, a.tok_threejs, toklen, rng)
    code, t_code = take_tokens(code_pool, a.tok_code, toklen, rng)

    # English: char budgets from a measured chars/token on a sample
    st_all = stories(D("tinystories_train_120m.txt"), rng, a.tok_stories * 5.0)
    ps_all = passages(D("fineweb_edu_train_120m.txt"), rng, a.tok_passages * 5.0)
    st = [e for e in st_all if fit(e)]
    ps = [e for e in ps_all if fit(e)]
    st, t_st = take_tokens(st, a.tok_stories, toklen, rng)
    ps, t_ps = take_tokens(ps, a.tok_passages, toklen, rng)
    st_va = [e for e in stories(D("tinystories_val_4m.txt"), random.Random(a.seed + 1), 400_000) if fit(e)][:400]
    ps_va = [e for e in passages(D("fineweb_edu_val_4m.txt"), random.Random(a.seed + 2), 400_000) if fit(e)][:300]
    print(f"[english] stories {len(st)} ({t_st / 1e6:.2f}M tok) passages {len(ps)} ({t_ps / 1e6:.2f}M tok) "
          f"({time.time() - t0:.0f}s)", flush=True)

    ident = make_identity(rng, a.identity, ID_QUESTIONS)
    ident_va = make_identity(random.Random(a.seed + 3), 120, ID_VAL_QUESTIONS)

    train = three + code + st + ps + ident
    val = three_va + code_va + st_va + ps_va + ident_va
    # the story / passage / identity request wording repeats by design (the answer differs); every other val prompt
    # is checked against train
    tr_p = {prompt_of(e) for e in train}
    leak = [e for e in val if prompt_of(e) in tr_p and not prompt_of(e).startswith(("User: Write a short story about",
            "User: Tell me a story about", "User: Can you write a bedtime", "User: Write a children's story"))
            and prompt_of(e)[6:] not in STORY_GENERIC]
    val = [e for e in val if e not in leak]
    rng.shuffle(train)
    rng.shuffle(val)
    os.makedirs(a.out_dir, exist_ok=True)
    trp, vap = os.path.join(a.out_dir, "csm2a_v1_train.txt"), os.path.join(a.out_dir, "csm2a_v1_val.txt")
    open(trp, "w", encoding="utf-8", newline="\n").write("\n\n".join(train) + "\n")
    open(vap, "w", encoding="utf-8", newline="\n").write("\n\n".join(val) + "\n")
    t_id = sum(toklen(e) for e in ident)
    tot = t_three + t_code + t_st + t_ps + t_id
    summary = dict(
        train_examples=len(train), val_examples=len(val), train_tokens=tot,
        tokens={"threejs": t_three, "code_chat": t_code, "stories": t_st, "passages": t_ps, "identity": t_id},
        share={k: round(v / tot, 3) for k, v in
               {"threejs": t_three, "code_chat": t_code, "english": t_st + t_ps, "identity": t_id}.items()},
        examples={"threejs": len(three), "code_chat": len(code), "stories": len(st), "passages": len(ps), "identity": len(ident)},
        val_examples_by_pillar={"threejs": len(three_va), "code_chat": len(code_va), "stories": len(st_va),
                                "passages": len(ps_va), "identity": len(ident_va)},
        max_example_tokens=max(toklen(e) for e in train),
        bench_prompts_in_train=len(bench & tr_p), val_leaks_dropped=len(leak),
        old_identity_lines_in_train=sum(1 for e in train if STALE_ID_RE.search(e)),
        examples_without_eot=sum(1 for e in train if not e.rstrip().endswith(EOT)),
        train_mb=round(os.path.getsize(trp) / 1e6, 2), val_mb=round(os.path.getsize(vap) / 1e6, 2),
        seconds=round(time.time() - t0, 1),
    )
    json.dump(summary, open(os.path.join(a.out_dir, "csm2a_v1_stats.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

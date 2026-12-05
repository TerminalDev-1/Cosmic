"""attr_marks.py - mark the prompt-dependent attribute spans of a Three.js answer for `--attr-weight` training.
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

The engine (`--aligned --attr-weight W`) strips the markers ATTR_OPEN / ATTR_CLOSE and scales the gradient of every
answer token that overlaps a marked span by W, so the model is pushed hardest on the tokens it gets wrong most: the
ones that must copy the request (colour hex and name, shape noun and geometry, material, count). The reported loss
stays unweighted.

What gets marked comes from the example's harness `checks` (the generator's own spec), never from guessing:
  * every `0x......` of a checked mesh colour / emissive colour,
  * every checked geometry name (`TorusGeometry`) and material name (`MeshPhongMaterial`),
  * the count (`8 x`, `< 8`) when the spec fixes it at more than one mesh,
  * in the <think> requirements line, the colour name before `->` and the shape noun after `N x`,
  * (csm2a_v5) the animation after `Animation:`, the compound object kind (tree, table, ...), the particle count, and
    the code fence language (`html` page vs `javascript` module), so the answer format follows the request.
Only the answer is marked (the prompt is masked from the loss anyway).
"""
import re

ATTR_OPEN, ATTR_CLOSE = "\x01", "\x02"
SEP = "\nAssistant: "
REQ_COLOR_RE = re.compile(r"\bcolor ([a-z][a-z ]*?) -> 0x[0-9a-f]{6}")
REQ_NOUN_RE = re.compile(r"Requirements: \d+ x ([a-z][a-z ]*?) ->")
# added for csm2a_v5: animation, compound object kind, particle count, answer format (module vs HTML page)
ANIM_RE = re.compile(r"Animation: ([a-z][a-z ]*?)(?=[.:])")
COMPOUND_RE = re.compile(r"Requirements: (snowman|tree|house|table|toy car|car|windmill|lamp)\b")
FENCE_RE = re.compile(r"```(html|javascript)\b")


def _spans(ans, checks):
    out = []

    def add_all(lit):
        for m in re.finditer(re.escape(lit), ans):
            out.append((m.start(), m.end()))

    for m in (checks or {}).get("meshes", []) or []:
        for k in ("color", "emissive"):
            if isinstance(m.get(k), int):
                add_all(f"0x{m[k]:06x}")
        for k in ("geometry", "material"):
            if isinstance(m.get(k), str) and m[k]:
                add_all(m[k])
        n = m.get("min")
        if isinstance(n, int) and n > 1 and m.get("max") == n:
            for rx in (rf"(?<![\w.]){n}(?= x )", rf"(?<=< ){n}(?![\w.])"):
                out += [(x.start(), x.end()) for x in re.finditer(rx, ans)]
    n = (checks or {}).get("points")
    if isinstance(n, int) and n > 1:
        out += [(x.start(), x.end()) for x in re.finditer(rf"(?<![\w.]){n}(?= points)", ans)]
    for rx in (REQ_COLOR_RE, REQ_NOUN_RE, ANIM_RE, COMPOUND_RE, FENCE_RE):
        out += [x.span(1) for x in rx.finditer(ans)]
    out.sort()
    merged = []
    for s, e in out:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
        else:
            merged.append((s, e))
    return merged


def mark(text, checks):
    """text with every attribute span of its answer wrapped in ATTR_OPEN ... ATTR_CLOSE (unchanged if none)."""
    if SEP not in text:
        return text
    head, ans = text.split(SEP, 1)
    sp = _spans(ans, checks)
    if not sp:
        return text
    parts, last = [], 0
    for s, e in sp:
        parts += [ans[last:s], ATTR_OPEN, ans[s:e], ATTR_CLOSE]
        last = e
    parts.append(ans[last:])
    return head + SEP + "".join(parts)


def strip(text):
    return text.replace(ATTR_OPEN, "").replace(ATTR_CLOSE, "")


if __name__ == "__main__":  # self-test on generated examples
    import random
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import threejs_synth as T
    rng = random.Random(7)
    n_ex = n_marked = 0
    for i in range(300):
        ex = T.generate(rng)[0]
        if not ex.get("checks"):
            continue
        mk = mark(ex["text"], ex["checks"])
        assert strip(mk) == ex["text"], "marking changed the text"
        assert mk.split(SEP, 1)[0] == ex["text"].split(SEP, 1)[0], "prompt was marked"
        n_ex += 1
        n_marked += mk.count(ATTR_OPEN) > 0
        if i < 2:
            print(mk.replace(ATTR_OPEN, "[[").replace(ATTR_CLOSE, "]]")[:900], "\n-----")
    print(f"self-test ok: {n_marked}/{n_ex} examples have marked spans; strip(mark(x)) == x on all")

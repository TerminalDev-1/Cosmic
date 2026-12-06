"""
threejs_synth.py - Compositional, verifiable synthetic Three.js task generator for Cosmic.
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

Every example is built from an explicit SPEC (shapes, colors, materials, layout, animation,
lighting, interaction...). The spec drives three things at once:
  1. the user prompt (many phrasings, synonyms and clause orders),
  2. a short <think> checklist that restates every requirement and the floor math,
  3. the JavaScript answer,
and a machine-checkable `checks` dict that tools/threejs_harness.mjs verifies by running the
code against real three.js. Only examples that pass are written to the corpus.

No external model is used anywhere (zero distillation): all text and code is generated here.
"""

import math
import random

EOT = "<|eot|>"

COLORS = [
    ("cyan", 0x00E5FF), ("purple", 0xA855F7), ("coral", 0xFF6B4A), ("emerald", 0x10B981),
    ("gold", 0xF59E0B), ("crimson", 0xEF4444), ("indigo", 0x6366F1), ("sky blue", 0x38BDF8),
    ("amber", 0xFBBF24), ("rose", 0xF43F5E), ("teal", 0x14B8A6), ("lime", 0x84CC16),
    ("orange", 0xF97316), ("silver", 0xCBD5E1), ("magenta", 0xD946EF), ("cobalt", 0x2563EB),
    ("red", 0xDC2626), ("neon green", 0x22C55E), ("white", 0xFFFFFF), ("pink", 0xEC4899),
    ("yellow", 0xFACC15), ("navy", 0x1E3A8A), ("brown", 0x92400E), ("gray", 0x6B7280),
    ("mint", 0x6EE7B7), ("lavender", 0xC4B5FD), ("turquoise", 0x2DD4BF), ("maroon", 0x7F1D1D),
    ("peach", 0xFDBA74), ("olive", 0x65A30D), ("violet", 0x8B5CF6), ("blue", 0x3B82F6),
    ("green", 0x16A34A), ("beige", 0xE7D7B1), ("charcoal", 0x374151), ("black", 0x111111),
]
DARK_BG = [("near-black", 0x0B0F19), ("dark navy", 0x0F172A), ("charcoal", 0x111827),
           ("deep purple", 0x1E1B4B), ("dark teal", 0x042F2E), ("graphite", 0x18181B)]
LIGHT_BG = [("sky blue", 0x87CEEB), ("pale gray", 0xE5E7EB), ("soft cream", 0xFDF6E3),
            ("light blue", 0xBFDBFE)]
FLOORS = [0x1E293B, 0x334155, 0x3F3F46, 0x14532D, 0x78716C, 0x9CA3AF, 0x262626]


def hx(c):
    return f"0x{c:06x}"


def num(x):
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return s if s not in ("-0", "") else "0"


NUM_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
             9: "nine", 10: "ten", 12: "twelve"}


def count_phrase(rng, n):
    if n in NUM_WORDS and rng.random() < 0.55:
        return NUM_WORDS[n]
    return str(n)


def camel(*words):
    parts = []
    for w in words:
        for p in str(w).replace("-", " ").split():
            parts.append(p[:1].upper() + p[1:])
    s = "".join(parts)
    return s[:1].lower() + s[1:]


# =============================================================================================
# Shapes
# =============================================================================================
SHAPE_KEYS = ["cube", "box", "sphere", "cylinder", "cone", "pyramid", "torus", "knot",
              "octa", "ico", "dodeca", "tetra", "capsule"]


def make_shape(rng, key, small=False):
    k = 0.7 if small else 1.0
    if key == "cube":
        s = rng.choice([0.8, 1.0, 1.2, 1.4, 1.6]) * k
        return dict(key=key, geo="BoxGeometry", ctor=f"BoxGeometry({num(s)}, {num(s)}, {num(s)})",
                    half=s / 2, radius=s * math.sqrt(3) / 2, height=s,
                    nouns=[("cube", "cubes"), ("box", "boxes"), ("block", "blocks")], var="cube",
                    desc=f"BoxGeometry({num(s)}, {num(s)}, {num(s)}), half-height {num(s / 2)}")
    if key == "box":
        w, h, d = (rng.choice([0.6, 0.8, 1.0, 1.4, 2.0]) * k for _ in range(3))
        return dict(key=key, geo="BoxGeometry", ctor=f"BoxGeometry({num(w)}, {num(h)}, {num(d)})",
                    half=h / 2, radius=math.sqrt(w * w + h * h + d * d) / 2, height=h,
                    nouns=[("box", "boxes"), ("crate", "crates"), ("brick", "bricks")], var="box",
                    desc=f"BoxGeometry({num(w)}, {num(h)}, {num(d)}), half-height {num(h / 2)}")
    if key == "sphere":
        r = rng.choice([0.4, 0.5, 0.6, 0.75, 0.9, 1.0]) * k
        return dict(key=key, geo="SphereGeometry", ctor=f"SphereGeometry({num(r)}, 32, 16)",
                    half=r, radius=r, height=2 * r,
                    nouns=[("sphere", "spheres"), ("ball", "balls"), ("orb", "orbs")], var="ball",
                    desc=f"SphereGeometry({num(r)}, 32, 16), radius {num(r)}")
    if key == "cylinder":
        r = rng.choice([0.3, 0.4, 0.5, 0.6]) * k
        h = rng.choice([1.0, 1.4, 1.8, 2.2]) * k
        return dict(key=key, geo="CylinderGeometry", ctor=f"CylinderGeometry({num(r)}, {num(r)}, {num(h)}, 32)",
                    half=h / 2, radius=math.hypot(r, h / 2), height=h,
                    nouns=[("cylinder", "cylinders"), ("pillar", "pillars"), ("column", "columns")], var="pillar",
                    desc=f"CylinderGeometry({num(r)}, {num(r)}, {num(h)}, 32), half-height {num(h / 2)}")
    if key == "cone":
        r = rng.choice([0.4, 0.5, 0.6, 0.8]) * k
        h = rng.choice([1.0, 1.4, 1.8]) * k
        return dict(key=key, geo="ConeGeometry", ctor=f"ConeGeometry({num(r)}, {num(h)}, 32)",
                    half=h / 2, radius=math.hypot(r, h / 2), height=h,
                    nouns=[("cone", "cones")], var="cone",
                    desc=f"ConeGeometry({num(r)}, {num(h)}, 32), half-height {num(h / 2)}")
    if key == "pyramid":
        r = rng.choice([0.6, 0.8, 1.0]) * k
        h = rng.choice([1.0, 1.2, 1.6]) * k
        return dict(key=key, geo="ConeGeometry", ctor=f"ConeGeometry({num(r)}, {num(h)}, 4)",
                    half=h / 2, radius=math.hypot(r, h / 2), height=h,
                    nouns=[("pyramid", "pyramids")], var="pyramid",
                    desc=f"ConeGeometry({num(r)}, {num(h)}, 4) (4 sides = pyramid), half-height {num(h / 2)}")
    if key == "torus":
        R = rng.choice([0.5, 0.7, 0.9, 1.1]) * k
        t = rng.choice([0.12, 0.18, 0.25]) * k
        return dict(key=key, geo="TorusGeometry", ctor=f"TorusGeometry({num(R)}, {num(t)}, 16, 64)",
                    half=R + t, radius=R + t, height=2 * (R + t),
                    nouns=[("torus", "tori"), ("donut", "donuts"), ("ring", "rings")], var="ring",
                    desc=f"TorusGeometry({num(R)}, {num(t)}, 16, 64) standing upright, half-height {num(R + t)}")
    if key == "knot":
        R = rng.choice([0.4, 0.5, 0.6, 0.7]) * k
        t = rng.choice([0.12, 0.15, 0.2]) * k
        half = 1.5 * R + t
        return dict(key=key, geo="TorusKnotGeometry", ctor=f"TorusKnotGeometry({num(R)}, {num(t)}, 128, 16)",
                    half=half, radius=math.hypot(1.5 * R, 0.5 * R) + t, height=2 * half,
                    nouns=[("torus knot", "torus knots"), ("knot", "knots")], var="knot",
                    desc=f"TorusKnotGeometry({num(R)}, {num(t)}, 128, 16), half-height 1.5*{num(R)}+{num(t)} = {num(half)}")
    if key in ("octa", "ico", "dodeca", "tetra"):
        r = rng.choice([0.5, 0.6, 0.8, 1.0]) * k
        geo = {"octa": "OctahedronGeometry", "ico": "IcosahedronGeometry",
               "dodeca": "DodecahedronGeometry", "tetra": "TetrahedronGeometry"}[key]
        nouns = {"octa": [("octahedron", "octahedrons"), ("crystal", "crystals"), ("diamond", "diamonds")],
                 "ico": [("icosahedron", "icosahedrons"), ("gem", "gems")],
                 "dodeca": [("dodecahedron", "dodecahedrons")],
                 "tetra": [("tetrahedron", "tetrahedrons")]}[key]
        var = {"octa": "crystal", "ico": "gem", "dodeca": "dodeca", "tetra": "tetra"}[key]
        return dict(key=key, geo=geo, ctor=f"{geo}({num(r)})", half=r, radius=r, height=2 * r,
                    nouns=nouns, var=var, desc=f"{geo}({num(r)}), vertices at radius {num(r)}")
    if key == "capsule":
        r = rng.choice([0.3, 0.4, 0.5]) * k
        ln = rng.choice([0.6, 0.8, 1.2]) * k
        half = ln / 2 + r
        return dict(key=key, geo="CapsuleGeometry", ctor=f"CapsuleGeometry({num(r)}, {num(ln)}, 8, 16)",
                    half=half, radius=half, height=2 * half,
                    nouns=[("capsule", "capsules"), ("pill", "pills")], var="capsule",
                    desc=f"CapsuleGeometry({num(r)}, {num(ln)}, 8, 16), half-height {num(ln)}/2+{num(r)} = {num(half)}")
    raise KeyError(key)


# =============================================================================================
# Materials
# =============================================================================================
MATERIALS = {
    "standard": (["", "", "solid"], "MeshStandardMaterial", True),
    "metal": (["metallic", "shiny metal", "chrome-like"], "MeshStandardMaterial", True),
    "matte": (["matte", "flat matte"], "MeshLambertMaterial", True),
    "glossy": (["glossy", "shiny plastic", "glossy plastic"], "MeshPhongMaterial", True),
    "clearcoat": (["car-paint", "clearcoated", "lacquered"], "MeshPhysicalMaterial", True),
    "glass": (["glass", "see-through glass", "transparent glass"], "MeshPhysicalMaterial", True),
    "toon": (["cartoon", "toon-shaded", "cel-shaded"], "MeshToonMaterial", True),
    "unlit": (["unlit", "flat unlit"], "MeshBasicMaterial", False),
    "wire": (["wireframe"], "MeshBasicMaterial", False),
    "glow": (["glowing", "neon", "emissive"], "MeshStandardMaterial", True),
}


def mat_code(rng, key, color):
    c = hx(color)
    if key == "standard" and STYLE == "shaded":
        return f"MeshStandardMaterial({{ color: {c}, roughness: {num(rng.choice([0.25, 0.3, 0.35]))}, metalness: {num(rng.choice([0.15, 0.2, 0.3]))} }})"
    if key == "standard":
        return f"MeshStandardMaterial({{ color: {c}, roughness: {num(rng.choice([0.3, 0.4, 0.5, 0.6]))}, metalness: {num(rng.choice([0.0, 0.1, 0.2]))} }})"
    if key == "metal" and STYLE == "shaded":
        return f"MeshStandardMaterial({{ color: {c}, roughness: {num(rng.choice([0.25, 0.3, 0.35]))}, metalness: 0.6 }})"
    if key == "metal":
        return f"MeshStandardMaterial({{ color: {c}, roughness: {num(rng.choice([0.15, 0.2, 0.3]))}, metalness: {'0.8' if STYLE == 'polished' else '1'} }})"
    if key == "matte":
        return f"MeshLambertMaterial({{ color: {c} }})"
    if key == "glossy" and STYLE == "shaded":
        return f"MeshPhongMaterial({{ color: {c}, shininess: {rng.choice([100, 120, 150])} }})"
    if key == "glossy":
        return f"MeshPhongMaterial({{ color: {c}, shininess: {rng.choice([60, 80, 100])} }})"
    if key == "clearcoat":
        return f"MeshPhysicalMaterial({{ color: {c}, roughness: 0.35, clearcoat: 1, clearcoatRoughness: 0.08 }})"
    if key == "glass":
        return f"MeshPhysicalMaterial({{ color: {c}, roughness: 0.05, transmission: 1, thickness: 0.6 }})"
    if key == "toon":
        return f"MeshToonMaterial({{ color: {c} }})"
    if key == "unlit":
        return f"MeshBasicMaterial({{ color: {c} }})"
    if key == "wire":
        return f"MeshBasicMaterial({{ color: {c}, wireframe: true }})"
    if key == "glow":
        return f"MeshStandardMaterial({{ color: {c}, emissive: {c}, emissiveIntensity: {num(rng.choice([1.2, 1.5, 2.0]))} }})"
    raise KeyError(key)


def mat_note(key):
    return {"standard": "MeshStandardMaterial", "metal": "metallic -> MeshStandardMaterial metalness " + {"polished": "0.8", "shaded": "0.6"}.get(STYLE, "1"),
            "matte": "matte -> MeshLambertMaterial", "glossy": "glossy -> MeshPhongMaterial",
            "clearcoat": "car paint -> MeshPhysicalMaterial clearcoat", "glass": "glass -> MeshPhysicalMaterial transmission 1",
            "toon": "cartoon -> MeshToonMaterial", "unlit": "unlit -> MeshBasicMaterial",
            "wire": "wireframe -> MeshBasicMaterial wireframe: true", "glow": "glowing -> emissive MeshStandardMaterial"}[key]


# =============================================================================================
# Object-group spec -> setup/update code
# =============================================================================================
ANIMS = ["none", "spin", "tumble", "bob", "bounce", "pulse", "orbit", "wave", "colorcycle"]
# (shape, animation) pairs never used in training: reserved for the held-out benchmark.
HOLDOUT_PAIRS = {("pyramid", "bob"), ("capsule", "spin"), ("torus", "bounce"), ("cylinder", "pulse"),
                 ("octa", "orbit"), ("sphere", "wave"), ("knot", "bob"), ("cone", "tumble"),
                 ("dodeca", "bounce"), ("box", "colorcycle")}

ANIM_PHRASES = {
    "none": ["", "", "resting on the ground", "sitting on the floor"],
    "spin": ["that spin{s} around the y-axis", "spinning slowly", "rotating in place", "that keep{s} turning"],
    "tumble": ["tumbling on two axes", "that tumble{s} in the air", "rotating on both the x and y axes"],
    "bob": ["bobbing up and down", "that float{s} up and down", "hovering and gently bobbing"],
    "bounce": ["bouncing on the floor", "that bounce{s}", "bouncing like a ball"],
    "pulse": ["pulsing in size", "that grow{s} and shrink{s}", "with a breathing scale animation"],
    "orbit": ["orbiting around the center", "circling the origin", "moving in a circle around the middle"],
    "wave": ["moving in a wave", "rippling like a wave", "doing a wave animation"],
    "colorcycle": ["cycling through rainbow colors", "that slowly change color over time", "with a color-cycling animation"],
}


def anim_phrase(rng, anim, plural):
    p = rng.choice(ANIM_PHRASES[anim])
    return p.replace("{s}", "" if plural else "s")


def make_group_spec(rng, allow_holdout=False, only_holdout=False, single=None, layout=None):
    while True:
        shape_key = rng.choice(SHAPE_KEYS)
        anim = rng.choice(ANIMS)
        pair = (shape_key, anim)
        if only_holdout and pair not in HOLDOUT_PAIRS:
            continue
        if not allow_holdout and not only_holdout and pair in HOLDOUT_PAIRS:
            continue
        if single is None:
            is_single = rng.random() < 0.45
        else:
            is_single = single
        lay = "single"
        if not is_single:
            options = ["row", "circle", "grid", "scatter"]
            if shape_key in ("cube", "box", "cylinder") and anim in ("none", "spin"):
                options.append("tower")
            lay = layout or rng.choice(options)
        if anim == "wave" and lay != "grid":
            if only_holdout or rng.random() < 0.5:
                lay = "grid"
            else:
                continue
        if anim == "orbit" and lay not in ("single", "circle"):
            continue
        if lay == "tower" and anim not in ("none", "spin"):
            continue
        break
    shape = make_shape(rng, shape_key, small=(lay in ("grid", "tower")))
    mat = rng.choice(list(MATERIALS))
    if rng.random() < 0.12:
        cval = rng.randrange(0x202020, 0xF0F0F0)
        color = (f"#{cval:06x}", cval, False)
    else:
        cn, cv = rng.choice(COLORS)
        color = (cn, cv, True)
    n = 1
    rows = cols = 1
    if lay == "row":
        n = rng.choice([3, 4, 5, 6, 7, 8])
    elif lay == "circle":
        n = rng.choice([5, 6, 8, 10, 12])
    elif lay == "scatter":
        n = rng.choice([6, 8, 10, 12, 15, 20])
    elif lay == "tower":
        n = rng.choice([3, 4, 5, 6])
    elif lay == "grid":
        rows = rng.choice([3, 4, 5])
        cols = rng.choice([3, 4, 5])
        n = rows * cols
    return dict(shape=shape, anim=anim, layout=lay, mat=mat, color=color, n=n, rows=rows, cols=cols,
                hover=(anim in ("none", "spin") and lay in ("single", "row", "circle") and rng.random() < 0.3),
                cast=(rng.random() < 0.7) or STYLE in POLISHED_STYLES, shared=True)


def group_code(rng, g):
    """Return dict(setup=[lines], update=[lines], ret=name, think=[...], checks_meshes=[...])."""
    sh = g["shape"]
    v = sh["var"]
    vs = v + "s"
    anim = g["anim"]
    lay = g["layout"]
    n = g["n"]
    color = g["color"][1]
    # Independent streams: changing the material or color never changes the motion numbers
    # (edit tasks promise "keep everything else the same").
    seed = rng.random()
    mcode = mat_code(random.Random(seed + 0.5), g["mat"], color)
    rng = random.Random(seed)
    bound = sh["radius"] if anim == "tumble" else sh["half"]
    think_floor = ""
    # ---- vertical placement (lowest point must stay at y >= 0)
    speed = round(rng.uniform(0.6, 2.2), 1)
    freq = round(rng.uniform(1.2, 3.2), 1)
    amp = round(rng.uniform(0.2, 0.6), 2)
    if anim == "bob":
        gap = round(rng.uniform(0.1, 0.4), 2)
        y = round(bound + amp + gap, 2)
        think_floor = f"bob center y = {num(sh['half'])} + {num(amp)} + {num(gap)} = {num(y)}, so the low point {num(y - amp)} stays above the half-height."
    elif anim == "bounce":
        hgt = round(rng.uniform(0.8, 2.2), 1)
        y = round(sh["half"], 2)
        think_floor = f"y = {num(y)} + |sin| * {num(hgt)}: the half-height {num(y)} keeps the bottom exactly on y = 0 at each landing."
    elif anim == "pulse":
        amp = round(rng.uniform(0.15, 0.3), 2)
        y = round(sh["half"] * (1 + amp) + 0.02, 2)
        think_floor = f"max scale 1 + {num(amp)} -> y = {num(sh['half'])} * {num(1 + amp)} + 0.02 = {num(y)} so the largest size still clears the floor."
    elif anim == "wave":
        y = round(sh["half"] + amp + 0.05, 2)
        think_floor = f"wave center y = {num(sh['half'])} + {num(amp)} + 0.05 = {num(y)} keeps every crest and trough above y = 0."
    elif anim == "tumble":
        y = round(sh["radius"] + 0.1, 2)
        think_floor = f"tumbling on x/y can point any corner down, so y = bounding radius {num(sh['radius'])} + 0.1 = {num(y)}."
    else:
        y = round(sh["half"], 2)
        if g["hover"]:
            y = round(sh["half"] + rng.choice([0.5, 0.8, 1.0, 1.5]), 2)
            think_floor = f"floating: y = {num(y)} (half-height {num(sh['half'])} plus clearance)."
        else:
            think_floor = f"resting on the floor: y = half-height {num(y)}."
    setup, update = [], []
    cast = g["cast"]
    percolor = anim == "colorcycle"
    edges = STYLE == "shaded" and OUTLINES and g["mat"] == "unlit" and sh["key"] in EDGE_SHAPES
    edge_col = "0x1e293b" if percolor else dark_hex(color)
    if lay == "single":
        setup += [f"const {v} = new THREE.Mesh(", f"  new THREE.{sh['ctor']},", f"  new THREE.{mcode}", ");"]
        if anim == "orbit":
            R = round(rng.uniform(1.5, 3.0), 1)
            setup.append(f"{v}.position.set({num(R)}, {num(y)}, 0);")
            update.append(f"{v}.position.set(Math.cos(t * {num(speed)}) * {num(R)}, {num(y)}, Math.sin(t * {num(speed)}) * {num(R)});")
            lay_desc = f"orbit radius {num(R)} around the origin at speed {num(speed)}"
        else:
            setup.append(f"{v}.position.y = {num(y)};")
            lay_desc = "single mesh at the origin"
        if edges:
            setup += [f"{v}.add(new THREE.LineSegments(", f"  new THREE.EdgesGeometry({v}.geometry, 15),",
                      f"  new THREE.LineBasicMaterial({{ color: {edge_col} }})", "));"]
        if cast:
            setup.append(f"{v}.castShadow = true;")
        setup.append(f"scene.add({v});")
        target = v
        ret = v
        mesh_line = None
    else:
        setup.append(f"const geometry = new THREE.{sh['ctor']};")
        if not percolor:
            setup.append(f"const material = new THREE.{mcode};")
        if edges:
            setup += ["const edgeGeometry = new THREE.EdgesGeometry(geometry, 15);",
                      f"const edgeMaterial = new THREE.LineBasicMaterial({{ color: {edge_col} }});"]
        mat_expr = f"new THREE.{mcode}" if percolor else "material"
        container = "scene"
        if anim == "orbit":
            setup += ["const group = new THREE.Group();", "scene.add(group);"]
            container = "group"
        setup.append(f"const {vs} = [];")
        body = [f"const {v} = new THREE.Mesh(geometry, {mat_expr});"]
        if lay == "row":
            sp = round(max(sh["radius"] * 2.2, 1.0), 1)
            off = (n - 1) / 2
            body.append(f"{v}.position.set((i - {num(off)}) * {num(sp)}, {num(y)}, 0);")
            lay_desc = f"row of {n} along x, spacing {num(sp)}"
        elif lay == "circle":
            R = round(max(n * sh["radius"] * 2.4 / (2 * math.pi), 1.8), 1)
            body.append(f"const angle = (i / {n}) * Math.PI * 2;")
            body.append(f"{v}.position.set(Math.cos(angle) * {num(R)}, {num(y)}, Math.sin(angle) * {num(R)});")
            lay_desc = f"circle of {n}, radius {num(R)}"
        elif lay == "scatter":
            W = round(max(6.0, n * 0.7), 0)
            body.append(f"{v}.position.set((Math.random() - 0.5) * {num(W)}, {num(y)}, (Math.random() - 0.5) * {num(W)});")
            lay_desc = f"{n} scattered randomly over a {num(W)} x {num(W)} area"
        elif lay == "tower":
            body.append(f"{v}.position.y = {num(sh['half'])} + i * {num(sh['height'])};")
            lay_desc = f"tower of {n}: y = {num(sh['half'])} + i * height {num(sh['height'])}"
        else:  # grid
            sp = round(max(sh["radius"] * 2.2, 0.9), 1)
            body.append(f"{v}.position.set((col - {num((g['cols'] - 1) / 2)}) * {num(sp)}, {num(y)}, (row - {num((g['rows'] - 1) / 2)}) * {num(sp)});")
            lay_desc = f"{g['rows']} x {g['cols']} grid, spacing {num(sp)}"
        if edges:
            body.append(f"{v}.add(new THREE.LineSegments(edgeGeometry, edgeMaterial));")
        if cast:
            body.append(f"{v}.castShadow = true;")
        body += [f"{container}.add({v});", f"{vs}.push({v});"]
        if lay == "grid":
            setup.append(f"for (let row = 0; row < {g['rows']}; row++) {{")
            setup.append(f"  for (let col = 0; col < {g['cols']}; col++) {{")
            setup += ["    " + b for b in body]
            setup += ["  }", "}"]
        else:
            setup.append(f"for (let i = 0; i < {n}; i++) {{")
            setup += ["  " + b for b in body]
            setup.append("}")
        ret = vs
        target = None
    # ---- animation update lines
    multi = lay != "single"
    idx = "i"
    if anim == "orbit" and multi:
        update.append(f"group.rotation.y = t * {num(speed)};")
        anim_desc = f"the whole group rotates at {num(speed)} rad/s"
    elif anim == "orbit":
        anim_desc = f"orbit at speed {num(speed)}"
    elif anim == "none":
        anim_desc = "static"
    else:
        if anim == "spin":
            line = f"{{m}}.rotation.y = t * {num(speed)}" + (f" + {idx} * 0.4;" if multi and rng.random() < 0.5 else ";")
            anim_desc = f"spin on y at {num(speed)} rad/s"
        elif anim == "tumble":
            line = f"{{m}}.rotation.x = t * {num(speed)}; {{m}}.rotation.y = t * {num(round(speed * 0.7, 2))};"
            anim_desc = f"tumble: x at {num(speed)}, y at {num(round(speed * 0.7, 2))} rad/s"
        elif anim == "bob":
            ph = f" + {idx} * 0.6" if multi else ""
            line = f"{{m}}.position.y = {num(y)} + Math.sin(t * {num(freq)}{ph}) * {num(amp)};"
            anim_desc = f"bob: y = {num(y)} + sin(t * {num(freq)}) * {num(amp)}"
        elif anim == "bounce":
            ph = f" + {idx} * 0.5" if multi else ""
            line = f"{{m}}.position.y = {num(y)} + Math.abs(Math.sin(t * {num(freq)}{ph})) * {num(hgt)};"
            anim_desc = f"bounce: y = {num(y)} + |sin(t * {num(freq)})| * {num(hgt)}"
        elif anim == "pulse":
            ph = f" + {idx}" if multi else ""
            line = f"{{m}}.scale.setScalar(1 + Math.sin(t * {num(freq)}{ph}) * {num(amp)});"
            anim_desc = f"pulse: scale 1 +/- {num(amp)}"
        elif anim == "wave":
            line = f"{{m}}.position.y = {num(y)} + Math.sin(t * {num(freq)} + ({{m}}.position.x + {{m}}.position.z) * 0.6) * {num(amp)};"
            anim_desc = f"wave: y = {num(y)} + sin(t * {num(freq)} + (x + z) * 0.6) * {num(amp)}"
        elif anim == "colorcycle":
            ph = f" + {idx} / {n}" if multi else ""
            line = f"{{m}}.material.color.setHSL((t * {num(round(speed * 0.1, 2))}{ph}) % 1, 0.75, 0.55);"
            anim_desc = "hue cycles with setHSL (each mesh owns its material)"
        if multi:
            m = v
            uses_i = "{idx}" in line or f" {idx} " in line or f"{idx} /" in line or f"+ {idx}" in line
            head = f"{vs}.forEach(({m}, i) => {{" if uses_i else f"for (const {m} of {vs}) {{"
            tail = "});" if uses_i else "}"
            update += [head] + ["  " + p.strip() + (";" if not p.strip().endswith(";") else "")
                                for p in line.replace("{m}", m).split("; ") if p.strip()] + [tail]
        else:
            update += [p.strip() + (";" if not p.strip().endswith(";") else "")
                       for p in line.replace("{m}", target).split("; ") if p.strip()]
    mtype = MATERIALS[g["mat"]][1]
    cm = dict(geometry=sh["geo"], material=mtype, min=n, max=n)
    if anim != "colorcycle":
        cm["color"] = color
    if g["mat"] == "glow":
        cm["emissive"] = color
    if g["mat"] == "wire":
        cm["wireframe"] = True
    cname = g["color"][0]
    color_req = f"color {cname} -> {hx(color)}" if g["color"][2] else f"color {cname} -> {hx(color)}"
    if anim == "colorcycle":
        color_req = "color: animated hue"
    think = [
        f"Requirements: {n} x {sh['nouns'][0][0]} -> {sh['desc']}; {color_req}; material {mat_note(g['mat'])}.",
        f"Layout: {lay_desc}. Animation: {anim_desc}.",
        f"Floor: {think_floor}",
    ]
    if edges:
        think.append(f"Look: unlit means no shading, so dark {edge_col} EdgesGeometry outlines give every face edge definition.")
    elif STYLE == "shaded" and MATERIALS[g["mat"]][2]:
        think.append("Look: low roughness for clear highlights" + (" and castShadow on." if cast else "."))
    return dict(setup=setup, update=update, ret=ret, think=think, checks_meshes=[cm],
                lit=MATERIALS[g["mat"]][2], animated=anim != "none")


def group_phrase(rng, g):
    sh = g["shape"]
    noun_s, noun_p = rng.choice(sh["nouns"])
    adj = rng.choice(MATERIALS[g["mat"]][0])
    cname = g["color"][0]
    n = g["n"]
    plural = n > 1
    noun = noun_p if plural else noun_s
    if g["anim"] == "colorcycle":
        cpart = ""
    elif g["color"][2]:
        cpart = cname
    else:
        cpart = ""
    words = [w for w in ([adj, cpart] if rng.random() < 0.6 else [cpart, adj]) if w]
    core = " ".join(words + [noun])
    if not g["color"][2] and g["anim"] != "colorcycle":
        core += f" with color {cname}"
    if plural:
        if g["layout"] == "grid":
            head = f"a {g['rows']} by {g['cols']} grid of {core}" if rng.random() < 0.5 else f"{g['rows'] * g['cols']} {core} in a {g['rows']}x{g['cols']} grid"
        else:
            cnt = count_phrase(rng, n)
            lay = {"row": rng.choice(["in a row", "lined up along the x-axis", "side by side in a line"]),
                   "circle": rng.choice(["arranged in a circle", "in a ring around the center", "placed around a circle"]),
                   "scatter": rng.choice(["scattered randomly on the ground", "randomly placed around the scene", "spread out at random positions"]),
                   "tower": rng.choice(["stacked into a tower", "stacked on top of each other", "piled up in a vertical stack"])}[g["layout"]]
            head = f"{cnt} {core} {lay}"
    else:
        art = "an" if core[:1] in "aeiou" else "a"
        head = f"{art} {core}"
        if g["hover"]:
            head += rng.choice([" floating above the ground", " hovering in the air", " floating a bit above the floor"])
    ap = anim_phrase(rng, g["anim"], plural)
    return (head + (" " + ap if ap else "")).strip()


# =============================================================================================
# Assembly: function helpers and complete modules
# =============================================================================================
FN_VERBS = ["create", "add", "build", "make", "spawn", "setup"]

FN_FRAMES = [
    "Write a Three.js function that adds {obj} to the scene.",
    "Create a Three.js helper that builds {obj}.",
    "In Three.js, how do I make {obj}? Give me a function I can call with my scene.",
    "Can you write JavaScript using Three.js for {obj}?",
    "Make a function with three.js that creates {obj}.",
    "I need a Three.js function for {obj}.",
    "Give me a Three.js snippet that creates {obj}.",
    "Show me Three.js code that adds {obj} to an existing scene.",
    "Code a reusable Three.js function: {obj}.",
    "make {obj} in three js",
    "write a threejs function that makes {obj}",
    "Using Three.js, write a helper that sets up {obj}. Return an update(t) function if it animates.",
]
MOD_FRAMES = [
    "Write a complete Three.js ES module that renders {obj}{extras}.",
    "Create a full Three.js scene with {obj}{extras}.",
    "Build a standalone Three.js page script: {obj}{extras}.",
    "Give me a complete three.js program (scene, camera, renderer, loop) showing {obj}{extras}.",
    "make a full three js scene with {obj}{extras}",
    "Write a whole Three.js module from scratch that displays {obj}{extras}.",
]
# Extra phrasings appended to the compound / particle / instanced / picking / keyboard frame lists. Empty by default
# (older corpora are reproduced exactly); tools/gen_csm2a_v5.py fills it so those task kinds stop depending on one
# fixed handful of sentences. Never put a benchmark frame here.
EXTRA_FN_FRAMES = []
# "plain" (default, every corpus up to csm2a_v5) or "polished" (csm2a_v6): metallic = metalness 0.8 instead of 1 (a
# metalness-1 surface with no environment map renders almost black), every mesh casts shadows, and every full module
# gets soft shadows, a hemisphere fill light and ACES filmic tone mapping even when the request did not ask for them.
STYLE = "plain"
# When set, the helper-function generators (objects, compound, particles, instanced, picking, keyboard, lighting) all
# use this one sentence frame: tools/gen_csm2a_v6.py builds kind-contrast groups with it (same sentence, different kind
# of object). Never set it to a benchmark frame.
FRAME_OVERRIDE = None
# "shaded" (csm2a_v6 rerun) = everything "polished" does, plus: lit materials tuned for visible highlights (standard
# roughness 0.25-0.35 / metalness 0.15-0.3, metallic = metalness 0.6 so it keeps its colour without an environment map,
# glossy Phong shininess 100-150), unlit faceted shapes get dark EdgesGeometry outlines (still MeshBasicMaterial, so
# still unlit, but every face edge reads), and full modules add a cool rim light from behind. Material types never
# change, so every harness and benchmark check is the same.
POLISHED_STYLES = ("polished", "shaded")
# Dark EdgesGeometry outlines on unlit faceted shapes. OFF: run 6 (2351) trained with them (~300 near-identical examples)
# and the pattern became a repetition loop ("const edgeGeometry" repeated until "EdgEdgEdg"), crashing both of run 5's
# benchmark passes. Kept only so run 6's corpus can be reproduced.
OUTLINES = False
EDGE_SHAPES = ("cube", "box", "cylinder", "cone", "pyramid", "octa", "ico", "dodeca", "tetra")


def dark_hex(v):
    r, g, b = (v >> 16) & 255, (v >> 8) & 255, v & 255
    return hx((int(r * 0.35) << 16) | (int(g * 0.35) << 8) | int(b * 0.35))
# Phrasings used ONLY by the benchmark (never in training).
BENCH_FN_FRAMES = [
    "For my little Three.js project I want {obj}. Can you write the function?",
    "Three.js question: I'd like a function that puts {obj} into my scene.",
    "Please write me a Three.js helper function. What I want: {obj}.",
]
BENCH_MOD_FRAMES = [
    "I'm making a Three.js demo page. Write the entire module: {obj}{extras}.",
    "Please write a self-contained Three.js script with {obj}{extras}.",
]


def wrap_function(rng, fn, setup, update, ret, extra_params=""):
    lines = ["import * as THREE from 'three';", "", f"export function {fn}(scene{extra_params}) {{"]
    lines += ["  " + l for l in setup]
    if update:
        lines.append("")
        lines.append("  return {")
        lines.append(f"    {ret},")
        lines.append("    update(t) {")
        lines += ["      " + l for l in update]
        lines.append("    },")
        lines.append("  };")
    else:
        lines.append(f"  return {{ {ret} }};")
    lines.append("}")
    return "\n".join(lines)


def finish(prompt, think, code, kind, checks, fn=None, lang="javascript"):
    text = (f"User: {prompt}\nAssistant: <think>\n" + "\n".join(think) + "\n</think>\n"
            f"```{lang}\n{code}\n```\n{EOT}")
    return dict(text=text, kind=kind, code=code, fn=fn, checks=checks)


def gen_object_function(rng, bench=False):
    g = make_group_spec(rng, only_holdout=bench)
    c = group_code(rng, g)
    sh = g["shape"]
    noun = sh["nouns"][0][1 if g["n"] > 1 else 0]
    fn = camel(rng.choice(FN_VERBS), g["color"][0] if g["color"][2] and rng.random() < 0.5 else "", noun)
    code = wrap_function(rng, fn, c["setup"], c["update"], c["ret"])
    obj = group_phrase(rng, g)
    prompt = rng.choice(BENCH_FN_FRAMES if bench else ([FRAME_OVERRIDE] if FRAME_OVERRIDE else FN_FRAMES)).format(obj=obj)
    think = c["think"] + [f"Return {{ {c['ret']}{', update(t)' if c['update'] else ''} }} from {fn}(scene)."]
    checks = dict(meshes=c["checks_meshes"], floor=0, animated=c["animated"])
    return finish(prompt, think, code, "function", checks, fn=fn)


LIGHT_SETUPS = ["hemi", "ambient", "point", "spot"]


def gen_module(rng, bench=False):
    g = make_group_spec(rng, only_holdout=bench)
    c = group_code(rng, g)
    asked_shadows = rng.random() < 0.55
    polished = STYLE in POLISHED_STYLES
    shadows = asked_shadows or polished
    controls = rng.random() < 0.5
    resize = rng.random() < 0.6
    fog = rng.random() < 0.3
    dark = rng.random() < 0.7
    bgname, bg = rng.choice(DARK_BG if dark else LIGHT_BG)
    lights = rng.choice(LIGHT_SETUPS)
    pcol = rng.choice(COLORS)
    floor_col = rng.choice(FLOORS)
    extras_txt, think_extra, checks = [], [], {}
    L = ["import * as THREE from 'three';"]
    if controls:
        L.append("import { OrbitControls } from 'three/addons/controls/OrbitControls.js';")
    L += ["", "const scene = new THREE.Scene();", f"scene.background = new THREE.Color({hx(bg)});"]
    if fog:
        L.append(f"scene.fog = new THREE.Fog({hx(bg)}, 8, 30);")
    cam_z = 8 if g["layout"] in ("single", "row", "tower") else 10
    L += ["", "const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 100);",
          f"camera.position.set(0, {rng.choice([3, 4, 5])}, {cam_z});", "",
          "const renderer = new THREE.WebGLRenderer({ antialias: true });",
          "renderer.setSize(window.innerWidth, window.innerHeight);"]
    if shadows:
        L += ["renderer.shadowMap.enabled = true;", "renderer.shadowMap.type = THREE.PCFSoftShadowMap;"]
    if polished:
        L += ["renderer.toneMapping = THREE.ACESFilmicToneMapping;", "renderer.toneMappingExposure = 1.1;"]
    L.append("document.body.appendChild(renderer.domElement);")
    if controls:
        L += ["", "const controls = new OrbitControls(camera, renderer.domElement);", "controls.enableDamping = true;"]
    L.append("")
    if lights == "hemi":
        L.append("scene.add(new THREE.HemisphereLight(0xffffff, 0x334155, 0.9));")
        key = "sun"
        L += [f"const {key} = new THREE.DirectionalLight(0xffffff, 1.6);", f"{key}.position.set(5, 10, 6);"]
        lt = "HemisphereLight + DirectionalLight"
    elif lights == "ambient":
        L.append("scene.add(new THREE.AmbientLight(0xffffff, 0.5));")
        key = "sun"
        L += [f"const {key} = new THREE.DirectionalLight(0xffffff, 1.8);", f"{key}.position.set(-4, 9, 5);"]
        lt = "AmbientLight + DirectionalLight"
    elif lights == "point":
        L.append("scene.add(new THREE.AmbientLight(0xffffff, 0.35));")
        key = "lamp"
        L += [f"const {key} = new THREE.PointLight({hx(pcol[1])}, 40, 30);", f"{key}.position.set(0, 6, 3);"]
        lt = f"AmbientLight + {pcol[0]} PointLight ({hx(pcol[1])})"
        checks["lights"] = [dict(type="PointLight", color=pcol[1])]
        extras_txt.append(rng.choice([f"a {pcol[0]} point light", f"{pcol[0]} colored lighting from a point light"]))
    else:
        L.append("scene.add(new THREE.AmbientLight(0xffffff, 0.3));")
        key = "spot"
        L += [f"const {key} = new THREE.SpotLight(0xffffff, 120, 40, Math.PI / 6, 0.4);", f"{key}.position.set(0, 10, 4);"]
        lt = "AmbientLight + SpotLight aimed at the origin"
        checks["lights"] = [dict(type="SpotLight")]
        extras_txt.append(rng.choice(["a spotlight shining down", "a dramatic spotlight from above"]))
    if polished and lights != "hemi":
        L.append("scene.add(new THREE.HemisphereLight(0xffffff, 0x334155, 0.6));")
        lt += " + HemisphereLight fill"
    if STYLE == "shaded":
        L += ["const rim = new THREE.DirectionalLight(0x93c5fd, 0.8);", "rim.position.set(-5, 4, -6);", "scene.add(rim);"]
        lt += " + cool rim light from behind"
    if shadows:
        L.append(f"{key}.castShadow = true;")
        if polished:
            L += [f"{key}.shadow.mapSize.set(2048, 2048);"]
    L.append(f"scene.add({key});")
    L += ["", "const floor = new THREE.Mesh(", "  new THREE.PlaneGeometry(40, 40),",
          f"  new THREE.MeshStandardMaterial({{ color: {hx(floor_col)} }})", ");",
          "floor.rotation.x = -Math.PI / 2;"]
    if shadows:
        L.append("floor.receiveShadow = true;")
    L += ["scene.add(floor);", ""]
    setup = list(c["setup"])
    if shadows and not g["cast"]:
        g["cast"] = True
        c = group_code(random.Random(rng.random()), g)  # regenerate with castShadow
        setup = list(c["setup"])
    L += setup
    if resize:
        L += ["", "window.addEventListener('resize', () => {",
              "  camera.aspect = window.innerWidth / window.innerHeight;",
              "  camera.updateProjectionMatrix();",
              "  renderer.setSize(window.innerWidth, window.innerHeight);", "});"]
    L += ["", "renderer.setAnimationLoop((ms) => {"]
    if c["update"]:
        L.append("  const t = ms / 1000;")
        L += ["  " + l for l in c["update"]]
    if controls:
        L.append("  controls.update();")
    L += ["  renderer.render(scene, camera);", "});"]
    code = "\n".join(L)
    if asked_shadows:
        extras_txt.append(rng.choice(["soft shadows", "shadows on the floor", "shadow casting"]))
    if controls:
        extras_txt.append(rng.choice(["OrbitControls", "orbit controls so I can rotate the camera", "mouse orbit controls"]))
    if resize:
        extras_txt.append(rng.choice(["responsive window resizing", "a resize handler", "proper handling of window resize"]))
    if fog:
        extras_txt.append(rng.choice(["fog", "some distance fog"]))
    if rng.random() < 0.6:
        extras_txt.append(f"a {bgname} background")
        checks["background"] = bg
    rng.shuffle(extras_txt)
    extras = ""
    if extras_txt:
        extras = ", with " + (", ".join(extras_txt[:-1]) + " and " + extras_txt[-1] if len(extras_txt) > 1 else extras_txt[0])
    obj = group_phrase(rng, g)
    prompt = rng.choice(BENCH_MOD_FRAMES if bench else MOD_FRAMES).format(obj=obj, extras=extras)
    think = c["think"] + [
        f"Scene: background {hx(bg)}{', Fog' if fog else ''}; lights {lt}; floor PlaneGeometry rotated -PI/2 at y = 0.",
        "Extras: " + ", ".join(x for x in [
            "shadowMap.enabled + light.castShadow + mesh.castShadow + floor.receiveShadow" if shadows else "",
            "OrbitControls with damping, controls.update() every frame" if controls else "",
            "resize: update camera.aspect, updateProjectionMatrix, renderer.setSize" if resize else ""] if x) + "."
        if (shadows or controls or resize) else "Extras: none.",
    ]
    if polished:
        think.append("Look: ACES filmic tone mapping, soft shadows and a hemisphere fill so the scene is shaded, not flat.")
        checks["tone_mapping"] = "ACESFilmicToneMapping"
    checks.update(dict(meshes=c["checks_meshes"], lit=True, floor=0, animated=c["animated"],
                       shadows=shadows, resize=resize, fog=fog))
    if controls:
        checks["events"] = ["pointerdown"]
    return finish(prompt, think, code, "module", checks)


# =============================================================================================
# Compound objects (spatial stacking math)
# =============================================================================================
def gen_compound(rng, bench=False):
    kind = rng.choice(["snowman", "tree", "house", "table", "car", "windmill", "lamp"])
    fn = camel(rng.choice(["create", "build", "make"]), kind)
    x = round(rng.uniform(-3, 3), 1)
    z = round(rng.uniform(-3, 3), 1)
    S, think, meshes, upd = [], [], [], []
    S.append("const group = new THREE.Group();")
    if kind == "snowman":
        r1 = round(rng.uniform(0.8, 1.1), 2)
        r2 = round(r1 * 0.72, 2)
        r3 = round(r1 * 0.5, 2)
        y1 = r1
        y2 = round(2 * r1 + r2 * 0.8, 2)
        y3 = round(y2 + r2 + r3 * 0.8, 2)
        col = rng.choice([("white", 0xFFFFFF), ("snow white", 0xF8FAFC)])
        S += ["const snow = new THREE.MeshStandardMaterial({ color: " + hx(col[1]) + ", roughness: 0.9 });"]
        for nm, r, yy in (("bottom", r1, y1), ("middle", r2, y2), ("head", r3, y3)):
            S += [f"const {nm} = new THREE.Mesh(new THREE.SphereGeometry({num(r)}, 32, 16), snow);",
                  f"{nm}.position.y = {num(yy)};", f"group.add({nm});"]
        S += ["const nose = new THREE.Mesh(", f"  new THREE.ConeGeometry({num(r3 * 0.18)}, {num(r3 * 0.9)}, 16),",
              "  new THREE.MeshStandardMaterial({ color: 0xf97316 })", ");",
              f"nose.rotation.x = Math.PI / 2;", f"nose.position.set(0, {num(y3)}, {num(r3 + r3 * 0.4)});", "group.add(nose);"]
        think = [f"Requirements: snowman = 3 stacked spheres ({col[0]} {hx(col[1])}) + orange cone nose.",
                 f"Stacking: bottom r {num(r1)} at y {num(y1)}; middle r {num(r2)} at 2*{num(r1)} + 0.8*{num(r2)} = {num(y2)}; head r {num(r3)} at {num(y2)} + {num(r2)} + 0.8*{num(r3)} = {num(y3)} (slight overlap so they touch).",
                 "Nose: ConeGeometry rotated PI/2 on x so it points forward (+z)."]
        meshes = [dict(geometry="SphereGeometry", color=col[1], min=3, max=3), dict(geometry="ConeGeometry", color=0xF97316, min=1)]
        desc = rng.choice(["a simple snowman", "a low-poly snowman made of three spheres with a carrot nose", "a snowman"])
    elif kind == "tree":
        th = round(rng.uniform(0.8, 1.6), 1)
        tr = round(rng.uniform(0.15, 0.3), 2)
        ch = round(rng.uniform(1.6, 2.6), 1)
        cr = round(rng.uniform(0.8, 1.3), 1)
        leaf = rng.choice([("green", 0x16A34A), ("emerald", 0x10B981), ("dark green", 0x166534)])
        S += ["const trunk = new THREE.Mesh(", f"  new THREE.CylinderGeometry({num(tr)}, {num(tr)}, {num(th)}, 16),",
              "  new THREE.MeshStandardMaterial({ color: 0x92400e })", ");", f"trunk.position.y = {num(th / 2)};", "group.add(trunk);",
              "const leaves = new THREE.Mesh(", f"  new THREE.ConeGeometry({num(cr)}, {num(ch)}, 24),",
              f"  new THREE.MeshStandardMaterial({{ color: {hx(leaf[1])} }})", ");",
              f"leaves.position.y = {num(th + ch / 2)};", "group.add(leaves);"]
        think = [f"Requirements: tree = brown trunk (CylinderGeometry h {num(th)}) + {leaf[0]} cone canopy ({hx(leaf[1])}, h {num(ch)}).",
                 f"Stacking: trunk center y = {num(th)}/2 = {num(th / 2)}; canopy center y = {num(th)} + {num(ch)}/2 = {num(th + ch / 2)}."]
        meshes = [dict(geometry="CylinderGeometry", color=0x92400E), dict(geometry="ConeGeometry", color=leaf[1])]
        desc = rng.choice(["a simple low-poly tree", "a tree made from a cylinder trunk and a cone", f"a cartoon tree with {leaf[0]} leaves"])
    elif kind == "house":
        w = round(rng.uniform(1.6, 2.6), 1)
        h = round(rng.uniform(1.2, 1.8), 1)
        rh = round(rng.uniform(0.8, 1.3), 1)
        wall = rng.choice(COLORS[:20])
        roof = rng.choice([("red", 0xDC2626), ("brown", 0x92400E), ("charcoal", 0x374151)])
        rr = round(w * 0.75, 2)
        S += ["const walls = new THREE.Mesh(", f"  new THREE.BoxGeometry({num(w)}, {num(h)}, {num(w)}),",
              f"  new THREE.MeshStandardMaterial({{ color: {hx(wall[1])} }})", ");", f"walls.position.y = {num(h / 2)};", "group.add(walls);",
              "const roof = new THREE.Mesh(", f"  new THREE.ConeGeometry({num(rr)}, {num(rh)}, 4),",
              f"  new THREE.MeshStandardMaterial({{ color: {hx(roof[1])} }})", ");",
              "roof.rotation.y = Math.PI / 4;", f"roof.position.y = {num(h + rh / 2)};", "group.add(roof);"]
        think = [f"Requirements: house = {wall[0]} box walls ({hx(wall[1])}) + {roof[0]} pyramid roof ({hx(roof[1])}).",
                 f"Walls: BoxGeometry({num(w)}, {num(h)}, {num(w)}) at y = {num(h / 2)}. Roof: ConeGeometry({num(rr)}, {num(rh)}, 4) turned PI/4 to line up with the walls, at y = {num(h)} + {num(rh)}/2 = {num(h + rh / 2)}."]
        meshes = [dict(geometry="BoxGeometry", color=wall[1]), dict(geometry="ConeGeometry", color=roof[1])]
        desc = rng.choice([f"a small house with {wall[0]} walls and a {roof[0]} roof", f"a simple {wall[0]} house with a pyramid roof"])
    elif kind == "table":
        lw = round(rng.uniform(1.6, 2.4), 1)
        ld = round(lw * 0.6, 2)
        lh = round(rng.uniform(0.8, 1.1), 2)
        top_t = 0.12
        wood = rng.choice([("brown", 0x92400E), ("beige", 0xE7D7B1), ("charcoal", 0x374151)])
        S += [f"const wood = new THREE.MeshStandardMaterial({{ color: {hx(wood[1])} }});",
              f"const top = new THREE.Mesh(new THREE.BoxGeometry({num(lw)}, {num(top_t)}, {num(ld)}), wood);",
              f"top.position.y = {num(lh + top_t / 2)};", "group.add(top);",
              f"const legGeometry = new THREE.CylinderGeometry(0.06, 0.06, {num(lh)}, 12);",
              f"for (const [x, z] of [[{num(lw / 2 - 0.12)}, {num(ld / 2 - 0.12)}], [-{num(lw / 2 - 0.12)}, {num(ld / 2 - 0.12)}], [{num(lw / 2 - 0.12)}, -{num(ld / 2 - 0.12)}], [-{num(lw / 2 - 0.12)}, -{num(ld / 2 - 0.12)}]]) {{",
              "  const leg = new THREE.Mesh(legGeometry, wood);", f"  leg.position.set(x, {num(lh / 2)}, z);", "  group.add(leg);", "}"]
        think = [f"Requirements: table in {wood[0]} ({hx(wood[1])}): one box top + 4 cylinder legs.",
                 f"Legs height {num(lh)} centered at y = {num(lh / 2)}; top sits on them at y = {num(lh)} + {num(top_t)}/2 = {num(lh + top_t / 2)}; legs inset 0.12 from each corner."]
        meshes = [dict(geometry="BoxGeometry", color=wood[1], min=1, max=1), dict(geometry="CylinderGeometry", color=wood[1], min=4, max=4)]
        desc = rng.choice([f"a simple {wood[0]} table with four legs", "a four-legged table", f"a low-poly {wood[0]} wooden table"])
    elif kind == "car":
        body = rng.choice(COLORS[:24])
        wr = round(rng.uniform(0.3, 0.4), 2)
        S += [f"const body = new THREE.Mesh(new THREE.BoxGeometry(2.4, 0.6, 1.2), new THREE.MeshStandardMaterial({{ color: {hx(body[1])} }}));",
              f"body.position.y = {num(wr + 0.3)};", "group.add(body);",
              f"const cabin = new THREE.Mesh(new THREE.BoxGeometry(1.2, 0.5, 1.0), new THREE.MeshStandardMaterial({{ color: 0xe5e7eb }}));",
              f"cabin.position.set(-0.2, {num(wr + 0.6 + 0.25)}, 0);", "group.add(cabin);",
              f"const wheelGeometry = new THREE.CylinderGeometry({num(wr)}, {num(wr)}, 0.25, 24);",
              "const tire = new THREE.MeshStandardMaterial({ color: 0x111111 });", "const wheels = [];",
              "for (const [x, z] of [[0.8, 0.6], [-0.8, 0.6], [0.8, -0.6], [-0.8, -0.6]]) {",
              "  const wheel = new THREE.Mesh(wheelGeometry, tire);", "  wheel.rotation.x = Math.PI / 2;",
              f"  wheel.position.set(x, {num(wr)}, z);", "  group.add(wheel);", "  wheels.push(wheel);", "}"]
        upd = ["for (const wheel of wheels) wheel.rotation.y = -t * 4;"] if rng.random() < 0.5 else []
        think = [f"Requirements: toy car: {body[0]} body ({hx(body[1])}), light cabin, 4 black wheels.",
                 f"Wheels: CylinderGeometry radius {num(wr)} rotated PI/2 on x so they roll along x, centered at y = {num(wr)} (touching the floor). Body bottom sits at y = {num(wr)}: center {num(wr + 0.3)}. Cabin on top at {num(wr + 0.85)}."]
        if upd:
            think.append("Animation: spin the wheels around their own axle (local y after the x rotation).")
        meshes = [dict(geometry="BoxGeometry", color=body[1]), dict(geometry="CylinderGeometry", color=0x111111, min=4, max=4)]
        desc = rng.choice([f"a simple {body[0]} toy car", f"a low-poly {body[0]} car with four wheels"]) + (" with spinning wheels" if upd else "")
    elif kind == "windmill":
        th = round(rng.uniform(2.4, 3.2), 1)
        bc = rng.choice([("white", 0xFFFFFF), ("beige", 0xE7D7B1)])
        S += [f"const tower = new THREE.Mesh(new THREE.CylinderGeometry(0.25, 0.45, {num(th)}, 16), new THREE.MeshStandardMaterial({{ color: 0x9ca3af }}));",
              f"tower.position.y = {num(th / 2)};", "group.add(tower);", "const hub = new THREE.Group();",
              f"hub.position.set(0, {num(th)}, 0.35);", "group.add(hub);",
              f"const bladeMaterial = new THREE.MeshStandardMaterial({{ color: {hx(bc[1])} }});",
              "for (let i = 0; i < 4; i++) {", "  const blade = new THREE.Mesh(new THREE.BoxGeometry(0.18, 1.2, 0.04), bladeMaterial);",
              "  blade.position.y = 0.6;", "  const arm = new THREE.Group();", "  arm.rotation.z = (i / 4) * Math.PI * 2;",
              "  arm.add(blade);", "  hub.add(arm);", "}"]
        upd = [f"hub.rotation.z = t * {num(round(rng.uniform(1.0, 2.5), 1))};"]
        think = [f"Requirements: windmill: gray tapered tower (h {num(th)}) + 4 {bc[0]} blades on a hub that spins.",
                 f"Tower center y = {num(th / 2)}; hub at the top (y = {num(th)}). Each blade sits 0.6 out from the hub inside an arm group rotated i * 90 degrees, so spinning the hub spins all blades. Lowest blade tip: {num(th)} - 1.2 > 0."]
        meshes = [dict(geometry="CylinderGeometry", color=0x9CA3AF), dict(geometry="BoxGeometry", color=bc[1], min=4, max=4)]
        desc = rng.choice(["a windmill with spinning blades", "a simple windmill whose blades rotate"])
    else:  # lamp
        ph = round(rng.uniform(2.2, 3.2), 1)
        lc = rng.choice(COLORS[:20])
        S += [f"const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.08, {num(ph)}, 12), new THREE.MeshStandardMaterial({{ color: 0x374151 }}));",
              f"pole.position.y = {num(ph / 2)};", "group.add(pole);",
              f"const bulb = new THREE.Mesh(new THREE.SphereGeometry(0.22, 24, 12), new THREE.MeshStandardMaterial({{ color: {hx(lc[1])}, emissive: {hx(lc[1])}, emissiveIntensity: 2 }}));",
              f"bulb.position.y = {num(ph + 0.22)};", "group.add(bulb);",
              f"const glow = new THREE.PointLight({hx(lc[1])}, 15, 10);", f"glow.position.y = {num(ph + 0.22)};", "group.add(glow);"]
        think = [f"Requirements: street lamp: dark pole (h {num(ph)}) + glowing {lc[0]} bulb ({hx(lc[1])}) + matching PointLight.",
                 f"Pole center y = {num(ph / 2)}; bulb radius 0.22 sits on top at y = {num(ph)} + 0.22 = {num(ph + 0.22)}; the light goes at the bulb so it lights the ground."]
        meshes = [dict(geometry="CylinderGeometry", color=0x374151), dict(geometry="SphereGeometry", color=lc[1], emissive=lc[1])]
        desc = rng.choice([f"a street lamp with a glowing {lc[0]} bulb", f"a lamp post that emits {lc[0]} light"])
    S += [f"group.position.set({num(x)}, 0, {num(z)});", "scene.add(group);"]
    think.append(f"Group placed at ({num(x)}, 0, {num(z)}); everything rests on y = 0.")
    code = wrap_function(rng, fn, S, upd, "group")
    frames = BENCH_FN_FRAMES if bench else [
        "Write a Three.js function that builds {obj}.", "Using Three.js primitives, make {obj}.",
        "Create {obj} in Three.js out of basic shapes.", "Can you model {obj} with Three.js geometry? Put it in a function.",
        "build {obj} in three.js", "Give me a Three.js function for {obj} placed at x {x}, z {z}."] + EXTRA_FN_FRAMES
    prompt = rng.choice([FRAME_OVERRIDE] if FRAME_OVERRIDE and not bench else frames).format(obj=desc, x=num(x), z=num(z))
    checks = dict(meshes=meshes, floor=0, animated=bool(upd))
    return finish(prompt, think, code, "function", checks, fn=fn)


# =============================================================================================
# Effects & interaction
# =============================================================================================
def gen_particles(rng, bench=False):
    count = rng.choice([500, 1000, 2000, 3000, 5000])
    cn, cv = rng.choice(COLORS)
    size = rng.choice([0.03, 0.05, 0.08, 0.1])
    spread = rng.choice([10, 16, 20, 30])
    hmax = rng.choice([6, 8, 10])
    motion = rng.choice(["rotate", "fall", "none"])
    fn = camel(rng.choice(["create", "add"]), rng.choice(["particles", "particle cloud", "snow" if motion == "fall" else "dust"]))
    S = [f"const count = {count};", "const positions = new Float32Array(count * 3);",
         "for (let i = 0; i < count; i++) {",
         f"  positions[i * 3] = (Math.random() - 0.5) * {spread};",
         f"  positions[i * 3 + 1] = Math.random() * {hmax};",
         f"  positions[i * 3 + 2] = (Math.random() - 0.5) * {spread};", "}",
         "const geometry = new THREE.BufferGeometry();",
         "geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));",
         f"const material = new THREE.PointsMaterial({{ color: {hx(cv)}, size: {num(size)}, transparent: true, opacity: 0.85 }});",
         "const points = new THREE.Points(geometry, material);", "scene.add(points);"]
    U = []
    if motion == "rotate":
        sp = rng.choice([0.03, 0.05, 0.1])
        U = [f"points.rotation.y = t * {num(sp)};"]
        mdesc = rng.choice(["slowly rotating", "that slowly swirl around"])
    elif motion == "fall":
        sp = rng.choice([0.5, 1.0, 1.5])
        U = ["const p = geometry.attributes.position.array;", "for (let i = 1; i < p.length; i += 3) {",
             f"  p[i] -= {num(sp)} * 0.016;", f"  if (p[i] < 0) p[i] = {hmax};", "}",
             "geometry.attributes.position.needsUpdate = true;"]
        mdesc = rng.choice(["falling like snow", "that drift down and wrap back to the top"])
    else:
        mdesc = ""
    desc = f"{count} {cn} particles{(' ' + mdesc) if mdesc else ''}"
    think = [f"Requirements: Points cloud, {count} points, color {cn} -> {hx(cv)}, size {num(size)}, spread {spread} x {hmax} x {spread} (y from 0 up).",
             "Build a Float32Array of xyz positions, wrap it in a BufferGeometry 'position' attribute, render with PointsMaterial."]
    if motion == "fall":
        think.append(f"Animation: lower every y each frame and wrap to {hmax} below 0; set needsUpdate = true so the GPU buffer refreshes.")
    elif motion == "rotate":
        think.append("Animation: rotate the whole Points object around y.")
    code = wrap_function(rng, fn, S, U, "points")
    frames = BENCH_FN_FRAMES if bench else ["Write a Three.js function that creates {obj}.", "How do I make {obj} with Three.js Points?",
                                             "make {obj} in three js", "Create a particle system in Three.js: {obj}."] + EXTRA_FN_FRAMES
    prompt = rng.choice([FRAME_OVERRIDE] if FRAME_OVERRIDE and not bench else frames).format(obj=desc)
    return finish(prompt, think, code, "function", dict(points=count, animated=motion != "none"), fn=fn)


def gen_instanced(rng, bench=False):
    n = rng.choice([8, 10, 12, 16, 20, 24])
    lo, hi = rng.choice([(("green", 0x16A34A), ("white", 0xFFFFFF)), (("teal", 0x14B8A6), ("yellow", 0xFACC15)),
                          (("blue", 0x3B82F6), ("pink", 0xEC4899)), (("brown", 0x92400E), ("lime", 0x84CC16))])
    animated = rng.random() < 0.4
    fn = camel(rng.choice(["create", "build"]), rng.choice(["voxel terrain", "block terrain", "instanced grid"]))
    S = ["const geometry = new THREE.BoxGeometry(1, 1, 1);", "const material = new THREE.MeshStandardMaterial();",
         f"const size = {n};", "const mesh = new THREE.InstancedMesh(geometry, material, size * size);",
         "const dummy = new THREE.Object3D();", f"const low = new THREE.Color({hx(lo[1])});", f"const high = new THREE.Color({hx(hi[1])});",
         "const color = new THREE.Color();", "function layout(t) {", "  let i = 0;", "  for (let x = 0; x < size; x++) {",
         "    for (let z = 0; z < size; z++) {",
         "      const h = 1 + 1.5 * (Math.sin(x * 0.5 + t) + 1) * (Math.cos(z * 0.5) + 1) / 2;",
         "      dummy.position.set(x - size / 2, h / 2, z - size / 2);", "      dummy.scale.set(1, h, 1);",
         "      dummy.updateMatrix();", "      mesh.setMatrixAt(i, dummy.matrix);",
         "      color.copy(low).lerp(high, (h - 1) / 3);", "      mesh.setColorAt(i, color);", "      i++;", "    }", "  }",
         "  mesh.instanceMatrix.needsUpdate = true;", "  mesh.instanceColor.needsUpdate = true;", "}",
         "layout(0);", "mesh.castShadow = true;", "scene.add(mesh);"]
    U = ["layout(t);"] if animated else []
    think = [f"Requirements: {n} x {n} = {n * n} boxes as ONE InstancedMesh (one draw call), heights from a sin/cos field, color blends {lo[0]} -> {hi[0]} by height.",
             "Each column: scale.y = h and position.y = h / 2 so its bottom stays on y = 0 (h ranges 1..4).",
             "setMatrixAt + setColorAt per instance, then flag instanceMatrix/instanceColor needsUpdate."]
    if animated:
        think.append("Animation: re-run layout(t) every frame so the height field rolls like a wave.")
    desc = f"a {n} by {n} voxel terrain made of boxes" + (" that ripples over time" if animated else "") + f", colored from {lo[0]} at the bottom to {hi[0]} at the peaks"
    code = wrap_function(rng, fn, S, U, "mesh")
    frames = BENCH_FN_FRAMES if bench else ["Write a Three.js function that creates {obj} using InstancedMesh.", "Use THREE.InstancedMesh to build {obj}.",
                                             "How can I efficiently render {obj} in Three.js?", "make {obj} in three.js with instancing"] + EXTRA_FN_FRAMES
    prompt = rng.choice([FRAME_OVERRIDE] if FRAME_OVERRIDE and not bench else frames).format(obj=desc)
    return finish(prompt, think, code, "function", dict(meshes=[dict(geometry="BoxGeometry", min=n * n, max=n * n)], floor=0, animated=animated), fn=fn)


def gen_picking(rng, bench=False):
    g = make_group_spec(rng, only_holdout=False, single=False, layout="row")
    g["anim"] = "none"
    g["mat"] = rng.choice(["standard", "matte", "glossy", "toon"])
    g["shared"] = False
    sh = g["shape"]
    n = g["n"]
    base = g["color"]
    hl_name, hl = rng.choice([c for c in COLORS if c[0] != base[0]])
    hover = rng.random() < 0.4
    ev = "pointermove" if hover else "pointerdown"
    y = round(sh["half"], 2)
    sp = round(max(sh["radius"] * 2.2, 1.0), 1)
    v = sh["var"]
    S = [f"const geometry = new THREE.{sh['ctor']};", f"const {v}s = [];", f"for (let i = 0; i < {n}; i++) {{",
         f"  const {v} = new THREE.Mesh(geometry, new THREE.{mat_code(rng, g['mat'], base[1])});",
         f"  {v}.position.set((i - {num((n - 1) / 2)}) * {num(sp)}, {num(y)}, 0);", f"  scene.add({v});", f"  {v}s.push({v});", "}",
         "const raycaster = new THREE.Raycaster();", "const pointer = new THREE.Vector2();"]
    if hover:
        S += [f"const base = new THREE.Color({hx(base[1])});", f"const highlight = new THREE.Color({hx(hl)});",
              f"renderer.domElement.addEventListener('{ev}', (event) => {{",
              "  const rect = renderer.domElement.getBoundingClientRect();",
              "  pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;",
              "  pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;",
              "  raycaster.setFromCamera(pointer, camera);",
              f"  const hit = raycaster.intersectObjects({v}s)[0];",
              f"  for (const {v} of {v}s) {{", f"    {v}.material.color.copy(hit && hit.object === {v} ? highlight : base);", "  }", "});"]
        what = rng.choice([f"turn {hl_name} when the mouse hovers over them", f"highlight in {hl_name} on hover"])
    else:
        S += [f"renderer.domElement.addEventListener('{ev}', (event) => {{",
              "  const rect = renderer.domElement.getBoundingClientRect();",
              "  pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;",
              "  pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;",
              "  raycaster.setFromCamera(pointer, camera);",
              f"  const hits = raycaster.intersectObjects({v}s);",
              f"  if (hits.length > 0) hits[0].object.material.color.set({hx(hl)});", "});"]
        what = rng.choice([f"turn {hl_name} when clicked", f"change to {hl_name} when I click them"])
    fn = camel(rng.choice(["create", "add"]), "clickable" if not hover else "hoverable", sh["nouns"][0][1])
    code = wrap_function(rng, fn, S, [], f"{v}s", extra_params=", camera, renderer")
    noun = sh["nouns"][0][1]
    desc = f"{count_phrase(rng, n)} {base[0]} {noun} in a row that {what}"
    think = [f"Requirements: {n} {noun} ({sh['desc']}), base color {base[0]} -> {hx(base[1])}, {'hover' if hover else 'click'} color {hl_name} -> {hx(hl)}.",
             "Each mesh gets its OWN material so recoloring one does not recolor all of them.",
             f"Picking: on '{ev}' convert the mouse to normalized device coords (-1..1, y flipped) using the canvas rect, raycaster.setFromCamera, intersectObjects.",
             "The function needs camera and renderer, so it takes (scene, camera, renderer)."]
    frames = BENCH_FN_FRAMES if bench else ["Write a Three.js function that creates {obj}.", "In Three.js, how do I make {obj}? Use a Raycaster.",
                                             "make {obj} in three js", "Create {obj} with Three.js raycasting."] + EXTRA_FN_FRAMES
    prompt = rng.choice([FRAME_OVERRIDE] if FRAME_OVERRIDE and not bench else frames).format(obj=desc)
    checks = dict(meshes=[dict(geometry=sh["geo"], color=base[1], min=n, max=n)], floor=0, events=[ev])
    return finish(prompt, think, code, "function", checks, fn=fn)


def gen_keyboard(rng, bench=False):
    sh = make_shape(rng, rng.choice(["cube", "sphere", "capsule", "cone"]))
    cn, cv = rng.choice(COLORS)
    speed = rng.choice([3, 4, 5, 6])
    lim = rng.choice([5, 8, 10])
    v = "player"
    y = round(sh["half"], 2)
    S = ["const player = new THREE.Mesh(", f"  new THREE.{sh['ctor']},", f"  new THREE.MeshStandardMaterial({{ color: {hx(cv)} }})", ");",
         f"player.position.y = {num(y)};", "player.castShadow = true;", "scene.add(player);", "const keys = new Set();",
         "window.addEventListener('keydown', (e) => keys.add(e.key.toLowerCase()));",
         "window.addEventListener('keyup', (e) => keys.delete(e.key.toLowerCase()));", "let last = 0;"]
    U = ["const dt = Math.min(t - last, 0.1);", "last = t;", f"const step = {speed} * dt;",
         "if (keys.has('w') || keys.has('arrowup')) player.position.z -= step;",
         "if (keys.has('s') || keys.has('arrowdown')) player.position.z += step;",
         "if (keys.has('a') || keys.has('arrowleft')) player.position.x -= step;",
         "if (keys.has('d') || keys.has('arrowright')) player.position.x += step;",
         f"player.position.x = THREE.MathUtils.clamp(player.position.x, -{lim}, {lim});",
         f"player.position.z = THREE.MathUtils.clamp(player.position.z, -{lim}, {lim});"]
    fn = camel(rng.choice(["create", "add"]), "player", "controls" if rng.random() < 0.5 else "")
    noun = sh["nouns"][0][0]
    code = wrap_function(rng, fn, S, U, "player")
    think = [f"Requirements: a {cn} {noun} ({hx(cv)}) the player moves with WASD and the arrow keys at {speed} units/s, kept inside -{lim}..{lim}.",
             "Track held keys in a Set via keydown/keyup on window; move by speed * dt (frame-rate independent, dt capped at 0.1 s).",
             f"Resting on the floor: y = half-height {num(y)}; clamp x/z with THREE.MathUtils.clamp."]
    desc = rng.choice([f"a {cn} {noun} I can move with WASD", f"a {cn} {noun} controlled by the arrow keys and WASD", f"keyboard movement for a {cn} {noun}"])
    frames = BENCH_FN_FRAMES if bench else ["Write a Three.js function for {obj}.", "How do I make {obj} in Three.js?", "make {obj} in three js",
                                             "Create {obj} using Three.js, limited to a {lim} unit square."] + EXTRA_FN_FRAMES
    prompt = rng.choice([FRAME_OVERRIDE] if FRAME_OVERRIDE and not bench else frames).format(obj=desc, lim=lim * 2)
    checks = dict(meshes=[dict(geometry=sh["geo"], color=cv, min=1, max=1)], floor=0, events=["keydown", "keyup"])
    return finish(prompt, think, code, "function", checks, fn=fn)


def gen_lighting(rng, bench=False):
    kind = rng.choice(["three_point", "colored_orbit", "sunset"])
    if kind == "three_point":
        rim_n, rim = rng.choice(COLORS[:20])
        S = ["const key = new THREE.DirectionalLight(0xffffff, 2.0);", "key.position.set(5, 6, 5);", "key.castShadow = true;", "scene.add(key);",
             "const fill = new THREE.DirectionalLight(0xffffff, 0.6);", "fill.position.set(-6, 3, 4);", "scene.add(fill);",
             f"const rim = new THREE.DirectionalLight({hx(rim)}, 1.4);", "rim.position.set(0, 5, -7);", "scene.add(rim);",
             "scene.add(new THREE.AmbientLight(0xffffff, 0.15));"]
        think = ["Three-point lighting: strong white key from front-right (casts shadows), weak fill from the left to soften shadows,",
                 f"and a {rim_n} rim light ({hx(rim)}) from behind to outline the silhouette. A little ambient so nothing is pitch black."]
        checks = dict(lights=[dict(type="DirectionalLight", color=0xFFFFFF), dict(type="DirectionalLight", color=rim)])
        desc = f"a three-point lighting rig (key, fill and a {rim_n} rim light)"
        fn, U, ret = "createThreePointLights", [], "key, fill, rim"
    elif kind == "colored_orbit":
        n = rng.choice([2, 3, 4])
        cols = rng.sample(COLORS[:20], n)
        R = rng.choice([3, 4, 5])
        arr = ", ".join(hx(c[1]) for c in cols)
        S = [f"const colors = [{arr}];", "const lights = colors.map((c) => {", "  const light = new THREE.PointLight(c, 25, 15);",
             "  scene.add(light);", "  return light;", "});", "scene.add(new THREE.AmbientLight(0xffffff, 0.2));"]
        U = ["lights.forEach((light, i) => {", f"  const a = t * 0.8 + (i / lights.length) * Math.PI * 2;",
             f"  light.position.set(Math.cos(a) * {R}, 2.5, Math.sin(a) * {R});", "});"]
        names = ", ".join(c[0] for c in cols)
        think = [f"Requirements: {n} PointLights colored {names} ({arr}) circling at radius {R}, height 2.5, evenly spaced phases.",
                 "Each light's angle = t * 0.8 + i/n * 2PI; low ambient keeps unlit sides visible."]
        checks = dict(lights=[dict(type="PointLight", color=c[1]) for c in cols], animated=True)
        desc = f"{count_phrase(rng, n)} colored point lights ({names}) circling the scene"
        fn, ret = "createOrbitingLights", "lights"
    else:
        S = ["scene.background = new THREE.Color(0xfdba74);", "scene.fog = new THREE.Fog(0xfdba74, 10, 45);",
             "const sky = new THREE.HemisphereLight(0xffd8a8, 0x3b1f4a, 0.8);", "scene.add(sky);",
             "const sun = new THREE.DirectionalLight(0xff8c42, 2.2);", "sun.position.set(-10, 3, -6);", "sun.castShadow = true;", "scene.add(sun);"]
        think = ["Sunset mood: warm peach background + matching Fog so the horizon blends; HemisphereLight with warm sky / purple ground;",
                 "a low orange DirectionalLight (y = 3) to give long shadows."]
        checks = dict(lights=[dict(type="DirectionalLight", color=0xFF8C42), dict(type="HemisphereLight")], fog=True, background=0xFDBA74)
        desc = "warm sunset lighting with a matching background and fog"
        fn, U, ret = "setupSunsetLighting", [], "sky, sun"
    code = wrap_function(rng, fn, S, U, ret)
    frames = BENCH_FN_FRAMES if bench else ["Write a Three.js function that sets up {obj}.", "How do I add {obj} in Three.js?", "give me {obj} for my three.js scene"]
    prompt = rng.choice([FRAME_OVERRIDE] if FRAME_OVERRIDE and not bench else frames).format(obj=desc)
    return finish(prompt, think, code, "function", checks, fn=fn)


# =============================================================================================
# Edit tasks (read code, change exactly what was asked)
# =============================================================================================
def gen_edit(rng, bench=False):
    g = make_group_spec(rng, only_holdout=bench, single=True)
    if g["anim"] == "colorcycle":
        g["anim"] = "spin"
    code_seed = rng.random()
    c1 = group_code(random.Random(code_seed), g)
    fn = camel("create", g["shape"]["var"])
    code1 = wrap_function(rng, fn, c1["setup"], c1["update"], c1["ret"])
    g2 = dict(g)
    changes = []
    choice = rng.choice(["color", "anim", "both", "material"])
    if choice in ("color", "both"):
        cn, cv = rng.choice([c for c in COLORS if c[1] != g["color"][1]])
        g2["color"] = (cn, cv, True)
        changes.append(rng.choice([f"make it {cn}", f"change the color to {cn}", f"switch the color to {cn}"]))
    if choice in ("anim", "both"):
        opts = [a for a in ["spin", "tumble", "bob", "bounce", "pulse", "orbit", "none"] if a != g["anim"]
                and (g["shape"]["key"], a) not in (set() if bench else HOLDOUT_PAIRS)]
        g2["anim"] = rng.choice(opts)
        g2["hover"] = False
        if g2["anim"] == "none":
            changes.append(rng.choice(["stop the animation", "make it static"]))
        else:
            changes.append(rng.choice(["make it ", "have it "]) + anim_phrase(rng, g2["anim"], False).replace("that ", ""))
    if choice == "material":
        g2["mat"] = rng.choice([m for m in MATERIALS if m != g["mat"]])
        changes.append(f"give it a {MATERIALS[g2['mat']][0][0] or 'standard'} material".replace("  ", " "))
    c2 = group_code(random.Random(code_seed), g2)
    code2 = wrap_function(rng, fn, c2["setup"], c2["update"], c2["ret"])
    ask = " and ".join(changes)
    frames = BENCH_FN_FRAMES if bench else None
    lead = rng.choice(["Here is my Three.js function:", "I have this Three.js code:", "Can you modify this?", "Edit this three.js function:"])
    tail = rng.choice([f"Please {ask}.", f"Can you {ask}?", f"{ask[:1].upper() + ask[1:]}, keep everything else the same."])
    prompt = f"{lead}\n```javascript\n{code1}\n```\n{tail}"
    think = [f"Change request: {ask}. Keep the function name {fn} and everything else the same."] + c2["think"]
    checks = dict(meshes=c2["checks_meshes"], floor=0, animated=c2["animated"])
    return finish(prompt, think, code2, "function", checks, fn=fn)


# =============================================================================================
# Debugging / explanation Q&A (text answers with short fixes; not executed)
# =============================================================================================
DEBUG_QA = [
    (["My Three.js MeshStandardMaterial object renders completely black even though I set its color. Why?",
      "why is my three js mesh totally black",
      "Everything in my Three.js scene is black except MeshBasicMaterial objects. What's wrong?"],
     "Lit materials (MeshStandardMaterial, MeshPhongMaterial, MeshLambertMaterial, MeshPhysicalMaterial) need lights. With no light in the scene they render black. MeshBasicMaterial ignores lights, which is why it still shows.",
     "scene.add(new THREE.AmbientLight(0xffffff, 0.4));\nconst sun = new THREE.DirectionalLight(0xffffff, 1.5);\nsun.position.set(5, 10, 7);\nscene.add(sun);",
     "Add at least one light: an ambient light for base brightness plus a directional light for shape and shading. A fully metallic MeshStandardMaterial (metalness: 1) can also look black without an environment map, so lower metalness or set scene.environment."),
    (["My Three.js shadows don't show up. What am I missing?", "three js castShadow not working", "Why are there no shadows in my Three.js scene?"],
     "Shadows need four switches: the renderer, the light, the objects that cast, and the surfaces that receive.",
     "renderer.shadowMap.enabled = true;\nrenderer.shadowMap.type = THREE.PCFSoftShadowMap;\nsun.castShadow = true;\nmesh.castShadow = true;\nfloor.receiveShadow = true;",
     "Only DirectionalLight, PointLight and SpotLight can cast shadows (not AmbientLight or HemisphereLight). If shadows look cut off, widen the light's shadow camera (sun.shadow.camera.left/right/top/bottom)."),
    (["When I resize the browser my Three.js scene looks stretched.", "three js canvas stretched after resize", "How do I make my Three.js scene responsive?"],
     "The camera aspect ratio and the renderer size are only set once. Update both when the window changes.",
     "window.addEventListener('resize', () => {\n  camera.aspect = window.innerWidth / window.innerHeight;\n  camera.updateProjectionMatrix();\n  renderer.setSize(window.innerWidth, window.innerHeight);\n});",
     "updateProjectionMatrix() is required after changing aspect, otherwise the new value is ignored."),
    (["I set controls.enableDamping = true but my OrbitControls don't glide. Why?", "orbitcontrols damping not working three js"],
     "Damping is applied inside controls.update(), so it only works if you call it every frame.",
     "renderer.setAnimationLoop(() => {\n  controls.update();\n  renderer.render(scene, camera);\n});",
     "Call controls.update() once per frame in your animation loop, before rendering."),
    (["My Three.js object doesn't appear at all. What should I check?", "nothing shows up in my three js scene", "I added a cube but the screen is empty in Three.js."],
     "The usual causes: the mesh was never added, the camera is inside or behind it, or the object is outside the camera's near/far range.",
     "scene.add(cube);\ncamera.position.set(0, 2, 5);\ncamera.lookAt(0, 0, 0);",
     "Also check that you call renderer.render(scene, camera) in a loop, that the renderer's canvas was appended with document.body.appendChild(renderer.domElement), and that the camera's far plane (last PerspectiveCamera argument) is larger than the distance to the object."),
    (["My Three.js animation runs faster on my 144 Hz monitor. How do I fix it?", "three js animation speed depends on frame rate"],
     "If you add a fixed amount per frame, faster screens run more frames per second. Scale motion by the elapsed time instead.",
     "const clock = new THREE.Clock();\nrenderer.setAnimationLoop(() => {\n  const dt = clock.getDelta();\n  cube.rotation.y += 1.5 * dt; // 1.5 radians per second\n  renderer.render(scene, camera);\n});",
     "Using delta time makes the speed the same on 60 Hz and 144 Hz screens."),
    (["I rotated my mesh by 90 but it's at a weird angle in Three.js.", "three js rotation degrees not working"],
     "Three.js rotations are in radians, not degrees. 90 radians is about 14 full turns plus 116 degrees.",
     "mesh.rotation.y = Math.PI / 2; // 90 degrees\nmesh.rotation.x = THREE.MathUtils.degToRad(45);",
     "Use Math.PI / 2 for 90 degrees, or THREE.MathUtils.degToRad() to convert."),
    (["My textures look washed out in Three.js.", "three js texture colors look faded"],
     "Color textures (photos, albedo maps) are stored in sRGB. If the texture is not tagged as sRGB, its colors get decoded wrong and look pale.",
     "const texture = new THREE.TextureLoader().load('wood.jpg');\ntexture.colorSpace = THREE.SRGBColorSpace;",
     "Only set SRGBColorSpace on color maps. Leave data textures (normal, roughness, metalness maps) as they are."),
    (["Two planes flicker where they overlap in Three.js. What is that?", "z-fighting three js flickering"],
     "That is z-fighting: two surfaces at the same depth fight for the same pixels.",
     "decal.position.y = floor.position.y + 0.01; // lift it slightly",
     "Offset one surface a little, or use material.polygonOffset = true with polygonOffsetFactor = -1. A smaller far/near ratio on the camera (e.g. near 0.1 instead of 0.0001) also improves depth precision."),
    (["My Three.js app gets slower every time I remove and re-add objects.", "three js memory leak removing meshes"],
     "scene.remove() only detaches the mesh. Its geometry and material still hold GPU memory until you dispose them.",
     "scene.remove(mesh);\nmesh.geometry.dispose();\nmesh.material.dispose();",
     "Dispose textures too (material.map.dispose()) if nothing else uses them. Better yet, reuse one geometry and material for many meshes."),
    (["What's the difference between MeshBasicMaterial, MeshLambertMaterial and MeshStandardMaterial?",
      "which three js material should I use"],
     "They trade realism for speed. MeshBasicMaterial ignores lights (flat color, cheapest). MeshLambertMaterial does simple matte lighting. MeshStandardMaterial is physically based (roughness and metalness) and looks the most realistic.",
     "new THREE.MeshBasicMaterial({ color: 0xff0000 });\nnew THREE.MeshLambertMaterial({ color: 0xff0000 });\nnew THREE.MeshStandardMaterial({ color: 0xff0000, roughness: 0.4, metalness: 0.2 });",
     "Use Standard for most 3D scenes, Lambert for many cheap matte objects, and Basic for UI, wireframes or things that should not be shaded."),
    (["What do the PerspectiveCamera arguments mean in Three.js?", "explain new THREE.PerspectiveCamera(75, aspect, 0.1, 1000)"],
     "PerspectiveCamera(fov, aspect, near, far): fov is the vertical field of view in degrees, aspect is width / height, and near / far are the closest and farthest distances that get drawn.",
     "const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 100);",
     "Objects closer than near or farther than far are clipped. Keep near as large as you can (0.1 is typical) for better depth precision."),
    (["My object half sinks into the floor in Three.js.", "three js mesh clipping through the ground"],
     "Geometries are centered on their own origin, so a mesh at y = 0 is half below the floor.",
     "const box = new THREE.Mesh(new THREE.BoxGeometry(1, 2, 1), material);\nbox.position.y = 1; // half of the height 2",
     "Set position.y to half the object's height (the radius for a sphere). If it rotates on x or z, use its bounding sphere radius instead, and remember bobbing or scaling animations need extra clearance."),
    (["How do I make an object always face the camera in Three.js?", "three js billboard face camera"],
     "Call lookAt with the camera position every frame, or use a Sprite, which always faces the camera automatically.",
     "renderer.setAnimationLoop(() => {\n  label.lookAt(camera.position);\n  renderer.render(scene, camera);\n});",
     "For simple icons or labels, THREE.Sprite with a SpriteMaterial is cheaper and needs no per-frame code."),
]


def gen_debug(rng, bench=False):
    qs, intro, code, outro = rng.choice(DEBUG_QA)
    q = rng.choice(qs)
    text = (f"User: {q}\nAssistant: <think>\nIdentify the cause, show the minimal fix, then mention the related gotcha.\n</think>\n"
            f"{intro}\n\n```javascript\n{code}\n```\n\n{outro}\n{EOT}")
    return dict(text=text, kind="text", code=None, fn=None, checks=None)


GENERATORS = [
    (gen_object_function, 0.36), (gen_module, 0.20), (gen_compound, 0.10), (gen_particles, 0.05),
    (gen_instanced, 0.05), (gen_picking, 0.06), (gen_keyboard, 0.04), (gen_lighting, 0.04),
    (gen_edit, 0.06), (gen_debug, 0.04),
]


def generate(rng, bench=False):
    r = rng.random()
    acc = 0.0
    for fn, w in GENERATORS:
        acc += w
        if r < acc:
            return fn(rng, bench=bench), fn.__name__
    return GENERATORS[0][0](rng, bench=bench), GENERATORS[0][0].__name__

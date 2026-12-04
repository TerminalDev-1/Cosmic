"""
threejs_flair.py - "visual flair" Three.js tasks for the Cosmic corpus (cosmic_omni_v6).
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

The v5 tasks are correct but visually flat (a lit mesh on a floor). These add the things that make a
three.js scene look good, each built from an explicit spec and checked by tools/threejs_harness.mjs
(and the GLSL by tools/threejs_glsl_check.py in a real WebGL context):

  gen_shader     custom GLSL ShaderMaterial: gradient, scrolling stripes, plasma, ripple rings,
                 fresnel rim glow, vertex-displaced waves; animated through a uTime uniform
  gen_pendulum   real physics: simple pendulum (omega = sqrt(g/L), optional damping), Newton's cradle,
                 chaotic double pendulum (RK4 at a fixed 240 Hz step) with a fading motion trail
  gen_showcase   a polished full module: ACES filmic tone mapping, sRGB output, soft shadows,
                 gradient sky dome shader, fog, key/fill/rim light rig, clearcoat hero object,
                 emissive accent ring, orbiting glow orbs, OrbitControls with damping, resize handling

Every answer opens with the same <think> checklist format as threejs_synth.py (requirements first,
restating the prompt), so the flair data also trains prompt binding. Zero distillation.
"""

import math
import random

import threejs_synth as T

hx, num, camel = T.hx, T.num, T.camel


def glf(x):
    """GLSL float literal (GLSL ES 1.0 needs the decimal point)."""
    s = f"{x:.3f}".rstrip("0")
    return s + "0" if s.endswith(".") else s


def art(phrase):
    """'a' or 'an' + phrase."""
    return ("an " if phrase[:1].lower() in "aeiou" else "a ") + phrase


def two_colors(rng):
    (an, av), (bn, bv) = rng.sample(T.COLORS, 2)
    return (an, av), (bn, bv)


# =============================================================================================
# Shaders
# =============================================================================================
VERT_BASIC = """varying vec2 vUv;
varying vec3 vNormal;
varying vec3 vViewDir;
void main() {
  vUv = uv;
  vNormal = normalize(normalMatrix * normal);
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vViewDir = normalize(-mv.xyz);
  gl_Position = projectionMatrix * mv;
}"""

FRAG_HEAD = """uniform float uTime;
uniform vec3 uColorA;
uniform vec3 uColorB;
varying vec2 vUv;
varying vec3 vNormal;
varying vec3 vViewDir;
void main() {"""

EFFECTS = {
    # key: (phrases, think description, fragment body builder)
    "gradient": (["a smooth animated gradient shader", "a custom GLSL gradient that slowly shifts",
                  "a shader that fades from one color to another"],
                 "fragment mixes uColorA -> uColorB along vUv.y, the blend point drifting with sin(uTime)"),
    "stripes": (["scrolling stripes made with a custom shader", "a GLSL shader with moving stripes",
                 "animated candy stripes in a fragment shader"],
                "fragment: step(0.5, fract(vUv.y * frequency - uTime * speed)) picks uColorA or uColorB"),
    "plasma": (["an animated plasma shader", "a psychedelic plasma effect in GLSL",
                "a swirling plasma pattern with a custom ShaderMaterial"],
               "fragment: sum of three sines of vUv and uTime, mapped to 0..1, mixes uColorA -> uColorB"),
    "rings": (["ripple rings spreading out from the center (custom shader)", "a pulsing rings shader",
               "concentric rings that expand outward, written in GLSL"],
              "fragment: distance from vUv center -> sin(d * frequency - uTime * speed) rings mixing the colors"),
    "fresnel": (["a glowing fresnel rim shader", "a holographic rim-light shader",
                 "a custom shader that glows around the edges"],
                "fragment: fresnel = pow(1 - dot(normal, viewDir), power); edges glow uColorB over a uColorA core, pulsing with uTime"),
    "waves": (["a wavy water surface made with a vertex shader", "an animated ocean of waves in GLSL",
               "a rippling flag-like surface displaced in the vertex shader"],
              "vertex shader displaces z by sin/cos waves of position and uTime; fragment colors by wave height uColorA (troughs) -> uColorB (crests)"),
}


def frag_body(rng, eff):
    sp = glf(rng.choice([0.6, 0.8, 1.0, 1.5, 2.0]))
    if eff == "gradient":
        return (f"  float k = clamp(vUv.y + 0.2 * sin(uTime * {sp}), 0.0, 1.0);\n"
                "  gl_FragColor = vec4(mix(uColorA, uColorB, k), 1.0);\n}"), dict(speed=sp)
    if eff == "stripes":
        fr = glf(rng.choice([6, 8, 10, 12]))
        return (f"  float s = step(0.5, fract(vUv.y * {fr} - uTime * {sp}));\n"
                "  gl_FragColor = vec4(mix(uColorA, uColorB, s), 1.0);\n}"), dict(speed=sp, freq=fr)
    if eff == "plasma":
        fr = glf(rng.choice([6, 8, 10]))
        return (f"  float v = sin(vUv.x * {fr} + uTime * {sp})\n"
                f"          + sin(vUv.y * {fr} * 0.8 - uTime * {sp} * 1.3)\n"
                f"          + sin((vUv.x + vUv.y) * {fr} * 0.6 + uTime * {sp} * 0.7);\n"
                "  float k = 0.5 + 0.5 * sin(v * 1.7);\n"
                "  gl_FragColor = vec4(mix(uColorA, uColorB, k), 1.0);\n}"), dict(speed=sp, freq=fr)
    if eff == "rings":
        fr = glf(rng.choice([4, 6, 8]))
        return ("  float d = distance(vUv, vec2(0.5));\n"
                f"  float k = 0.5 + 0.5 * sin(d * {fr} * 6.2832 - uTime * {sp} * 3.0);\n"
                "  gl_FragColor = vec4(mix(uColorA, uColorB, smoothstep(0.2, 0.8, k)), 1.0);\n}"), dict(speed=sp, freq=fr)
    if eff == "fresnel":
        pw = glf(rng.choice([1.5, 2.0, 2.5, 3.0]))
        return (f"  float f = pow(1.0 - max(dot(normalize(vNormal), normalize(vViewDir)), 0.0), {pw});\n"
                f"  float pulse = 0.75 + 0.25 * sin(uTime * {sp});\n"
                "  vec3 c = mix(uColorA, uColorB, f) * (0.6 + f * 1.4 * pulse);\n"
                "  gl_FragColor = vec4(c, 1.0);\n}"), dict(speed=sp, power=pw)
    raise KeyError(eff)


def wave_shaders(rng):
    sp = glf(rng.choice([0.8, 1.0, 1.4, 1.8]))
    fr = glf(rng.choice([0.8, 1.0, 1.3, 1.6]))
    amp = rng.choice([0.15, 0.2, 0.25, 0.3])
    a = glf(amp)
    vert = ("uniform float uTime;\nvarying vec2 vUv;\nvarying float vH;\nvoid main() {\n  vUv = uv;\n"
            "  vec3 p = position;\n"
            f"  float h = sin(p.x * {fr} + uTime * {sp}) * {a} + cos(p.y * {fr} * 0.8 + uTime * {sp} * 0.9) * {a} * 0.6;\n"
            "  p.z += h;\n  vH = h;\n"
            "  gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);\n}")
    frag = ("uniform vec3 uColorA;\nuniform vec3 uColorB;\nvarying float vH;\nvoid main() {\n"
            f"  float k = clamp(vH / ({a} * 1.6) * 0.5 + 0.5, 0.0, 1.0);\n"
            "  gl_FragColor = vec4(mix(uColorA, uColorB, k), 1.0);\n}")
    return vert, with_colorspace(frag), amp, dict(speed=sp, freq=fr, amp=a)


def with_colorspace(frag):
    """three.js converts built-in materials to the sRGB output; a ShaderMaterial must do it itself,
    or its uniform colors look darker / more saturated than their hex values."""
    assert frag.endswith("\n}")
    return frag[:-1] + "  #include <colorspace_fragment>\n}"


SHADER_SHAPES = {
    "sphere": (["sphere", "ball", "orb"], lambda r: (f"SphereGeometry({num(r)}, 64, 32)", "SphereGeometry", r)),
    "knot": (["torus knot", "knot"], lambda r: (f"TorusKnotGeometry({num(r * 0.6)}, {num(r * 0.2)}, 200, 32)", "TorusKnotGeometry", r * 0.6 * 1.5 + r * 0.2)),
    "box": (["cube", "box"], lambda r: (f"BoxGeometry({num(r * 1.6)}, {num(r * 1.6)}, {num(r * 1.6)})", "BoxGeometry", r * 0.8)),
    "ico": (["icosahedron", "gem"], lambda r: (f"IcosahedronGeometry({num(r)}, 0)", "IcosahedronGeometry", r)),
    "panel": (["panel", "screen", "billboard"], lambda r: (f"PlaneGeometry({num(r * 3)}, {num(r * 2)})", "PlaneGeometry", r)),
}


def gen_shader(rng, bench=False):
    eff = rng.choice(list(EFFECTS))
    (an, av), (bn, bv) = two_colors(rng)
    spin = False
    if eff == "waves":
        size = rng.choice([8, 10, 12])
        vert, frag, amp, params = wave_shaders(rng)
        geo_ctor, geo, noun, var = f"PlaneGeometry({size}, {size}, 128, 128)", "PlaneGeometry", "surface", "water"
        y = amp * 1.6 + 0.05
        place = ["mesh.rotation.x = -Math.PI / 2;", f"mesh.position.y = {num(round(y, 3))};"]
        floor_note = f"flat plane rotated -PI/2 at y = {num(round(y, 3))} (above the max wave height {num(round(amp * 1.6, 3))})"
        shape_req = f"1 x {size}x{size} PlaneGeometry with 128x128 segments (enough vertices to bend)"
        side = ""
    else:
        skey = rng.choice(list(SHADER_SHAPES))
        nouns, mk = SHADER_SHAPES[skey]
        noun = rng.choice(nouns)
        r = rng.choice([0.8, 1.0, 1.2])
        geo_ctor, geo, half = mk(r)
        vert = VERT_BASIC
        body, params = frag_body(rng, eff)
        frag = with_colorspace(FRAG_HEAD + "\n" + body)
        var = "mesh"
        hover = round(half + rng.choice([0.1, 0.3, 0.5]), 3)
        if skey == "panel":
            hover = round(half + 0.2, 3)
        spin = skey != "panel" and rng.random() < 0.6
        place = [f"mesh.position.y = {num(hover)};"]
        if spin:
            # a spinning mesh can swing its far corner lower than its rest pose: keep the bounding radius clear
            rad = {"box": r * 0.8 * math.sqrt(3), "knot": half * 1.15}.get(skey, half)
            hover = round(max(hover, rad + 0.1), 3)
            place = [f"mesh.position.y = {num(hover)};"]
        floor_note = f"lowest point {'(bounding radius while spinning) ' if spin else ''}stays above y = 0 at y = {num(hover)}"
        shape_req = f"1 x {noun} -> {geo_ctor}"
        side = "    side: THREE.DoubleSide,\n" if skey == "panel" else ""
    fn = camel(rng.choice(T.FN_VERBS), eff if eff != "waves" else "wave", noun.split()[-1])
    eff_phrase = rng.choice(EFFECTS[eff][0])
    obj = rng.choice([
        f"{art(noun)} with {eff_phrase} going from {an} to {bn}",
        f"{eff_phrase} on {art(noun)}, colors {an} and {bn}",
        f"{art(noun)} using {eff_phrase} ({an} and {bn})",
    ]) if eff != "waves" else rng.choice([
        f"{eff_phrase}, {an} in the troughs and {bn} on the crests",
        f"{eff_phrase} colored from {an} to {bn}",
    ])
    if spin:
        obj += rng.choice([", slowly spinning", " that spins slowly", ", rotating gently"])
    code = ["import * as THREE from 'three';", "", f"export function {fn}(scene) {{",
            "  const material = new THREE.ShaderMaterial({",
            "    uniforms: {",
            "      uTime: { value: 0 },",
            f"      uColorA: {{ value: new THREE.Color({hx(av)}) }},",
            f"      uColorB: {{ value: new THREE.Color({hx(bv)}) }},",
            "    },", side.rstrip("\n") if side else None,
            "    vertexShader: `", *vert.split("\n"), "`,",
            "    fragmentShader: `", *frag.split("\n"), "`,",
            "  });", "",
            f"  const mesh = new THREE.Mesh(new THREE.{geo_ctor}, material);",
            *("  " + p for p in place),
            "  scene.add(mesh);", "",
            "  return {", "    mesh,", "    update(t) {", "      material.uniforms.uTime.value = t;"]
    if spin:
        code.append(f"      mesh.rotation.y = t * {num(rng.choice([0.3, 0.4, 0.6]))};")
    code += ["    },", "  };", "}"]
    code = "\n".join(c for c in code if c is not None)
    think = [
        f"Requirements: {shape_req}; custom ShaderMaterial ({eff}); colors {an} -> {hx(av)} as uColorA and {bn} -> {hx(bv)} as uColorB.",
        f"Shader: uniforms uTime (float), uColorA, uColorB (vec3). {EFFECTS[eff][1]}; end with #include <colorspace_fragment> so the colors match their hex values on screen.",
        f"Layout: single mesh, {floor_note}. Animation: update(t) sets material.uniforms.uTime.value = t{'; mesh.rotation.y spins' if spin else ''}.",
        f"Return {{ mesh, update(t) }} from {fn}(scene).",
    ]
    prompt = rng.choice(T.FN_FRAMES).format(obj=obj)
    checks = dict(meshes=[dict(geometry=geo, material="ShaderMaterial", min=1, max=1)],
                  shader=dict(uniforms=["uTime", "uColorA", "uColorB"], colors=dict(uColorA=av, uColorB=bv)),
                  floor=0, animated=True)
    return T.finish(prompt, think, code, "function", checks, fn=fn)


# =============================================================================================
# Pendulums (real physics)
# =============================================================================================
def bob_material(rng):
    key = rng.choice(["metal", "glossy", "clearcoat", "standard", "glow"])
    cn, cv = rng.choice(T.COLORS)
    adj = rng.choice(T.MATERIALS[key][0]) or ""
    return key, cn, cv, adj, T.mat_code(rng, key, cv)


def gen_pendulum(rng, bench=False):
    kind = rng.choice(["simple", "simple", "cradle", "double"])
    key, cn, cv, adj, mcode = bob_material(rng)
    mtype = T.MATERIALS[key][1]
    desc_mat = (adj + " " if adj else "") + cn
    if kind == "simple":
        L = rng.choice([2.0, 2.5, 3.0, 3.5])
        R = rng.choice([0.35, 0.45, 0.55])
        A = rng.choice([0.4, 0.5, 0.6, 0.7])
        damp = rng.random() < 0.4
        gam = rng.choice([0.05, 0.08, 0.12])
        H = round(L + R + rng.choice([0.4, 0.6, 0.8]), 2)
        fn = camel(rng.choice(T.FN_VERBS), "pendulum")
        obj = rng.choice([f"a swinging pendulum with {art(desc_mat)} bob", f"a pendulum with {art(desc_mat)} weight that swings back and forth",
                          f"{art(desc_mat)} pendulum swinging under gravity"])
        if damp:
            obj += rng.choice([" that slowly loses energy", ", with damping so the swing dies down", " that gradually comes to rest"])
        upd = (f"pivot.rotation.z = amplitude * Math.cos(omega * t){f' * Math.exp(-{num(gam)} * t)' if damp else ''};")
        code = f"""import * as THREE from 'three';

export function {fn}(scene) {{
  const length = {num(L)};
  const pivot = new THREE.Group();
  pivot.position.set(0, {num(H)}, 0);
  scene.add(pivot);

  const mount = new THREE.Mesh(
    new THREE.BoxGeometry(1.2, 0.12, 0.3),
    new THREE.MeshStandardMaterial({{ color: 0x9ca3af, metalness: 0.8, roughness: 0.3 }})
  );
  mount.position.set(0, {num(round(H + 0.06, 3))}, 0);
  scene.add(mount);

  const rod = new THREE.Mesh(
    new THREE.CylinderGeometry(0.025, 0.025, length, 12),
    new THREE.MeshStandardMaterial({{ color: 0xd1d5db, metalness: 0.9, roughness: 0.2 }})
  );
  rod.position.y = -length / 2;
  pivot.add(rod);

  const bob = new THREE.Mesh(new THREE.SphereGeometry({num(R)}, 32, 16), new THREE.{mcode});
  bob.position.y = -length;
  bob.castShadow = true;
  pivot.add(bob);

  // Small-angle solution of theta'' = -(g / L) sin(theta): theta(t) = A cos(omega t), omega = sqrt(g / L).
  const g = 9.81;
  const omega = Math.sqrt(g / length);
  const amplitude = {num(A)};

  return {{
    bob,
    update(t) {{
      {upd}
    }},
  }};
}}"""
        think = [f"Requirements: 1 x pendulum: rod CylinderGeometry(0.025, 0.025, {num(L)}) + bob SphereGeometry({num(R)}); bob color {cn} -> {hx(cv)}; material {T.mat_note(key)}.",
                 f"Physics: theta(t) = {num(A)} * cos(omega * t){f' * exp(-{num(gam)} t) (damping)' if damp else ''}, omega = sqrt(9.81 / {num(L)}); rotate a pivot Group on z so rod and bob swing together.",
                 f"Floor: pivot at y = {num(H)}, lowest point {num(H)} - {num(L)} - {num(R)} = {num(round(H - L - R, 2))} > 0.",
                 f"Return {{ bob, update(t) }} from {fn}(scene)."]
        checks = dict(meshes=[dict(geometry="SphereGeometry", material=mtype, color=cv, min=1, max=1),
                              dict(geometry="CylinderGeometry", min=1)], floor=0, animated=True)
    elif kind == "cradle":
        n = rng.choice([3, 4, 5, 6, 7])
        R = rng.choice([0.3, 0.35])
        L = rng.choice([2.0, 2.4, 2.8])
        A = rng.choice([0.5, 0.6, 0.7])
        H = round(L + R + 0.7, 2)
        fn = camel(rng.choice(T.FN_VERBS), "newtons", "cradle")
        obj = rng.choice([f"a Newton's cradle with {n} {desc_mat} balls", f"a Newton's cradle: {n} {desc_mat} balls hanging in a row",
                          f"a desk toy Newton's cradle using {T.count_phrase(rng, n)} {desc_mat} balls"])
        span = round((n - 1) * 2 * R, 3)
        code = f"""import * as THREE from 'three';

export function {fn}(scene) {{
  const count = {n};
  const radius = {num(R)};
  const length = {num(L)};
  const topY = {num(H)};
  const frameMat = new THREE.MeshStandardMaterial({{ color: 0x9ca3af, metalness: 0.9, roughness: 0.25 }});

  const bar = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.04, {num(round(span + 1.2, 3))}, 12), frameMat);
  bar.rotation.z = Math.PI / 2;
  bar.position.y = topY;
  scene.add(bar);
  for (const x of [{num(-round(span / 2 + 0.6, 3))}, {num(round(span / 2 + 0.6, 3))}]) {{
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.04, topY, 12), frameMat);
    post.position.set(x, topY / 2, 0);
    scene.add(post);
  }}

  const ballMat = new THREE.{mcode};
  const pivots = [];
  for (let i = 0; i < count; i++) {{
    const pivot = new THREE.Group();
    pivot.position.set((i - (count - 1) / 2) * radius * 2, topY, 0);
    const string = new THREE.Mesh(new THREE.CylinderGeometry(0.01, 0.01, length, 6), frameMat);
    string.position.y = -length / 2;
    const ball = new THREE.Mesh(new THREE.SphereGeometry(radius, 32, 16), ballMat);
    ball.position.y = -length;
    ball.castShadow = true;
    pivot.add(string, ball);
    scene.add(pivot);
    pivots.push(pivot);
  }}

  // Only the end balls move: the left one swings out while sin < 0, the right one while sin > 0.
  const omega = Math.sqrt(9.81 / length);
  const amplitude = {num(A)};
  return {{
    pivots,
    update(t) {{
      const s = Math.sin(omega * t);
      pivots[0].rotation.z = amplitude * Math.min(0, s);
      pivots[count - 1].rotation.z = amplitude * Math.max(0, s);
    }},
  }};
}}"""
        think = [f"Requirements: {n} x ball SphereGeometry({num(R)}) touching in a row (spacing 2r = {num(2 * R)}); color {cn} -> {hx(cv)}; material {T.mat_note(key)}; metal frame (top bar + 2 posts) and strings.",
                 f"Physics: each ball hangs from its own pivot Group at y = {num(H)}; omega = sqrt(9.81 / {num(L)}); only the end balls swing, alternating (left while sin < 0, right while sin > 0).",
                 f"Floor: balls rest at {num(H)} - {num(L)} - {num(R)} = {num(round(H - L - R, 2))} > 0; posts stand from y = 0.",
                 f"Return {{ pivots, update(t) }} from {fn}(scene)."]
        checks = dict(meshes=[dict(geometry="SphereGeometry", material=mtype, color=cv, min=n, max=n),
                              dict(geometry="CylinderGeometry", min=n + 3)], floor=0, animated=True)
    else:
        L1, L2 = rng.choice([1.4, 1.6, 1.8]), rng.choice([1.2, 1.4, 1.6])
        R = rng.choice([0.2, 0.25])
        a1, a2 = rng.choice([1.6, 2.0, 2.4]), rng.choice([1.0, 2.2, 2.8])
        (tn, tv) = rng.choice(T.COLORS)
        H = round(L1 + L2 + R + 0.6, 2)
        fn = camel(rng.choice(T.FN_VERBS), "double", "pendulum")
        obj = rng.choice([f"a chaotic double pendulum with {desc_mat} bobs and a {tn} motion trail",
                          f"a double pendulum simulation ({desc_mat} bobs) that leaves a {tn} trail",
                          f"a realistic double pendulum, {desc_mat} weights, drawing a {tn} trail behind the lower bob"])
        code = f"""import * as THREE from 'three';

export function {fn}(scene) {{
  const L1 = {num(L1)}, L2 = {num(L2)}, m1 = 1, m2 = 1, g = 9.81;
  const origin = new THREE.Vector3(0, {num(H)}, 0);
  let state = [{num(a1)}, 0, {num(a2)}, 0]; // [theta1, omega1, theta2, omega2]

  const rodMat = new THREE.MeshStandardMaterial({{ color: 0xd1d5db, metalness: 0.9, roughness: 0.2 }});
  const bobMat = new THREE.{mcode};
  const rod1 = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, L1, 12), rodMat);
  const rod2 = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, L2, 12), rodMat);
  const bob1 = new THREE.Mesh(new THREE.SphereGeometry({num(R)}, 32, 16), bobMat);
  const bob2 = new THREE.Mesh(new THREE.SphereGeometry({num(R)}, 32, 16), bobMat);
  bob1.castShadow = bob2.castShadow = true;
  scene.add(rod1, rod2, bob1, bob2);

  const TRAIL = 720;
  const trailPos = new Float32Array(TRAIL * 3);
  const trailGeo = new THREE.BufferGeometry();
  trailGeo.setAttribute('position', new THREE.BufferAttribute(trailPos, 3));
  const trail = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({{ color: {hx(tv)}, transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending }}));
  scene.add(trail);

  function deriv([t1, w1, t2, w2]) {{
    const d = t1 - t2;
    const den = 2 * m1 + m2 - m2 * Math.cos(2 * d);
    const a1 = (-g * (2 * m1 + m2) * Math.sin(t1) - m2 * g * Math.sin(t1 - 2 * t2)
      - 2 * Math.sin(d) * m2 * (w2 * w2 * L2 + w1 * w1 * L1 * Math.cos(d))) / (L1 * den);
    const a2 = (2 * Math.sin(d) * (w1 * w1 * L1 * (m1 + m2) + g * (m1 + m2) * Math.cos(t1)
      + w2 * w2 * L2 * m2 * Math.cos(d))) / (L2 * den);
    return [w1, a1, w2, a2];
  }}
  function rk4(h) {{
    const add = (s, k, f) => s.map((v, i) => v + k[i] * f);
    const k1 = deriv(state), k2 = deriv(add(state, k1, h / 2));
    const k3 = deriv(add(state, k2, h / 2)), k4 = deriv(add(state, k3, h));
    state = state.map((v, i) => v + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
  }}
  function place() {{
    const [t1, , t2] = state;
    const p1 = new THREE.Vector3(L1 * Math.sin(t1), -L1 * Math.cos(t1), 0).add(origin);
    const p2 = new THREE.Vector3(L2 * Math.sin(t2), -L2 * Math.cos(t2), 0).add(p1);
    bob1.position.copy(p1);
    bob2.position.copy(p2);
    rod1.position.copy(origin).lerp(p1, 0.5);
    rod1.rotation.z = t1;
    rod2.position.copy(p1).lerp(p2, 0.5);
    rod2.rotation.z = t2;
    trailPos.copyWithin(3, 0, (TRAIL - 1) * 3);
    trailPos.set([p2.x, p2.y, p2.z], 0);
    trailGeo.attributes.position.needsUpdate = true;
  }}
  place();
  for (let i = 1; i < TRAIL; i++) trailPos.set([bob2.position.x, bob2.position.y, bob2.position.z], i * 3);

  // Fixed 240 Hz RK4 steps, independent of the frame rate.
  const h = 1 / 240;
  let last = null, acc = 0;
  return {{
    bob2,
    update(t) {{
      if (last === null) last = t;
      acc += Math.min(t - last, 0.1);
      last = t;
      while (acc >= h) {{ rk4(h); acc -= h; }}
      place();
    }},
  }};
}}"""
        think = [f"Requirements: double pendulum: 2 rods CylinderGeometry (L1 = {num(L1)}, L2 = {num(L2)}) + 2 bobs SphereGeometry({num(R)}); bob color {cn} -> {hx(cv)}; material {T.mat_note(key)}; {tn} -> {hx(tv)} Line trail behind the lower bob.",
                 "Physics: standard double-pendulum equations (equal masses), integrated with RK4 at a fixed 1/240 s step using an accumulator, so the motion is frame-rate independent and chaotic.",
                 f"Floor: pivot at y = {num(H)}; the bobs can never reach below {num(H)} - {num(L1)} - {num(L2)} - {num(R)} = {num(round(H - L1 - L2 - R, 2))} > 0.",
                 f"Return {{ bob2, update(t) }} from {fn}(scene)."]
        checks = dict(meshes=[dict(geometry="SphereGeometry", material=mtype, color=cv, min=2, max=2),
                              dict(geometry="CylinderGeometry", min=2)], floor=0, animated=True)
    prompt = rng.choice(T.FN_FRAMES).format(obj=obj)
    return T.finish(prompt, think, code, "function", checks, fn=fn)


# =============================================================================================
# Polished showcase module
# =============================================================================================
SKIES = [("sunset", 0xff7e5f, 0x2b1055), ("dusk", 0x6a82fb, 0x0b1026), ("dawn", 0xffd6a5, 0x8ec5fc),
         ("midnight", 0x1e3a8a, 0x020617), ("studio", 0x9ca3af, 0x111827), ("aurora", 0x34d399, 0x0f172a)]
HERO = {"knot": (["torus knot", "knot"], "TorusKnotGeometry", "TorusKnotGeometry(0.8, 0.28, 256, 32)", 0.8 * 1.5 + 0.28),
        "sphere": (["sphere", "orb"], "SphereGeometry", "SphereGeometry(1, 64, 32)", 1.0),
        "ico": (["icosahedron", "gem"], "IcosahedronGeometry", "IcosahedronGeometry(1, 0)", 1.0),
        "torus": (["torus", "donut"], "TorusGeometry", "TorusGeometry(0.9, 0.35, 64, 128)", 1.25),
        "capsule": (["capsule", "pill"], "CapsuleGeometry", "CapsuleGeometry(0.6, 1, 16, 32)", 1.1)}


def gen_showcase(rng, bench=False):
    hk = rng.choice(list(HERO))
    nouns, geo, ctor, half = HERO[hk]
    noun = rng.choice(nouns)
    (cn, cv), (acn, acv) = two_colors(rng)
    sky_name, top, bottom = rng.choice(SKIES)
    finish = rng.choice([("glossy", "metalness: 0.2, roughness: 0.25, clearcoat: 1, clearcoatRoughness: 0.05"),
                         ("metallic", "metalness: 1, roughness: 0.2, clearcoat: 0.5"),
                         ("pearly", "metalness: 0.1, roughness: 0.3, clearcoat: 1, iridescence: 1, iridescenceIOR: 1.3")])
    n_orbs = rng.choice([3, 4, 5, 6])
    expo = rng.choice([1.0, 1.1, 1.2])
    base_y = round(half + 0.6, 3)
    obj = rng.choice([f"a polished showroom scene with {art(finish[0])} {cn} {noun}, a {sky_name} gradient sky and soft shadows",
                      f"a good-looking hero shot: {finish[0]} {cn} {noun} on a stage, {acn} glow accents, {sky_name} sky",
                      f"a cinematic scene with a floating {finish[0]} {cn} {noun}, {n_orbs} {acn} glowing orbs orbiting it, {sky_name} sky"])
    extras = rng.choice(["", ", with orbit controls", ", tone mapped, with orbit controls and resize handling"])
    prompt = rng.choice(T.MOD_FRAMES).format(obj=obj, extras=extras)
    code = f"""import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';

const renderer = new THREE.WebGLRenderer({{ antialias: true }});
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = {num(expo)};
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.fog = new THREE.Fog({hx(bottom)}, 14, 45);

const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 200);
camera.position.set(4.5, 3.2, 6.5);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, {num(base_y)}, 0);
controls.enableDamping = true;

// Gradient sky dome ({sky_name}): a big sphere seen from inside, colored by height in a shader.
const sky = new THREE.Mesh(
  new THREE.SphereGeometry(80, 32, 16),
  new THREE.ShaderMaterial({{
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {{ uTop: {{ value: new THREE.Color({hx(top)}) }}, uBottom: {{ value: new THREE.Color({hx(bottom)}) }} }},
    vertexShader: `
varying vec3 vWorld;
void main() {{
  vec4 w = modelMatrix * vec4(position, 1.0);
  vWorld = w.xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
}}`,
    fragmentShader: `
uniform vec3 uTop;
uniform vec3 uBottom;
varying vec3 vWorld;
void main() {{
  float h = clamp(normalize(vWorld).y * 0.5 + 0.5, 0.0, 1.0);
  gl_FragColor = vec4(mix(uBottom, uTop, pow(h, 0.8)), 1.0);
  #include <colorspace_fragment>
}}`,
  }})
);
scene.add(sky);

// Three-point lighting: warm key (casts soft shadows), sky/ground fill, colored rim.
scene.add(new THREE.HemisphereLight({hx(top)}, 0x1f2937, 0.6));
const key = new THREE.DirectionalLight(0xfff1e0, 2.2);
key.position.set(5, 8, 4);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
key.shadow.radius = 4;
Object.assign(key.shadow.camera, {{ left: -6, right: 6, top: 6, bottom: -6, near: 1, far: 30 }});
scene.add(key);
const rim = new THREE.PointLight({hx(acv)}, 40, 20);
rim.position.set(-3, 3, -3);
scene.add(rim);

const ground = new THREE.Mesh(
  new THREE.CircleGeometry(16, 96),
  new THREE.MeshStandardMaterial({{ color: 0x1f2937, roughness: 0.85 }})
);
ground.rotation.x = -Math.PI / 2;
ground.receiveShadow = true;
scene.add(ground);

const hero = new THREE.Mesh(
  new THREE.{ctor},
  new THREE.MeshPhysicalMaterial({{ color: {hx(cv)}, {finish[1]} }})
);
hero.position.y = {num(base_y)};
hero.castShadow = true;
scene.add(hero);

// Emissive accent ring on the stage floor.
const ring = new THREE.Mesh(
  new THREE.TorusGeometry({num(round(half + 1.2, 3))}, 0.04, 16, 128),
  new THREE.MeshStandardMaterial({{ color: {hx(acv)}, emissive: {hx(acv)}, emissiveIntensity: 2 }})
);
ring.rotation.x = -Math.PI / 2;
ring.position.y = 0.05;
scene.add(ring);

// Small glowing orbs circling the hero.
const orbs = [];
for (let i = 0; i < {n_orbs}; i++) {{
  const orb = new THREE.Mesh(
    new THREE.SphereGeometry(0.12, 24, 12),
    new THREE.MeshStandardMaterial({{ color: {hx(acv)}, emissive: {hx(acv)}, emissiveIntensity: 3 }})
  );
  scene.add(orb);
  orbs.push(orb);
}}

window.addEventListener('resize', () => {{
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
}});

renderer.setAnimationLoop((ms) => {{
  const t = ms / 1000;
  hero.rotation.y = t * 0.4;
  hero.position.y = {num(base_y)} + Math.sin(t * 1.2) * 0.15;
  orbs.forEach((orb, i) => {{
    const a = t * 0.8 + (i / {n_orbs}) * Math.PI * 2;
    orb.position.set(Math.cos(a) * {num(round(half + 1.2, 3))}, {num(base_y)} + Math.sin(t * 2 + i) * 0.4, Math.sin(a) * {num(round(half + 1.2, 3))});
  }});
  controls.update();
  renderer.render(scene, camera);
}});"""
    think = [f"Requirements: hero {noun} -> {ctor}, {finish[0]} MeshPhysicalMaterial color {cn} -> {hx(cv)}; accents {acn} -> {hx(acv)} (emissive floor ring + {n_orbs} orbiting glow orbs + rim light); {sky_name} sky {hx(top)} -> {hx(bottom)}.",
             "Look: ACESFilmicToneMapping + SRGBColorSpace output, PCFSoftShadowMap, gradient sky dome ShaderMaterial (BackSide, #include <colorspace_fragment> keeps the sky colors true), Fog in the horizon color, key/fill/rim light rig.",
             f"Layout: hero floats at y = {num(base_y)} +- 0.15 (half-height {num(round(half, 2))}, never touches the floor); ring at y = 0.05; OrbitControls with damping; resize handler.",
             "Loop: setAnimationLoop -> spin + bob the hero, orbit the orbs, controls.update(), render."]
    checks = dict(meshes=[dict(geometry=geo, material="MeshPhysicalMaterial", color=cv, min=1, max=1),
                          dict(geometry="TorusGeometry", emissive=acv, min=1),
                          dict(geometry="SphereGeometry", emissive=acv, min=n_orbs, max=n_orbs)],
                  shadows=True, fog=True, tone_mapping="ACESFilmicToneMapping", resize=True, lit=True,
                  animated=True, floor=0, lights=[dict(type="DirectionalLight"), dict(type="PointLight", color=acv)],
                  shader=dict(uniforms=["uTop", "uBottom"], colors=dict(uTop=top, uBottom=bottom)))
    return T.finish(prompt, think, code, "module", checks)


FLAIR = [(gen_shader, 0.45), (gen_pendulum, 0.30), (gen_showcase, 0.25)]


def generate(rng):
    r, acc = rng.random(), 0.0
    for g, w in FLAIR:
        acc += w
        if r < acc:
            return g(rng), g.__name__
    return FLAIR[0][0](rng), FLAIR[0][0].__name__

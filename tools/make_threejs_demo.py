"""
make_threejs_demo.py - Turn a Cosmic --prompts-file run into a live Three.js demo page + scores.
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

  python tools/make_threejs_demo.py --bench bench/threejs_v1 --ids bench/threejs_v1/fast_ids.json \
      --log infer.log --out demos/v07_200m --three-root <node_modules/three> --title "Cosmic v0.7 4B (200m)"

Writes into --out:
  samples_raw.txt      the model's full answers, verbatim
  sample_XX_<gen>.js   the code block extracted from each answer, unedited
  results.json         per-prompt harness verdict (runs / meets the spec) from tools/threejs_harness.mjs
  index.html           every generated program running live side by side, labelled with its prompt
"""

import argparse
import html
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
THREE_VER = "0.170.0"

STAGE = """import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import * as M from './__model__';
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xdde4ec);
const camera = new THREE.PerspectiveCamera(55, innerWidth / innerHeight, 0.1, 2000);
camera.position.set(0, 5, 11);
camera.lookAt(0, 1, 0);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(innerWidth, innerHeight);
renderer.shadowMap.enabled = true;
document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight(0xffffff, 0x94a3b8, 1.1));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(5, 10, 6);
sun.castShadow = true;
scene.add(sun);
const floor = new THREE.Mesh(new THREE.PlaneGeometry(800, 800), new THREE.MeshStandardMaterial({ color: 0xc5ced9 }));
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);
const fn = Object.values(M).find((v) => typeof v === 'function');
const ret = fn(scene, camera, renderer) || {};
// Frame whatever the function built (a fixed far-away camera makes small objects look like specks).
const box = new THREE.Box3();
scene.traverse((o) => { if ((o.isMesh || o.isPoints || o.isLine) && o !== floor) box.expandByObject(o); });
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.495; // never orbit under the floor
if (!box.isEmpty()) {
  const c = box.getCenter(new THREE.Vector3());
  const r = Math.max(...box.getSize(new THREE.Vector3()).toArray(), 1.5);
  camera.position.set(c.x + r * 1.1, c.y + r * 0.75, c.z + r * 2.1);
  controls.target.copy(c);
  scene.fog = new THREE.Fog(0xdde4ec, r * 6, r * 22); // floor fades into the backdrop, no hard edge
} else scene.fog = new THREE.Fog(0xdde4ec, 25, 90);
addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});
renderer.setAnimationLoop((ms) => {
  if (ret.update) ret.update(ms / 1000);
  controls.update();
  renderer.render(scene, camera);
});
"""


# Loaded before a full-module answer: every renderer.render() calls scene.onBeforeRender(renderer, scene, camera)
# (a no-op on Object3D.prototype), so hooking it on Scene.prototype attaches OrbitControls to the model's own camera
# on the first frame, aimed at the middle of what it built. (WebGLRenderer.render itself is defined per instance in
# the constructor, so it cannot be wrapped on the prototype.) The model's code itself is not touched.
ORBIT_HOOK = """<script type=module>
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
let controls = null;
THREE.Scene.prototype.onBeforeRender = function (renderer, scene, camera) {
  if (!controls && camera && camera.isPerspectiveCamera) {
    controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.maxPolarAngle = Math.PI * 0.495; // never orbit under the floor
    const box = new THREE.Box3();
    scene.traverse((o) => { if ((o.isMesh || o.isPoints) && !(o.geometry && o.geometry.type === 'PlaneGeometry')) box.expandByObject(o); });
    if (!box.isEmpty()) controls.target.copy(box.getCenter(new THREE.Vector3()));
  }
  if (controls) controls.update();
};
</script>"""


def extract_code(answer):
    m = re.search(r"```(?:javascript|js)?\s*\n(.*?)(?:```|$)", answer, re.S)
    return m.group(1).strip() if m else None


def frame_doc(code, kind):
    """A self-contained iframe document that runs the model's code unedited."""
    imp = {"imports": {"three": f"https://unpkg.com/three@{THREE_VER}/build/three.module.js",
                       "three/addons/": f"https://unpkg.com/three@{THREE_VER}/examples/jsm/"}}
    err = ("<script>window.addEventListener('error',e=>{document.body.insertAdjacentHTML('beforeend',"
           "'<pre class=e>'+String(e.message).replace(/</g,'&lt;')+'</pre>')});"
           "window.addEventListener('unhandledrejection',e=>{document.body.insertAdjacentHTML('beforeend',"
           "'<pre class=e>'+String(e.reason).replace(/</g,'&lt;')+'</pre>')});</script>")
    if kind == "module":
        orbit = "" if "OrbitControls" in code else ORBIT_HOOK
        body = orbit + "<script type=module>\n" + code.replace("</script", "<\\/script") + "\n</script>"
    else:
        # The model's module is loaded from a Blob URL so it runs exactly as written. Its source travels
        # as a JSON string literal ("</" escaped so it can never close the surrounding <script> tag).
        stage = STAGE.replace("import * as M from './__model__';",
                              "const M = await import(URL.createObjectURL(new Blob([MODEL_SRC], {type: 'text/javascript'})));")
        # Blob modules cannot use the import map, so point their bare 'three' import at the CDN.
        model_src = code.replace("from 'three';", f"from 'https://unpkg.com/three@{THREE_VER}/build/three.module.js';") \
                        .replace('from "three";', f"from 'https://unpkg.com/three@{THREE_VER}/build/three.module.js';") \
                        .replace("from 'three/addons/", f"from 'https://unpkg.com/three@{THREE_VER}/examples/jsm/")
        lit = json.dumps(model_src).replace("</", "<\\/")
        body = f"<script type=module>\nconst MODEL_SRC = {lit};\n{stage}\n</script>"
    return ("<!DOCTYPE html><html><head><meta charset=utf-8><style>html,body{margin:0;height:100%;overflow:hidden;"
            "background:#dde4ec}pre.e{position:absolute;left:6px;bottom:6px;right:6px;margin:0;color:#fecaca;"
            "background:#450a0acc;font:11px/1.4 monospace;padding:6px;white-space:pre-wrap}</style>"
            f"<script type=importmap>{json.dumps(imp)}</script>{err}</head><body>{body}</body></html>")


def score_run(label, log_path, specs, ids, out_dir, three_root):
    """Extract each answer's code, save it, and run the harness on it."""
    run_dir = os.path.join(out_dir, label)
    os.makedirs(run_dir, exist_ok=True)
    log = open(log_path, encoding="utf-8", errors="replace").read()
    samples = {int(m.group(1)): m.group(2) for m in re.finditer(r"<<<COSMIC_SAMPLE (\d+)>>>\n(.*?)\n<<<COSMIC_END>>>", log, re.S)}
    rows, items, raw = [], [], []
    for i, sid in enumerate(ids):
        s = specs[sid]
        txt = samples.get(i, "")
        ans = txt.split("\nAssistant: ", 1)[1] if "\nAssistant: " in txt else ""
        code = extract_code(ans)
        raw.append(f"===== [{i}] {s['gen']} =====\n{txt}\n")
        fname = None
        if code:
            fname = f"{label}/sample_{i:02d}_{s['gen'].replace('gen_', '')}.js"
            open(os.path.join(out_dir, fname), "w", encoding="utf-8", newline="\n").write(code + "\n")
            items.append(dict(id=i, kind=s["kind"], code=code, fn=s["fn"], checks=s["checks"]))
        rows.append(dict(i=i, kind=s["kind"], file=fname, code=code))
    open(os.path.join(run_dir, "samples_raw.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(raw))
    res = {}
    if items:
        inp, outp = os.path.join(run_dir, "_h_in.jsonl"), os.path.join(run_dir, "_h_out.jsonl")
        with open(inp, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it) + "\n")
        subprocess.run(["node", os.path.join(HERE, "threejs_harness.mjs"), inp, outp], check=True,
                       env=dict(os.environ, THREE_ROOT=three_root), capture_output=True)
        res = {json.loads(l)["id"]: json.loads(l) for l in open(outp, encoding="utf-8")}
        os.remove(inp)
        os.remove(outp)
    crash = ("runtime error", "does not export", "never rendered", "no render", "SyntaxError")
    for r in rows:
        h = res.get(r["i"])
        r["pass"] = bool(h and h["ok"])
        r["runs"] = bool(h) and not any(any(c in e for c in crash) for e in h["errors"])
        r["errors"] = h["errors"] if h else ["no code block in the answer"]
    return rows


def short_label(prompt):
    """A few words for a scene button, taken from the prompt itself."""
    p = re.sub(r"^(Please write me a Three\.js helper function\. What I want: |Three\.js question: I'd like a function that puts |"
               r"For my little Three\.js project I want |I'm making a Three\.js demo page\. Write the entire module: |"
               r"Please write a self-contained Three\.js script with )", "", prompt)
    p = re.sub(r"( into my scene\.?| Can you write the function\?)$", "", p).rstrip(".")
    words = p.split()
    return " ".join(words[:5]) + ("…" if len(words) > 5 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--ids", required=True, help="JSON list: sample i of each log answers spec id ids[i]")
    ap.add_argument("--run", nargs=2, action="append", required=True, metavar=("LABEL", "LOG"),
                    help="e.g. --run 'temp 0.25' a.log --run 'temp 1.0' b.log")
    ap.add_argument("--out", required=True)
    ap.add_argument("--three-root", required=True)
    ap.add_argument("--title", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    specs = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(a.bench, "specs.jsonl"), encoding="utf-8")}
    ids = json.load(open(a.ids))
    prompts = [specs[sid]["prompt"].split("\nAssistant: ")[0][len("User: "):] for sid in ids]

    runs, summary = [], []
    for label, log_path in a.run:
        slug = re.sub(r"[^\w]+", "_", label).strip("_").lower()
        rows = score_run(slug, log_path, specs, ids, a.out, a.three_root)
        summ = dict(run=label, prompts=len(rows), code=sum(bool(r["code"]) for r in rows),
                    runs=sum(r["runs"] for r in rows), passed=sum(r["pass"] for r in rows))
        summary.append(summ)
        runs.append(dict(label=label, summary=summ, scenes=[dict(
            doc=frame_doc(r["code"], r["kind"]) if r["code"] and r["runs"] else None,
            code=r["code"] if r["code"] and not r["runs"] else None,
            verdict="pass" if r["pass"] else ("runs" if r["runs"] else "fail"),
            errors=r["errors"][:3] if not r["pass"] else []) for r in rows]))
        json.dump(dict(model=a.title, run=label, summary=summ, prompts=prompts,
                       rows=[{k: v for k, v in r.items() if k != "code"} for r in rows]),
                  open(os.path.join(a.out, slug, "results.json"), "w", encoding="utf-8"), indent=1)

    data = json.dumps(dict(prompts=prompts, labels=[short_label(p) for p in prompts], runs=runs)).replace("</", "<\\/")
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(a.title)}</title>
<style>
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; height: 100%; overflow: hidden; background: #dde4ec; color: #0f172a;
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }}
#view {{ position: fixed; inset: 0; }}
#view iframe {{ width: 100%; height: 100%; border: 0; display: block; }}
.glass {{ background: rgba(255, 255, 255, .84); backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
  border: 1px solid rgba(15, 23, 42, .08); box-shadow: 0 8px 30px rgba(15, 23, 42, .12); border-radius: 14px; }}
.top {{ position: fixed; top: 14px; left: 14px; right: 14px; display: flex; justify-content: space-between;
  align-items: flex-start; gap: 10px; flex-wrap: wrap; pointer-events: none; }}
.top > * {{ pointer-events: auto; }}
h1 {{ margin: 0; padding: 9px 14px; font-size: 14px; font-weight: 600; max-width: 100%; overflow-wrap: anywhere; }}
.seg {{ display: inline-flex; padding: 4px; gap: 2px; }}
.seg button {{ border: 0; background: none; color: #475569; font: inherit; font-size: 13px; padding: 6px 11px;
  border-radius: 10px; cursor: pointer; white-space: nowrap; }}
.seg button.on {{ background: #0f172a; color: #fff; }}
.seg small {{ opacity: .7; margin-left: 5px; }}
.bar {{ position: fixed; left: 50%; bottom: 14px; transform: translateX(-50%); width: min(720px, calc(100% - 28px));
  padding: 12px 14px; }}
.row {{ display: flex; align-items: center; gap: 10px; }}
.nav {{ border: 0; background: #eef2f7; color: #0f172a; width: 30px; height: 30px; border-radius: 50%;
  font-size: 17px; line-height: 1; cursor: pointer; flex: none; }}
.nav:hover {{ background: #e2e8f0; }}
.dots {{ display: flex; gap: 7px; flex: 1; justify-content: center; flex-wrap: wrap; }}
.dots button {{ width: 13px; height: 13px; border-radius: 50%; border: 0; padding: 0; cursor: pointer;
  outline: 2px solid transparent; outline-offset: 2px; }}
.dots button.on {{ outline-color: #0f172a; }}
.pass {{ background: #10b981; }} .runs {{ background: #f59e0b; }} .fail {{ background: #ef4444; }}
.prompt {{ margin-top: 10px; display: flex; gap: 9px; align-items: baseline; }}
.pill {{ flex: none; color: #fff; font-size: 12px; font-weight: 600; padding: 2px 9px; border-radius: 999px; }}
#prompt {{ font-size: 13px; color: #1e293b; }}
.hint {{ margin-top: 6px; font-size: 12px; color: #64748b; }}
.card {{ position: fixed; inset: 70px 14px 150px; display: flex; flex-direction: column; overflow: hidden;
  background: #fff; }}
.card .why {{ padding: 10px 14px; color: #991b1b; background: #fef2f2; font-size: 13px; }}
.card pre {{ flex: 1; margin: 0; padding: 12px 14px; overflow: auto; color: #334155; font: 12px/1.5 ui-monospace, Consolas, monospace; }}
.card .msg {{ margin: auto; color: #64748b; }}
</style></head><body>
<div id="view"></div>
<div class="top"><h1 class="glass">{html.escape(a.title)}</h1><div class="seg glass" id="runs"></div></div>
<div class="bar glass">
  <div class="row"><button class="nav" id="prev" aria-label="Previous scene">&#8249;</button><div class="dots" id="dots"></div>
  <button class="nav" id="next" aria-label="Next scene">&#8250;</button></div>
  <div class="prompt"><span class="pill" id="verdict"></span><span id="prompt"></span></div>
  <div class="hint" id="hint"></div>
</div>
<script>
const D = {data};
const N = D.labels.length;
let run = D.runs.length - 1, scene = 0; // open on the newest checkpoint
const VERDICT = {{ pass: 'Meets the prompt', runs: 'Runs, misses part of the prompt', fail: 'Does not run' }};
const $ = (id) => document.getElementById(id);
function render() {{
  $('runs').innerHTML = D.runs.map((r, i) =>
    `<button class="${{i === run ? 'on' : ''}}" data-r="${{i}}">${{r.label}}<small>${{r.summary.runs}}/${{r.summary.prompts}} run</small></button>`).join('');
  $('dots').innerHTML = D.runs[run].scenes.map((s, i) =>
    `<button class="${{s.verdict}} ${{i === scene ? 'on' : ''}}" data-s="${{i}}" title="${{D.labels[i]}}" aria-label="${{D.labels[i]}}"></button>`).join('');
  const s = D.runs[run].scenes[scene];
  document.querySelectorAll('.card').forEach((c) => c.remove());
  $('view').innerHTML = '';
  if (s.doc) {{ const f = document.createElement('iframe'); f.srcdoc = s.doc; $('view').appendChild(f); }}
  else {{
    const box = document.createElement('div'); box.className = 'card glass';
    if (s.code) {{
      const why = document.createElement('div'); why.className = 'why';
      why.textContent = "This answer's code doesn't run, so there is no scene: " + s.errors.join('; ');
      const pre = document.createElement('pre'); pre.textContent = s.code;
      box.append(why, pre);
    }} else box.innerHTML = '<div class="msg">The model answered without a code block</div>';
    document.body.appendChild(box);
  }}
  $('verdict').className = 'pill ' + s.verdict;
  $('verdict').textContent = VERDICT[s.verdict];
  $('prompt').textContent = D.prompts[scene];
  $('hint').textContent = `Scene ${{scene + 1}} of ${{N}}` + (s.doc ? ' · drag to orbit, scroll to zoom' : '') + ' · ← → to switch';
}}
function step(d) {{ scene = (scene + d + N) % N; render(); }}
document.addEventListener('click', (e) => {{
  const b = e.target.closest('button'); if (!b) return;
  if (b.id === 'prev') return step(-1);
  if (b.id === 'next') return step(1);
  if (b.dataset.r !== undefined) {{ run = +b.dataset.r; firstWorking(); }}
  if (b.dataset.s !== undefined) scene = +b.dataset.s;
  render();
}});
document.addEventListener('keydown', (e) => {{
  if (e.key === 'ArrowRight') step(1); else if (e.key === 'ArrowLeft') step(-1);
}});
// Open on the first scene whose code runs, so the page never starts without a scene.
function firstWorking() {{ const i = D.runs[run].scenes.findIndex((s) => s.verdict !== 'fail'); if (i >= 0) scene = i; }}
firstWorking();
render();
</script></body></html>"""
    open(os.path.join(a.out, "index.html"), "w", encoding="utf-8", newline="\n").write(page)
    print(json.dumps(summary))


if __name__ == "__main__":
    sys.exit(main())

r"""
threejs_glsl_check.py - compile every GLSL shader pair in a set of Three.js programs in a REAL WebGL context.
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

tools/threejs_harness.mjs runs programs against real three.js but with a stand-in WebGLRenderer, so it
cannot see GLSL compile errors. This script extracts every `vertexShader: \`...\`` / `fragmentShader:
\`...\`` pair, de-duplicates them, and compiles each one through a real three.js WebGLRenderer in headless
Chrome (SwiftShader WebGL), recording any shader or program link error.

  python tools/threejs_glsl_check.py <programs.jsonl> <three_root> [--chrome <chrome.exe>]
  -> prints a JSON summary; exit code 1 if any pair fails.
  As a module: check_pairs(pairs, three_root) -> {pair_index: error or None}
"""

import http.server
import json
import os
import re
import subprocess
import sys
import tempfile
import threading

PAIR_RE = re.compile(r"vertexShader:\s*`(.*?)`,\s*fragmentShader:\s*`(.*?)`", re.S)
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

PAGE = """<!DOCTYPE html><html><head><meta charset=utf-8>
<script type=importmap>{"imports":{"three":"/three/build/three.module.js"}}</script></head><body><script type=module>
import * as THREE from 'three';
const pairs = await (await fetch('/pairs.json')).json();
const renderer = new THREE.WebGLRenderer();
renderer.setSize(32, 32);
let err = null;
renderer.debug.onShaderError = (gl, program, vs, fs) => {
  err = ['VS: ' + (gl.getShaderInfoLog(vs) || ''), 'FS: ' + (gl.getShaderInfoLog(fs) || ''), 'LINK: ' + (gl.getProgramInfoLog(program) || '')].join(' | ');
};
const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
camera.position.set(0, 0, 4);
const out = [];
for (let i = 0; i < pairs.length; i++) {
  err = null;
  const scene = new THREE.Scene();
  const mat = new THREE.ShaderMaterial({ vertexShader: pairs[i][0], fragmentShader: pairs[i][1],
    uniforms: { uTime: { value: 1 }, uColorA: { value: new THREE.Color(1, 0, 0) }, uColorB: { value: new THREE.Color(0, 0, 1) },
                uTop: { value: new THREE.Color(1, 1, 1) }, uBottom: { value: new THREE.Color(0, 0, 0) } } });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1, 4, 4), mat);
  scene.add(mesh);
  try { renderer.render(scene, camera); } catch (e) { err = 'render threw: ' + e.message; }
  if (!err && !renderer.getContext()) err = 'no WebGL context';
  out.push(err);
  mat.dispose(); mesh.geometry.dispose();
}
await fetch('/result', { method: 'POST', body: JSON.stringify({ webgl: !!renderer.getContext(), out }) });
</script></body></html>"""


def check_pairs(pairs, three_root, chrome=CHROME, timeout=600):
    result = {}
    work = tempfile.mkdtemp(prefix="glsl_")
    open(os.path.join(work, "index.html"), "w", encoding="utf-8").write(PAGE)
    open(os.path.join(work, "pairs.json"), "w", encoding="utf-8").write(json.dumps(pairs))
    done = threading.Event()

    class H(http.server.SimpleHTTPRequestHandler):
        def translate_path(self, path):
            p = path.split("?")[0]
            if p.startswith("/three/"):
                return os.path.join(three_root, *p[len("/three/"):].split("/"))
            return os.path.join(work, *p.lstrip("/").split("/"))

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            result.update(json.loads(body))
            self.send_response(200)
            self.end_headers()
            done.set()

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/index.html"
    prof = os.path.join(work, "prof")
    proc = subprocess.Popen([chrome, "--headless=new", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                             f"--user-data-dir={prof}", "--no-first-run", url],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = done.wait(timeout)
    proc.kill()
    srv.shutdown()
    if not ok:
        raise RuntimeError("headless Chrome did not report back (timeout)")
    if not result.get("webgl"):
        raise RuntimeError("headless Chrome has no WebGL context: cannot validate GLSL")
    return {i: e for i, e in enumerate(result["out"])}


def pairs_of(code):
    return [(v.strip(), f.strip()) for v, f in PAIR_RE.findall(code or "")]


def main():
    path, three_root = sys.argv[1], sys.argv[2]
    chrome = sys.argv[sys.argv.index("--chrome") + 1] if "--chrome" in sys.argv else CHROME
    items = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    uniq, owners = {}, {}
    for it in items:
        for p in pairs_of(it.get("code")):
            k = uniq.setdefault(p, len(uniq))
            owners.setdefault(k, []).append(it["id"])
    pairs = [None] * len(uniq)
    for p, k in uniq.items():
        pairs[k] = list(p)
    res = check_pairs(pairs, three_root, chrome) if pairs else {}
    bad = {k: e for k, e in res.items() if e}
    print(json.dumps(dict(programs=len(items), programs_with_shaders=sum(bool(pairs_of(i.get("code"))) for i in items),
                          unique_pairs=len(pairs), failed_pairs=len(bad),
                          failed_programs=sorted({i for k in bad for i in owners[k]}),
                          first_errors=[e[:300] for e in list(bad.values())[:3]]), indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

// threejs_harness.mjs - Execute Three.js programs headlessly and check them against a spec.
// Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)
//
// Usage:  node tools/threejs_harness.mjs <in.jsonl> <out.jsonl>
//   env THREE_ROOT = path to an installed `three` package (node_modules/three)
//
// Each input line: {"id": ..., "kind": "function"|"module", "code": "...", "fn": "createX",
//                   "checks": {...}}
// Each output line: {"id": ..., "ok": bool, "errors": [...], "report": {...}}
//
// The program runs against the REAL three.js library. Only WebGLRenderer is replaced by a
// stand-in (Node has no GPU canvas) that exposes the same method names as the real one and
// throws on anything the real renderer does not have. Browser globals (window, document,
// requestAnimationFrame) are minimal fakes that record event listeners.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const THREE_ROOT = process.env.THREE_ROOT;
if (!THREE_ROOT || !fs.existsSync(path.join(THREE_ROOT, 'build', 'three.module.js'))) {
  console.error('Set THREE_ROOT to an installed three package (node_modules/three)');
  process.exit(2);
}
const threeUrl = pathToFileURL(path.join(THREE_ROOT, 'build', 'three.module.js')).href;
const addonsUrl = pathToFileURL(path.join(THREE_ROOT, 'examples', 'jsm')).href + '/';
const work = fs.mkdtempSync(path.join(os.tmpdir(), 'cosmic_threejs_'));

// ---------------------------------------------------------------- fake browser globals
const L = { window: [], document: [], canvas: [] };
let rafQueue = [];
function makeEl(bucket) {
  const el = {
    style: {}, clientWidth: 800, clientHeight: 600, width: 800, height: 600, children: [],
    addEventListener: (type, fn) => L[bucket].push({ type, fn }),
    removeEventListener: () => {},
    dispatchEvent: () => true,
    getBoundingClientRect: () => ({ left: 0, top: 0, right: 800, bottom: 600, width: 800, height: 600, x: 0, y: 0 }),
    setPointerCapture: () => {}, releasePointerCapture: () => {}, hasPointerCapture: () => false,
    appendChild: (c) => { el.children.push(c); return c; },
    removeChild: () => {}, focus: () => {}, setAttribute: () => {}, getContext: () => null,
    getRootNode: () => globalThis.document,
    get ownerDocument() { return globalThis.document; },
  };
  return el;
}
const resetGlobals = () => {
  L.window = []; L.document = []; L.canvas = []; rafQueue = [];
  const body = makeEl('document');
  globalThis.document = {
    body, documentElement: body,
    createElement: () => makeEl('canvas'), createElementNS: () => makeEl('canvas'),
    getElementById: () => makeEl('document'), querySelector: () => makeEl('document'),
    addEventListener: (type, fn) => L.document.push({ type, fn }), removeEventListener: () => {},
  };
  globalThis.window = {
    innerWidth: 800, innerHeight: 600, devicePixelRatio: 1,
    addEventListener: (type, fn) => L.window.push({ type, fn }), removeEventListener: () => {},
    requestAnimationFrame: (cb) => { rafQueue.push(cb); return rafQueue.length; },
    cancelAnimationFrame: () => {},
  };
  globalThis.requestAnimationFrame = globalThis.window.requestAnimationFrame;
  globalThis.cancelAnimationFrame = () => {};
};
resetGlobals();

// ---------------------------------------------------------------- renderer stand-in
const REAL_RENDERER_METHODS = new Set(('clear clearColor clearDepth clearStencil compile compileAsync ' +
  'copyFramebufferToTexture copyTextureToTexture dispose forceContextLoss forceContextRestore ' +
  'getActiveCubeFace getActiveMipmapLevel getClearAlpha getClearColor getContext getContextAttributes ' +
  'getCurrentViewport getDrawingBufferSize getPixelRatio getRenderTarget getScissor getScissorTest getSize ' +
  'getViewport initRenderTarget initTexture readRenderTargetPixels render renderBufferDirect resetState ' +
  'setAnimationLoop setClearAlpha setClearColor setDrawingBufferSize setEffects setNodesHandler setOpaqueSort ' +
  'setPixelRatio setRenderTarget setRenderTargetFramebuffer setRenderTargetTextures setScissor setScissorTest ' +
  'setSize setTransparentSort setViewport').split(' '));
const REAL_RENDERER_PROPS = new Set(['domElement', 'shadowMap', 'toneMapping', 'toneMappingExposure',
  'outputColorSpace', 'autoClear', 'autoClearColor', 'autoClearDepth', 'autoClearStencil', 'sortObjects',
  'clippingPlanes', 'localClippingEnabled', 'xr', 'info', 'debug', 'capabilities', 'extensions',
  'properties', 'transmissionResolutionScale', 'useLegacyLights']);
fs.writeFileSync(path.join(work, 'fake_renderer.mjs'), `
export class WebGLRenderer {
  constructor(params = {}) {
    const self = {
      domElement: globalThis.__makeCanvas(), shadowMap: { enabled: false, type: 1, autoUpdate: true },
      toneMapping: 0, toneMappingExposure: 1, outputColorSpace: 'srgb', autoClear: true, info: { render: {}, memory: {} },
      capabilities: { maxAnisotropy: 16, isWebGL2: true }, xr: { enabled: false }, sortObjects: true,
      __size: [300, 150], __pr: 1, __loop: null, __renders: 0, __last: null, __params: params,
      setSize(w, h) { self.__size = [w, h]; }, setPixelRatio(r) { self.__pr = r; }, getPixelRatio() { return self.__pr; },
      getSize(v) { return v.set(self.__size[0], self.__size[1]); },
      setAnimationLoop(fn) { self.__loop = fn; },
      render(scene, camera) {
        if (!scene || !scene.isObject3D) throw new Error('renderer.render: first argument is not a Scene/Object3D');
        if (!camera || !camera.isCamera) throw new Error('renderer.render: second argument is not a Camera');
        self.__last = { scene, camera }; self.__renders++;
      },
    };
    globalThis.__renderers.push(self);
    return new Proxy(self, {
      get(t, k) {
        if (k in t || typeof k === 'symbol') return t[k];
        if (globalThis.__realMethods.has(k)) return () => undefined;
        if (globalThis.__realProps.has(k)) return undefined;
        throw new Error('WebGLRenderer has no member "' + String(k) + '"');
      },
      set(t, k, v) { t[k] = v; return true; },
    });
  }
}
`);
globalThis.__makeCanvas = () => makeEl('canvas');
globalThis.__realMethods = REAL_RENDERER_METHODS;
globalThis.__realProps = REAL_RENDERER_PROPS;
globalThis.__renderers = [];
fs.writeFileSync(path.join(work, 'three_shim.mjs'),
  `export * from '${threeUrl}';\nexport { WebGLRenderer } from './fake_renderer.mjs';\n`);
const shimUrl = pathToFileURL(path.join(work, 'three_shim.mjs')).href;
const THREE = await import(shimUrl);

// ---------------------------------------------------------------- helpers
function rewriteImports(code) {
  return code
    .replace(/from\s+['"]three['"]/g, `from '${shimUrl}'`)
    .replace(/from\s+['"]three\/(?:addons|examples\/jsm)\/([^'"]+)['"]/g, (_, p) => `from '${addonsUrl}${p}'`);
}
const LIT = new Set(['MeshStandardMaterial', 'MeshPhysicalMaterial', 'MeshPhongMaterial', 'MeshLambertMaterial', 'MeshToonMaterial']);
const near = (a, b) => [16, 8, 0].every((s) => Math.abs(((a >> s) & 255) - ((b >> s) & 255)) <= 1);
const mats = (o) => (Array.isArray(o.material) ? o.material : o.material ? [o.material] : []);

function snapshot(scene) {
  const s = [];
  scene.traverse((o) => {
    const c = mats(o).map((m) => (m.color ? m.color.getHex() : -1));
    // Shader animation lives in uniforms (uTime...), so numeric uniform values count as scene state.
    for (const m of mats(o)) if (m.uniforms) for (const k of Object.keys(m.uniforms).sort()) { const v = m.uniforms[k].value; if (typeof v === 'number') c.push(v); }
    s.push([o.position.x, o.position.y, o.position.z, o.rotation.x, o.rotation.y, o.rotation.z,
      o.scale.x, o.scale.y, o.scale.z, ...c, ...(o.isInstancedMesh ? Array.from(o.instanceMatrix.array.slice(0, 64)) : []),
      ...(o.isPoints && o.geometry.attributes.position ? [o.geometry.attributes.position.array.reduce((x, y) => x + y, 0)] : [])]);
  });
  return JSON.stringify(s);
}

function isFloor(o) {
  return o.isMesh && (o.geometry?.type === 'PlaneGeometry' || o.geometry?.type === 'CircleGeometry') &&
    Math.abs(Math.abs(o.rotation.x) - Math.PI / 2) < 1e-3;
}

function checkFloor(scene, floorY, errors) {
  scene.updateMatrixWorld(true);
  const box = new THREE.Box3();
  scene.traverse((o) => {
    if (!(o.isMesh || o.isInstancedMesh) || isFloor(o)) return;
    if (mats(o).some((m) => m.side === THREE.BackSide)) return; // sky dome / environment sphere seen from inside
    if (o.isInstancedMesh) {
      const m = new THREE.Matrix4(), b = new THREE.Box3();
      if (!o.geometry.boundingBox) o.geometry.computeBoundingBox();
      for (let i = 0; i < o.count; i++) {
        o.getMatrixAt(i, m);
        b.copy(o.geometry.boundingBox).applyMatrix4(m).applyMatrix4(o.matrixWorld);
        if (b.min.y < floorY - 0.01) { errors.push(`instance ${i} of ${o.name || 'InstancedMesh'} sinks below the floor (min.y=${b.min.y.toFixed(3)})`); return; }
      }
      return;
    }
    box.makeEmpty().expandByObject(o, true); // precise: real vertices, not a rotated AABB
    if (box.min.y < floorY - 0.01) errors.push(`${o.name || o.geometry?.type} clips below the floor y=${floorY} (min.y=${box.min.y.toFixed(3)})`);
  });
}

function finiteCheck(scene, errors) {
  scene.traverse((o) => {
    const v = [o.position.x, o.position.y, o.position.z, o.scale.x, o.scale.y, o.scale.z];
    if (v.some((x) => !Number.isFinite(x))) errors.push(`${o.type} has a non-finite position/scale`);
  });
}

function checkSpec(scene, ck, ctx, errors) {
  const meshes = [];
  scene.traverse((o) => { if (o.isMesh || o.isInstancedMesh) meshes.push(o); });
  const lights = [];
  scene.traverse((o) => { if (o.isLight && o.intensity > 0) lights.push(o); });

  for (const want of ck.meshes || []) {
    let n = 0;
    for (const m of meshes) {
      if (want.geometry && m.geometry?.type !== want.geometry) continue;
      const ms = mats(m);
      if (want.material && !ms.some((x) => x.type === want.material)) continue;
      if (want.color !== undefined && !ms.some((x) => x.color && near(x.color.getHex(), want.color))) continue;
      if (want.emissive !== undefined && !ms.some((x) => x.emissive && near(x.emissive.getHex(), want.emissive))) continue;
      if (want.wireframe && !ms.some((x) => x.wireframe)) continue;
      n += m.isInstancedMesh ? m.count : 1;
    }
    const min = want.min ?? 1;
    if (n < min) errors.push(`expected >= ${min} ${want.geometry || 'mesh'}${want.color !== undefined ? ' color 0x' + want.color.toString(16).padStart(6, '0') : ''}${want.material ? ' ' + want.material : ''}, found ${n}`);
    if (want.max !== undefined && n > want.max) errors.push(`expected <= ${want.max} ${want.geometry || 'mesh'}, found ${n}`);
  }
  if (ck.lit) {
    const litMeshes = meshes.filter((m) => mats(m).some((x) => LIT.has(x.type)));
    if (litMeshes.length && !lights.length) errors.push('lit materials but no light with intensity > 0: the scene renders black');
  }
  for (const want of ck.lights || []) {
    const ok = lights.some((l) => l.type === want.type && (want.color === undefined || near(l.color.getHex(), want.color)));
    if (!ok) errors.push(`expected a ${want.type}${want.color !== undefined ? ' color 0x' + want.color.toString(16).padStart(6, '0') : ''}`);
  }
  if (ck.shadows) {
    if (!meshes.some((m) => m.castShadow)) errors.push('shadows requested but no mesh has castShadow');
    if (ctx.kind === 'module') {
      if (!lights.some((l) => l.castShadow)) errors.push('shadows requested but no light has castShadow');
      const r = ctx.renderer;
      if (!r || !r.shadowMap.enabled) errors.push('shadows requested but renderer.shadowMap.enabled is false');
    }
  }
  if (ck.fog && !scene.fog) errors.push('fog requested but scene.fog is not set');
  if (ck.shader) {
    const sm = meshes.flatMap((m) => mats(m)).filter((x) => x.isShaderMaterial && x.uniforms &&
      (ck.shader.uniforms || []).every((u) => u in x.uniforms));
    if (!sm.length) errors.push(`expected a ShaderMaterial with uniforms ${(ck.shader.uniforms || []).join(', ')}`);
    else {
      for (const [u, hex] of Object.entries(ck.shader.colors || {})) {
        if (!sm.some((x) => x.uniforms[u].value && x.uniforms[u].value.isColor && near(x.uniforms[u].value.getHex(), hex)))
          errors.push(`shader uniform ${u} should be color 0x${hex.toString(16).padStart(6, '0')}`);
      }
      if (!sm.some((x) => /gl_FragColor|out\s+vec4/.test(x.fragmentShader) && /gl_Position/.test(x.vertexShader)))
        errors.push('ShaderMaterial is missing gl_Position or a fragment color output');
    }
  }
  if (ck.tone_mapping && ctx.renderer && ctx.renderer.toneMapping !== THREE[ck.tone_mapping])
    errors.push(`expected renderer.toneMapping = THREE.${ck.tone_mapping}`);
  if (ck.background !== undefined) {
    const bg = scene.background;
    if (!bg || !bg.isColor || !near(bg.getHex(), ck.background)) errors.push('background color mismatch');
  }
  if (ck.points) {
    let n = 0;
    scene.traverse((o) => { if (o.isPoints) n += o.geometry.attributes.position.count; });
    if (n < ck.points) errors.push(`expected a Points cloud with >= ${ck.points} points, found ${n}`);
  }
  if (ck.events) {
    const all = [...L.window, ...L.document, ...L.canvas].map((e) => e.type);
    for (const ev of ck.events) if (!all.includes(ev)) errors.push(`expected a "${ev}" event listener`);
  }
  if (ck.resize) {
    const h = L.window.filter((e) => e.type === 'resize');
    if (!h.length) errors.push('expected a window resize listener');
    else if (ctx.camera && ctx.renderer) {
      globalThis.window.innerWidth = 1000; globalThis.window.innerHeight = 500;
      try { h.forEach((e) => e.fn({})); } catch (e) { errors.push('resize handler threw: ' + e.message); }
      if (Math.abs(ctx.camera.aspect - 2) > 1e-6) errors.push('resize handler does not update camera.aspect');
      if (ctx.renderer.__size[0] !== 1000 || ctx.renderer.__size[1] !== 500) errors.push('resize handler does not resize the renderer');
    }
  }
}

function findCamera(scene, renderer) {
  if (renderer?.__last) return renderer.__last.camera;
  return null;
}

async function runOne(item) {
  const errors = [];
  const report = {};
  resetGlobals();
  globalThis.__renderers = [];
  const file = path.join(work, `p_${String(item.id).replace(/[^\w-]/g, '_')}_${Math.random().toString(36).slice(2)}.mjs`);
  fs.writeFileSync(file, rewriteImports(item.code));
  const ck = item.checks || {};
  let scene = null, camera = null, renderer = null, ret = null;
  try {
    const mod = await import(pathToFileURL(file).href);
    if (item.kind === 'function') {
      let fn = item.fn ? mod[item.fn] : undefined;
      if (typeof fn !== 'function') {
        // Model-written code may pick its own name: accept it only if exactly one function is exported.
        const fns = Object.entries(mod).filter(([, v]) => typeof v === 'function');
        if (fns.length === 1) { fn = fns[0][1]; report.fn_used = fns[0][0]; }
        else throw new Error(`module does not export function ${item.fn || '(any)'} (exports: ${Object.keys(mod).join(', ') || 'none'})`);
      }
      scene = new THREE.Scene();
      camera = new THREE.PerspectiveCamera(60, 800 / 600, 0.1, 200);
      camera.position.set(0, 3, 8);
      renderer = new THREE.WebGLRenderer();
      ret = fn(scene, camera, renderer);
      if (ret && typeof ret.then === 'function') ret = await ret;
    }
    const step = (i) => {
      const t = 0.13 + i * 0.19;
      if (item.kind === 'function') {
        if (ret && typeof ret.update === 'function') ret.update(t, 0.19);
      } else {
        const r = globalThis.__renderers[0];
        if (r && r.__loop) r.__loop(t * 1000);
        else { const q = rafQueue; rafQueue = []; q.forEach((cb) => cb(t * 1000)); }
      }
    };
    step(0);
    if (item.kind === 'module') {
      renderer = globalThis.__renderers[0] || null;
      if (!renderer) throw new Error('module never creates a WebGLRenderer');
      if (!renderer.__last) throw new Error('module never calls renderer.render(scene, camera) in its loop');
      scene = renderer.__last.scene;
      camera = findCamera(scene, renderer);
      if (!renderer.domElement || !globalThis.document.body.children.includes(renderer.domElement)) {
        errors.push('renderer.domElement is never appended to the page');
      }
    }
    const before = snapshot(scene);
    for (let i = 1; i <= 40; i++) {
      step(i);
      if (ck.floor !== undefined && ck.floor !== null) checkFloor(scene, ck.floor, errors);
    }
    const after = snapshot(scene);
    if (ck.animated && before === after) errors.push('animation requested but nothing changes between frames');
    if (ck.static && before !== after) errors.push('scene was supposed to be static but changes');
    if (ck.floor !== undefined && ck.floor !== null) checkFloor(scene, ck.floor, errors);
    finiteCheck(scene, errors);
    checkSpec(scene, ck, { kind: item.kind, camera, renderer }, errors);
    let nMesh = 0, nLight = 0;
    scene.traverse((o) => { if (o.isMesh) nMesh++; if (o.isLight) nLight++; });
    report.meshes = nMesh; report.lights = nLight;
  } catch (e) {
    errors.push('runtime error: ' + (e && e.message ? e.message : String(e)));
  } finally {
    try { fs.unlinkSync(file); } catch {}
  }
  const uniq = [...new Set(errors)];
  return { id: item.id, ok: uniq.length === 0, errors: uniq.slice(0, 6), report };
}

const [inPath, outPath] = process.argv.slice(2);
const lines = fs.readFileSync(inPath, 'utf8').split('\n').filter((l) => l.trim());
const out = fs.createWriteStream(outPath);
let ok = 0;
for (const line of lines) {
  const res = await runOne(JSON.parse(line));
  if (res.ok) ok++;
  out.write(JSON.stringify(res) + '\n');
}
out.end();
fs.rmSync(work, { recursive: true, force: true });
console.error(`harness: ${ok}/${lines.length} programs passed`);

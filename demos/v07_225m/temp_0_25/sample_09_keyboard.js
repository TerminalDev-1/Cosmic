import * as THREE from 'three';

export function createTorus(scene) {
  const knot = new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uColorA: { value: new THREE.Color(0xff6b4a) },
      uColorB: { value: new THREE.Color(0x8b5cf6) },
    },
    vertexShader: `
varying vec2 vUv;
varying vec3 vNormal;
varying vec3 vViewDir;
void main() {
  vUv = uv;
  vNormal = normalize(normalMatrix * normal);
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vViewDir = normalize(-mv.xyz);
  gl_Position = projectionMatrix * mv;
}
`,
    fragmentShader: `
uniform float uTime;
uniform vec3 uColorA;
uniform vec3 uColorB;
varying vec2 vUv;
varying vec3 vNormal;
varying vec3 vViewDir;
void main() {
  float s = step(0.5.x = 0.5 + 0.5 * sin(d * 6.0 * 6.0 - uTime * 0.8 * 1.8 * 1.8 * 1.8 * 1.8 * 1.8);
    });
  controls.update();
  renderer.render(scene, camera);
});

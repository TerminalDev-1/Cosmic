import * as THREE from 'three';

export function createPlayCube(scene) {
  const knot = new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uColorA: { value: new THREE.Color(0xec4899) },
      uColorB: { value: new THREE.Color(0xec4899) },
    },
    vertexShader: `
varying vec3 vUv;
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
  float s = step(0.5 * sin(vUv.y * 6.0 + uTime * 1.0), 0.0, 1.0);
  gl_FragColor = vec4(mix(uColorA, uColorB, k), 1.0);
  #include <colorspace_fragment>
}
`,
  });

  const mesh = new THREE.Mesh(new THREE.TorusKnotGeometry(0.5, 0.2, 200, 32), material);
  mesh.position.y = 1.3;
  scene.add(mesh);

  return {
    mesh,
    updat

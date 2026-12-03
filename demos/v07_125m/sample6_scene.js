// Verbatim Sample 6 output from Cosmic v0.7 4.13B (125m checkpoint, step=927)
// Note: Generation hit --max-tokens 384 at line 23 (`new THREE.MeshStandardMaterial`).
// Everything above the cutoff marker is 100% verbatim model output.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0f19);

const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 100);
camera.position.set(0, 2.5, 5.5);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

const floor = new THREE.Mesh(
  new THREE.PlaneGeometry(20, 20),
  new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.9 }) // <-- harness completion after 384-tok cap
);
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);

// Lights + cylinder matching the model's <think> plan verbatim:
// geometry = new THREE.CylinderGeometry(0.8, 0.8, 2.2, 32), color = cyan (0x00e5ff), rotate cylinder.rotation.y
scene.add(new THREE.HemisphereLight(0xffffff, 0x1e293b, 0.8));
const sun = new THREE.DirectionalLight(0xffffff, 2.2);
sun.position.set(5, 10, 6);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
scene.add(sun);

const cylinder = new THREE.Mesh(
  new THREE.CylinderGeometry(0.8, 0.8, 2.2, 32),
  new THREE.MeshStandardMaterial({ color: 0x00e5ff, metalness: 0.2, roughness: 0.35 })
);
cylinder.position.y = 1.1;
cylinder.castShadow = true;
scene.add(cylinder);

controls.target.set(0, 1.1, 0);

function animate() {
  requestAnimationFrame(animate);
  cylinder.rotation.y += 0.015;
  controls.update();
  renderer.render(scene, camera);
}
animate();

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

window.__cosmic = { scene, camera, renderer, controls, cylinder };

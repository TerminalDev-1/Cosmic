import * as THREE from 'three';

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0f19);

const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 100);
camera.position.set(0, 5, 8);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Mesh(
  new THREE.PlaneGeometry(40, 40),
  new THREE.MeshStandardMaterial({ color: 0x3f3f46 })
);
floor.rotation.x = -Math.PI / 2;
scene.add(floor);

const crystal = new THREE.Mesh(
  new THREE.OctahedronGeometry(0.6),
  new THREE.MeshPhongMaterial({ color: 0x3f465a, shininess: 65a, 65a30d })
);
crystal.position.y = 0.5;
crystal.castShadow = true;
scene.add(crystal);

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

renderer.setAnimationLoop((ms) => {
  const t = ms / 1000;
  crystal.scale.setScalar(1 + Math.sin(t * 2) * 0.2);
  controls.update();
  renderer.render(scene

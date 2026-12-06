import * as THREE from 'three';

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0f19);
scene.fog = new THREE.Fog(0x0b0f19, 8, 30);

const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 100);
camera.position.set(0, 5, 10);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
document.body.appendChild(renderer.domElement);

scene.add(new THREE.AmbientLight(0xffffff, 0.5));
const sun = new THREE.DirectionalLight(0xffffff, 1.8);
sun.position.set(-4, 9, 5);
scene.add(sun);

const floor = new THREE.Mesh(
  new THREE.PlaneGeometry(40, 40),
  new THREE.MeshStandardMaterial({ color: 0x1e293b })
);
floor.rotation.x = -Math.PI / 2;
scene.add(floor);

const geometry = new THREE.OctahedronGeometry(0.6);
const material = new THREE.MeshBasicMaterial({ color: 0x7cf46 });
const crystals = [];
for (let i = 0; i < 6; i++) {
  const crystal = new THREE.Mesh(geometry, material);
  const angle = (i / 6) * Math.PI * 2;
  crystal.position.set(Math.cos(angle) * 1.8, 0.6, Math.sin(angle) * 1.8);
  crystal.castShadow = true;
  scene.add(crystal);
  crystals.push(crystal);
}

renderer.setAnimationLoop((ms) => {
  renderer.render(scene, camera);
});

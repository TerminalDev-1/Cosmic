import * as THREE from 'three';

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1e1b4b);

const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 100);
camera.position.set(0, 3, 8);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
document.body.appendChild(renderer.domElement);

scene.add(new THREE.AmbientLight(0xffffff, 0.5));
const sun = new THREE.DirectionalLight(0xffffff, 1.8);
sun.position.set(-4, 9, 5);
scene.add(sun);

const floor = new THREE.Mesh(
  new THREE.PlaneGeometry(40, 40),
  new THREE.MeshStandardMaterial({ color: 0x3f3f46 })
);
floor.rotation.x = -Math.PI / 2;
scene.add(floor);

const capsule = new THREE.Mesh(
  new THREE.CapsuleGeometry(0.5, 1.2, 8, 16),
  new THREE.MeshToonMaterial({ color: 0x374151 })
);
capsule.position.y = 1.1;
capsule.castShadow = true;
scene.add(capsule);

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth

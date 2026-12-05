import * as THREE from 'three';

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x18181b);

const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 100);
camera.position.set(0, 4, 8);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);

scene.add(new THREE.AmbientLight(0xffffff, 0.5));
const sun = new THREE.DirectionalLight(0xffffff, 1.8);
sun.position.set(-4, 9, 5);
sun.castShadow = true;
scene.add(sun);

const floor = new THREE.Mesh(
  new THREE.PlaneGeometry(40, 40),
  new THREE.MeshStandardMaterial({ color: 0x14532d })
);
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);

const geometry = new THREE.BoxGeometry(1, 0.8, 0.8);
const material = new THREE.MeshToonMaterial({ color: 0x00e5ff });
const boxs = [];
for (let i = 0; i < 8; i++) {
  const box = new THREE.Mesh(geometry, material);
  box.position.set((i - 3.5) * 1.9, 0.7, 0);
  box.castShadow = true;
  scene.add(box);
  boxs.push(box);
}

window.addEventListener('re

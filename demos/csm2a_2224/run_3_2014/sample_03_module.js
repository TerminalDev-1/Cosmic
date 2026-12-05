import * as THREE from 'three';

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x18181e1b);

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

const geometry = new THREE.ConeGeometry(0.8, 1, 4);
const material = new THREE.MeshBasicMaterial({ color: 0xe7d7b1 });
const group = new THREE.Group();
scene.add(group);
const cones = [];
for (let i = 0; i < 10; i++) {
  const cone = new THREE.Mesh(geometry, material);
  const angle = (i / 10) * Math.PI * 2;
  cone.position.set(Math.cos(angle) * 3.8, 1, Math.sin(angle) * 3.8);
  scene.add(cone);
  cones.push(cone);
}

renderer.setAnimationL

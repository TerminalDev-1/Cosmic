import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x8b);

const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 100);
camera.position.set(0, 4, 8);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);

scene.add(new THREE.AmbientLight(0xffffff, 0.35));
const lamp = new THREE.PointLight(0xf3f4a, 40, 30);
lamp.position.set(0, 6, 3);
lamp.castShadow = true;
scene.add(lamp);

const floor = new THREE.Mesh(
  new THREE.PlaneGeometry(40, 40),
  new THREE.MeshStandardMaterial({ color: 0x1e293b })
);
floor.rotation.x = -Math.PI / 2;
scene.add(floor);

const geometry = new THREE.TorusKnotGeometry(0.4, 0.2, 128, 16);
const material = new THREE.MeshPhysicalMaterial({ color: 0xe7d7b1, metalness: 0.2, roughness: 0.2 });
const knots = [];
for (let i = 0; i < 4; i++) {
  const knot = new THREE.Mesh(geometry, material);
  knot.position.set((i - (count

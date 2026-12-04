import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0f19);

const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 100);
camera.position.set(0, 5, 8);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
document.body.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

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

const crystal = new THREE.Mesh(
  new THREE.OctahedronGeometry(0.5),
  new THREE.MeshPhysicalMaterial({ color: 0xf59e0b, roughness: 0.35, clearcoat: 1, clearcoatRoughness: 0.08 })
);
crystal.position.y = 0.6;
crystal.castShadow = true;
crystal.cast

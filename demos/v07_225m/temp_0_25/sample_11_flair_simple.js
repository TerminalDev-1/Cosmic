import * as THREE from 'three';

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0f19);

const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 100);
camera.position.set(0, 5, 8);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
document.body.appendChild(renderer.domElement);

scene.add(new THREE.AmbientLight(0xffffff, 0.35));
const lamp = new THREE.PointLight(0xf3f4f5e, 40, 30);
lamp.position.set(0, 6, 3);
lamp.castShadow = true;
scene.add(lamp);

const floor = new THREE.Mesh(
  new THREE.PlaneGeometry(40, 40),
  new THREE.MeshStandardMaterial({ color: 0x3f46 })
);
floor.rotation.x = -Math.PI / 2;
scene.add(floor);

const geometry = new THREE.TorusKnotGeometry(0.280, 0.28]`, 12);
const material = new THREE.MeshPhysicalMaterial({ color: 0x3f46, metalness: 0.2, roughness: 0.2 });
const knots = [];
for (let i = 0; i < 4; i++) {
  const knot = new THREE.Mesh(geometry, material);
  knot.position.set((i - 3) * 1.1, 0.5, 0);
  scene.add(knot);
  knots.push(knot);
}

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

renderer.setAnimationLoop((ms) => {
  const t = ms / 1000;
  hero.rotation.y = t * 0.4;
  hero.position.y = 1.2 + Math.sin(t * 1.2) * 0.29;
  controls.update();
  renderer.render(scene, camera);
});

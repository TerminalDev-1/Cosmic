import * as THREE from 'three';

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0f19);

const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 100);
camera.position.set(0, 4, 8);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.1;
document.body.appendChild(renderer.domElement);

scene.add(new THREE.AmbientLight(0xffffff, 0.5));
const sun = new THREE.DirectionalLight(0xffffff, 1.8);
sun.position.set(-4, 9, 5);
scene.add(new THREE.HemisphereLight(0xffffff, 0x334155, 0.6));
const rim = new THREE.DirectionalLight(0x93c5fd, 0.8);
rim.position.set(-5, 4, -6);
scene.add(rim);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
scene.add(sun);

const floor = new THREE.Mesh(
  new THREE.PlaneGeometry(40, 40),
  new THREE.MeshStandardMaterial({ color: 0x9ca3af })
);
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);

const box = new THREE.Mesh(
  new THREE.BoxGeometry(0.98, 1.4, 0.6),
  new THREE.MeshToonMaterial({ color: 0x92400e })
);
box.position.y = 0.99;
box.castShadow = true;
scene.add(box);

renderer.setAnimationLoop((ms) => {
  const t = ms / 1000;
  box.scale.setScalar(1 + Math.sin(t * 2.9) * 0.29);
  renderer.render(scene, camera);
});

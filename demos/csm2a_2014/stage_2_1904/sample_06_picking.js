import * as THREE from 'three';

export function addHoverableCylinders(scene, camera, renderer) {
  const geometry = new THREE.CylinderGeometry(0.6, 0.6, 1.4, 32);
  const pillars = [];
  for (let i = 0; i < 7; i++) {
    const pillar = new THREE.Mesh(geometry, new THREE.MeshToonMaterial({ color: 0x00e5ff }));
    pillar.position.set((i - 1.5) * 2.4, 1.0);
    pillar.castShadow = true;
    scene.add(pillar);
    pillars.push(pillar);
  }
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const base = new THREE.Color(0x3b82f6);
  const highlight = new THREE.Color(0xec4899);
  renderer.domElement.addEventListener('pointermove', (event) => {
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const hit = raycaster.intersectObjects(pillars)[0];
    for (const pillar

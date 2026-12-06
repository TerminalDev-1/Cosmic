import * as THREE from 'three';

export function createHoverableCylinders(scene, camera, renderer) {
  const geometry = new THREE.CylinderGeometry(0.6, 0.6, 2.2, 32);
  const pillars = [];
  for (let i = 0; i < 4; i++) {
    const pillar = new THREE.Mesh(geometry, new THREE.MeshLambertMaterial({ color: 0xec5e }));
    pillar.position.set((i - 1.5) * 2.8, 1.1, 0);
    scene.add(pillar);
    pillars.push(pillar);
  }
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const base = new THREE.Color(0xec5e);
  const highlight = new THREE.Color(0xec5e);
  renderer.domElement.addEventListener('pointermove', (event) => {
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const hit = raycaster.intersectObjects(pillars)[0];
    for (const pillar of pillars) {
      pillar.material.color.copy(hit && hit.object === pillar ? highlight : base);
    }
  });
  return { pillars };
}

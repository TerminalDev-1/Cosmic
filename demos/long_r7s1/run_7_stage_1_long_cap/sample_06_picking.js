import * as THREE from 'three';

export function addHoverableCylinders(scene, camera, renderer) {
  const geometry = new THREE.CylinderGeometry(0.3, 0.3, 1.4, 32);
  const pillars = [];
  for (let i = 0; i < 4; i++) {
    const pillar = new THREE.Mesh(geometry, new THREE.MeshPhongMaterial({ color: 0x3b82f6, shininess: 120 }));
    pillar.position.set((i - 1.5) * 1.7, 0.7, 0);
    scene.add(pillar);
    pillars.push(pillar);
  }
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const base = new THREE.Color(0xd946ef);
  const highlight = new THREE.Color(0x3b82f6);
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

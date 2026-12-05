import * as THREE from 'three';

export function buildCylinders(scene) {
  const geometry = new THREE.CylinderGeometry(0.5, 0.5, 1.4, 32);
  const material = new THREE.MeshStandardMaterial({ color: 0x14b8a6, roughness: 0.15, metalness: 1 });
  const pillars = [];
  for (let i = 0; i < 8; i++) {
    const pillar = new THREE.Mesh(geometry, material);
    pillar.position.set((i - 3.5) * 1.7, 0.7, 0);
    pillar.castShadow = true;
    scene.add(pillar);
    pillars.push(pillar);
  }
  return { pillars };
}

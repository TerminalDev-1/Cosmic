import * as THREE from 'three';

export function spawnCylinders(scene) {
  const geometry = new THREE.CylinderGeometry(0.4, 0.4, 1.8, 32);
  const material = new THREE.MeshStandardMaterial({ color: 0xef4444, roughness: 0.25, metalness: 0.15 });
  const pillars = [];
  for (let i = 0; i < 6; i++) {
    const pillar = new THREE.Mesh(geometry, material);
    pillar.position.y = 0.4 + i * 1.8;
    pillar.castShadow = true;
    scene.add(pillar);
    pillars.push(pillar);
  }
  return { pillars };
}

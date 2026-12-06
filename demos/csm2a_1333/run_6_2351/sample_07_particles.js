import * as THREE from 'three';

export function createCylinder(scene) {
  const pillar = new THREE.Mesh(
    new THREE.CylinderGeometry(0.4, 0.4, 1.4, 32),
    new THREE.MeshStandardMaterial({ color: 0xef4444, roughness: 0.35, metalness: 0.15 })
  );
  pillar.position.y = 0.7;
  pillar.castShadow = true;
  scene.add(pillar);

  return {
    pillar,
    update(t) {
      pillar.material.color.setHSL((t * 0.12) % 1, 0.75, 0.55);
    },
  };
}

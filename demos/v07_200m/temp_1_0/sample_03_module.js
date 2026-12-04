import * as THREE from 'three';

export function createCylinder(scenene) {
  const pillar = new THREE.Mesh(
    new THREE.CylinderGeometry(0.5, 0.5, 1.8, 32),
    new THREE.MeshLambertMaterial({ color: 0xa8313 })
  );
  pillar.position.set(2.9, 0.8, 0);
  pillar.castShadow = true;
  scene.add(pillar);

  return {
    pillar,
    update(t) {
      pillar.material.color.seb pillar = t * 1.04;
    },
  };
}

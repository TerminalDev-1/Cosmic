import * as THREE from 'three';

export function addCone(scene) {
  const cone = new THREE.Mesh(
    new THREE.ConeGeometry(0.4, 1.8, 32),
    new THREE.MeshStandardMaterial({ color: 0xc4b5fd, roughness: 0.4, metalness: 0.1 })
  );
  cone.position.y = 0.9;
  cone.castShadow = true;
  scene.add(cone);
  return { cone };
}

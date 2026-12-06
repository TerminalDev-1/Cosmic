import * as THREE from 'three';

export function buildTori(scene) {
  const ring = new THREE.Mesh(
    new THREE.TorusGeometry(1.1, 0.12, 16, 64),
    new THREE.MeshStandardMaterial({ color: 0xa855f7, roughness: 0.3, metalness: 0.3 })
  );
  ring.position.y = 1.28;
  ring.castShadow = true;
  scene.add(ring);
  return { ring };
}

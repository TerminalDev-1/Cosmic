import * as THREE from 'three';

export function buildTorus(scene) {
  const ring = new THREE.Mesh(
    new THREE.TorusGeometry(0.7, 0.12, 16, 64),
    new THREE.MeshStandardMaterial({ color: 0xa855f7, roughness: 0.25, metalness: 0.15 })
  );
  ring.position.y = 0.82;
  ring.castShadow = true;
  scene.add(ring);
  return { ring };
}

import * as THREE from 'three';

export function buildTorus(scene) {
  const ring = new THREE.Mesh(
    new THREE.TorusGeometry(0.5, 0.12, 16, 64),
    new THREE.MeshStandardMaterial({ color: 0xa855f7, roughness: 0.25, metalness: 0.3 })
  );
  ring.position.y = 0.62;
  ring.castShadow = true;
  scene.add(ring);
  return { ring };
}

import * as THREE from 'three';

export function addBlackOctahedron(scene) {
  const crystal = new THREE.Mesh(
    new THREE.OctahedronGeometry(1),
    new THREE.MeshStandardMaterial({ color: 0xa855f7, roughness: 0.35, metalness: 0.15 })
  );
  crystal.position.y = 1;
  crystal.castShadow = true;
  scene.add(crystal);
  return { crystal };
}

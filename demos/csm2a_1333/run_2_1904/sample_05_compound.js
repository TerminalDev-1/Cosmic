import * as THREE from 'three';

export function buildTree(scene) {
  const group = new THREE.Group();
  const trunk = new THREE.Mesh(
    new THREE.CylinderGeometry(0.2, 0.2, 1.5, 16),
    new THREE.MeshStandardMaterial({ color: 0x92400e })
  );
  trunk.position.y = 0.75;
  group.add(trunk);
  const leaves = new THREE.Mesh(
    new THREE.ConeGeometry(0.9, 1.7, 24),
    new THREE.MeshStandardMaterial({ color: 0x16a34a })
  );
  leaves.position.y = 2.3;
  group.add(leaves);
  group.position.set(-2.3, 0, -0.7);
  scene.add(group);
  return { group };
}

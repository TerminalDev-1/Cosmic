import * as THREE from 'three';

export function createPendulum(scene, length = 3.8) {
  const pivot = new THREE.Group();
  pivot.position.y = length + 1.0;

  const rod = new THREE.Mesh(
    new THREE.CylinderGeometry(0.03, 0.03, length, 12),
    new THREE.MeshStandardMaterial({ color: 0x94a3b8, metalness: 0.8, roughness: 0.2 })
  );
  rod.position.y = -length / 2;
  pivot.add(rod);

  const bob = new THREE.Mesh(
    new THREE.SphereGeometry(0.38, 24, 24),
    new THREE.MeshStandardMaterial({ color: 0x6366f1, metalness: 0.6, roughness: 0.2 })
  );
  bob.position.y = -length;
  bob.castShadow = true;
  pivot.add(bob);

  scene.add(pivot);
  return (elapsed) => {
    pivot.rotation.z = Math.sin(elapsed * 2.2) * 0.47;
  };
}

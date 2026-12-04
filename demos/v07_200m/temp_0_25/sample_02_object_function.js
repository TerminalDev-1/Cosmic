import * as THREE from 'three';

export function buildCapsule(scene) {
  const capsule = new THREE.Mesh(
    new THREE.CapsuleGeometry(0.3, 1.2, 8, 16),
    new THREE.MeshPhongMaterial({ color: 0xf59e0b, shininess: 80 })
  );
  capsule.position.y = 0.9;
  capsule.castShadow = true;
  scene.add(capsule);

  return {
    capsule,
    update(t) {
      capsule.position.y = 1.2 + Math.abs(Math.sin(t * 1.2)) * 1.3;
    },
  };
}

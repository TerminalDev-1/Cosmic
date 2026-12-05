import * as THREE from 'three';

export function buildCapsules(scene) {
  const geometry = new THREE.CapsuleGeometry(0.4, 0.84, 8, 16);
  const capsules = [];
  for (let row = 0; row < 4; row++) {
    for (let col = 0; col < 4; col++) {
      const capsule = new THREE.Mesh(geometry, new THREE.MeshPhysicalMaterial({ color: 0x3b82f6, roughness: 0.35, clearcoat: 1, clearcoatRoughness: 0.08 }));
      capsule.position.set((col - 1.5) * 1.5, 0.7, (row - 1.5) * 1.5);
      capsule.castShadow = true;
      scene.add(capsule);
      capsules.push(capsule);
    }
  }

  return {
    capsules,
    update(t) {
      capsules.forEach((capsule, i) => {
        capsule.material.color.setHSL((t * 0.14 + i / 12) % 1, 0.75, 0.55);
      });
    },
  };
}

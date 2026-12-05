import * as THREE from 'three';

export function addCapsules(scene) {
  const geometry = new THREE.CapsuleGeometry(0.4, 0.8, 8, 16);
  const material = new THREE.MeshStandardMaterial({ color: 0x22c55e, roughness: 0.3, metalness: 1 });
  const capsules = [];
  for (let i = 0; i < 8; i++) {
    const capsule = new THREE.Mesh(geometry, material);
    capsule.position.set((i - 3.5) * 1.8, 0.8, 0);
    capsule.castShadow = true;
    scene.add(capsule);
    capsules.push(capsule);
  }

  return {
    capsules,
    update(t) {
      capsules.forEach((capsule, i) => {
        capsule.position.y = 0.8 + Math.abs(Math.sin(t * 2.1 + i * 0.5)) * 1.7;
      });
    },
  };
}

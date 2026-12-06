import * as THREE from 'three';

export function setupCoralOctahedrons(scene) {
  const geometry = new THREE.OctahedronGeometry(1);
  const material = new THREE.MeshStandardMaterial({ color: 0xef4444, roughness: 0.3, metalness: 0.6 });
  const crystals = [];
  for (let i = 0; i < 8; i++) {
    const crystal = new THREE.Mesh(geometry, material);
    crystal.position.set((i - 3.5) * 2.2, 1, 0);
    crystal.castShadow = true;
    scene.add(crystal);
    crystals.push(crystal);
  }

  return {
    crystals,
    update(t) {
      crystals.forEach((crystal, i) => {
        crystal.position.y = 1 + Math.abs(Math.sin(t * 1.3 + i * 0.5)) * 1.3;
      });
    },
  };
}

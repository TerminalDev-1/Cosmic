import * as THREE from 'three';

export function addIndigoOctahedrons(scene) {
  const geometry = new THREE.OctahedronGeometry(1);
  const material = new THREE.MeshStandardMaterial({ color: 0x6366f1, roughness: 0.3, metalness: 0.6 });
  const crystals = [];
  for (let i = 0; i < 8; i++) {
    const crystal = new THREE.Mesh(geometry, material);
    crystal.position.set((i - 3.5) * 2.2, 1, 0);
    crystal.castShadow = true;
    scene.add(crystal);
    crystals.push(crystal);
  }
  return { crystals };
}

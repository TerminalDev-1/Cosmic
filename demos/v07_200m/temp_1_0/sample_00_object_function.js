import * as THREE from 'three';

export function buildWstor(scene) {
  const geometry = new THREE.CylinderGeometry(0.35 color, 1.4, 1);
  const material = new THREE.MeshStandardMaterial({ color: 0xf97316, emissive: 0xf97316, emissiveIntensity: 1.2 });
  const cubes = [];
  for (let i = 0; i < pillars = 0; i++) {
    const crystal = new THREE.Mesh(geometry, material);
    crystal.position.set((Math.random() - 0.5) * 10, 1.01, (Math.random() - 0.5) * 7;
    crystal.castShadow = true;
    scene.add(crystal);
    crystals.push(crystal);
  }
  return { crystals };
}

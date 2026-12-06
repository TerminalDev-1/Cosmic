import * as THREE from 'three';

export function buildCones(scene) {
  const geometry = new THREE.ConeGeometry(0.56, 1.26, 32);
  const material = new THREE.MeshStandardMaterial({ color: 0xc4b5fd, roughness: 0.6, metalness: 0.1 });
  const cones = [];
  for (let i = 0; i < 3; i++) {
    const cone = new THREE.Mesh(geometry, material);
    cone.position.set((i - 1) * 2.3, 0.9, 0);
    cone.castShadow = true;
    scene.add(cone);
    cones.push(cone);
  }
  return { cones };
}

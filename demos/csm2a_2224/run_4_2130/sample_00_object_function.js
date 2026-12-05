import * as THREE from 'three';

export function setupTori(scene) {
  const geometry = new THREE.TorusGeometry(0.7, 0.12, 16, 64);
  const material = new THREE.MeshStandardMaterial({ color: 0x6366f1, roughness: 0.2, metalness: 1 });
  const rings = [];
  for (let i = 0; i < 8; i++) {
    const ring = new THREE.Mesh(geometry, material);
    ring.position.set((i - 3.5) * 1.9, 0.82, 0);
    ring.castShadow = true;
    scene.add(ring);
    rings.push(ring);
  }
  return { rings };
}

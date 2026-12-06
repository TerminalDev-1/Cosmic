import * as THREE from 'three';

export function createTurquoiseTori(scene) {
  const geometry = new THREE.TorusGeometry(0.9, 0.25, 16, 64);
  const material = new THREE.MeshStandardMaterial({ color: 0x6366f1, roughness: 0.25, metalness: 0.6 });
  const rings = [];
  for (let i = 0; i < 8; i++) {
    const ring = new THREE.Mesh(geometry, material);
    ring.position.set((i - 3.5) * 2.8, 1.15, 0);
    ring.castShadow = true;
    scene.add(ring);
    rings.push(ring);
  }
  return { rings };
}

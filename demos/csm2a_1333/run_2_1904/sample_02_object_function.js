import * as THREE from 'three';

export function setupDodecahedrons(scene) {
  const geometry = new THREE.DodecahedronGeometry(0.6);
  const material = new THREE.MeshPhysicalMaterial({ color: 0xc4b5fd, roughness: 0.35, clearcoat: 1, clearcoatRoughness: 0.08 });
  const dodecas = [];
  for (let i = 0; i < 5; i++) {
    const dodeca = new THREE.Mesh(geometry, material);
    const angle = (i / 5) * Math.PI * 2;
    dodeca.position.set(Math.cos(angle) * 1.8, 0.6, Math.sin(angle) * 1.8);
    dodeca.castShadow = true;
    scene.add(dodeca);
    dodecas.push(dodeca);
  }
  return { dodecas };
}

import * as THREE from 'three';

export function addDodecahedrons(scene) {
  const geometry = new THREE.DodecahedronGeometry(0.5);
  const material = new THREE.MeshPhysicalMaterial({ color: 0x84cc16, roughness: 0.05, transmission: 1, thickness: 0.6 });
  const dodecas = [];
  for (let i = 0; i < 5; i++) {
    const dodeca = new THREE.Mesh(geometry, material);
    const angle = (i / 5) * Math.PI * 2;
    dodeca.position.set(Math.cos(angle) * 1.8, 0.5, Math.sin(angle) * 1.8);
    scene.add(dodeca);
    dodecas.push(dodeca);
  }
  return { dodecas };
}

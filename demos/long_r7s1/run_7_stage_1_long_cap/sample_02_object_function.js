import * as THREE from 'three';

export function setupBlueDodecahedrons(scene) {
  const geometry = new THREE.DodecahedronGeometry(0.6);
  const material = new THREE.MeshBasicMaterial({ color: 0x3b82f6 });
  const dodecas = [];
  for (let i = 0; i < 10; i++) {
    const dodeca = new THREE.Mesh(geometry, material);
    const angle = (i / 10) * Math.PI * 2;
    dodeca.position.set(Math.cos(angle) * 2.3, 0.6, Math.sin(angle) * 2.3);
    dodeca.castShadow = true;
    scene.add(dodeca);
    dodecas.push(dodeca);
  }

  return {
    dodecas,
    update(t) {
      dodecas.forEach((dodeca, i) => {
        dodeca.position.y = 0.6 + Math.abs(Math.sin(t * 2.9 + i * 0.5)) * 1.1;
      });
    },
  };
}

import * as THREE from 'three';

export function buildDodecahedrons(scene) {
  const geometry = new THREE.DodecahedronGeometry(0.6);
  const material = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
  const dodecas = [];
  for (let i = 0; i < 10; i++) {
    const dodeca = new THREE.Mesh(geometry, material);
    const angle = (i / 10) * Math.PI * 2;
    dodeca.position.set(Math.cos(angle) * 1.8, 0.6, Math.sin(angle) * 1.8);
    scene.add(dodeca);
    dodecas.push(dodeca);
  }

  return {
    dodecas,
    update(t) {
      dodecas.forEach((dodeca, i) => {
        dodeca.position.y = 0.6 + Math.abs(Math.sin(t * 1.3 + i * 0.5)) * 1.3;
      });
    },
  };
}

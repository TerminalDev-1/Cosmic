import * as THREE from 'three';

export function setupSilverDodecahedrons(scene) {
  const geometry = new THREE.DodecahedronGeometry(0.5);
  const material = new THREE.MeshPhongMaterial({ color: 0x3b82f6, shininess: 150 });
  const dodecas = [];
  for (let i = 0; i < 10; i++) {
    const dodeca = new THREE.Mesh(geometry, material);
    const angle = (i / 10) * Math.PI * 2;
    dodeca.position.set(Math.cos(angle) * 1.9, 0.5, Math.sin(angle) * 1.9);
    dodeca.castShadow = true;
    scene.add(dodeca);
    dodecas.push(dodeca);
  }

  return {
    dodecas,
    update(t) {
      dodecas.forEach((dodeca, i) => {
        dodeca.position.y = 0.5 + Math.abs(Math.sin(t * 2.1 + i * 0.5)) * 1.1;
      });
    },
  };
}

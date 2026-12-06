import * as THREE from 'three';

export function buildBrownBoxes(scene) {
  const geometry = new THREE.BoxGeometry(0.7, 0.7, 0.7);
  const boxs = [];
  for (let row = 0; row < 4; row++) {
    for (let col = 0; col < 3; col++) {
      const box = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ color: 0x1e3a8a }));
      box.position.set((col - 1) * 1.8, 0.7, (row - 1.5) * 1.8);
      box.castShadow = true;
      scene.add(box);
      boxs.push(box);
    }
  }

  return {
    boxs,
    update(t) {
      boxs.forEach((box, i) => {
        box.rotation.y = t * 1.2 + i * 0.4;
      });
    },
  };
}

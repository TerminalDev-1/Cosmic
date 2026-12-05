import * as THREE from 'three';

export function createBoxes(scene) {
  const geometry = new THREE.BoxGeometry(1.4, 1.4, 0.42);
  const boxs = [];
  for (let row = 0; row < 4; row++) {
    for (let col = 0; col < 3; col++) {
      const box = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ color: 0x1e3a8a }));
      box.position.set((col - 1) * 1.9, 0.72, (row - 1.5) * 1.9);
      scene.add(box);
      boxs.push(box);
    }
  }

  return {
    boxs,
    update(t) {
      boxs.forEach((box, i) => {
        box.material.color.setHSL((t * 0.2 + i / 12) % 1, 0.75, 0.55);
      });
    },
  };
}

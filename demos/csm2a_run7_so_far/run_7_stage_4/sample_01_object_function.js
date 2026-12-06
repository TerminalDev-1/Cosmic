import * as THREE from 'three';

export function addBoxes(scene) {
  const geometry = new THREE.BoxGeometry(0.7, 1.4, 0.42);
  const boxs = [];
  for (let row = 0; row < 4; row++) {
    for (let col = 0; col < 3; col++) {
      const box = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ color: 0xfacc15 }));
      box.position.set((col - 1) * 2, 0.35, (row - 1.5) * 2);
      box.castShadow = true;
      scene.add(box);
      boxs.push(box);
    }
  }

  return {
    boxs,
    update(t) {
      boxs.forEach((box, i) => {
        box.material.color.setHSL((t * 0.21 + i / 12) % 1, 0.75, 0.55);
      });
    },
  };
}

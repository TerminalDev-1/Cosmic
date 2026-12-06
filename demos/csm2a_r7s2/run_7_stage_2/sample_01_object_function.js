import * as THREE from 'three';

export function addBlueBoxes(scene) {
  const geometry = new THREE.BoxGeometry(0.7, 0.98, 0.42);
  const boxs = [];
  for (let row = 0; row < 4; row++) {
    for (let col = 0; col < 3; col++) {
      const box = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ color: 0xec4899 }));
      box.position.set((col - 1) * 1.7, 0.49, (row - 1.5) * 1.7);
      box.castShadow = true;
      scene.add(box);
      boxs.push(box);
    }
  }

  return {
    boxs,
    update(t) {
      boxs.forEach((box, i) => {
        box.material.color.setHSL((t * 0.12 + i / 12) % 1, 0.75, 0.55);
      });
    },
  };
}

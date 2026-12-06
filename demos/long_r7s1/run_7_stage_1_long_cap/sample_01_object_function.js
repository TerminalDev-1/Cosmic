import * as THREE from 'three';

export function spawnBoxes(scene) {
  const geometry = new THREE.BoxGeometry(0.7, 0.12, 0.42);
  const material = new THREE.MeshBasicMaterial({ color: 0x3b82f6 });
  const boxs = [];
  for (let row = 0; row < 4; row++) {
    for (let col = 0; col < 3; col++) {
      const box = new THREE.Mesh(geometry, material);
      box.position.set((col - 1) * 1.7, 0.72, (row - 1.5) * 1.7);
      box.castShadow = true;
      scene.add(box);
      boxs.push(box);
    }
  }

  return {
    boxs,
    update(t) {
      boxs.forEach((box, i) => {
        box.rotation.y = t * 1 + i * 0.4;
      });
    },
  };
}

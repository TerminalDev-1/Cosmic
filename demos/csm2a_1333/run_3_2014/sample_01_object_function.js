import * as THREE from 'three';

export function buildCubes(scene) {
  const geometry = new THREE.BoxGeometry(0.7, 0.56, 0.56);
  const cubes = [];
  for (let row = 0; row < 3; row++) {
    for (let col = 0; col < 4; col++) {
      const cube = new THREE.Mesh(geometry, new THREE.MeshLambertMaterial({ color: 0xfacc15 }));
      cube.position.set((col - 1.5) * 1.1, 0.28, (row - 1.5) * 1.1);
      cube.castShadow = true;
      scene.add(cube);
      cubes.push(cube);
    }
  }

  return {
    cubes,
    update(t) {
      cubes.forEach((cube, i) => {
        cube.material.color.setHSL((t * 0.18 + i / 12) % 1, 0.75, 0.55);
      });
    },
  };
}

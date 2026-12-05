import * as THREE from 'three';

export function buildCubes(scene) {
  const geometry = new THREE.BoxGeometry(0.84, 0.84, 0.84);
  const cubes = [];
  for (let row = 0; row < 4; row++) {
    for (let col = 0; col < 4; col++) {
      const cube = new THREE.Mesh(geometry, new THREE.MeshPhysicalMaterial({ color: 0x374151, roughness: 0.35, clearcoat: 1, clearcoatRoughness: 0.08 }));
      cube.position.set((col - 1.5) * 1.6, 0.42, (row - 1.5) * 1.6);
      cube.castShadow = true;
      scene.add(cube);
      cubes.push(cube);
    }
  }

  return {
    cubes,
    update(t) {
      cubes.forEach((cube, i) => {
        cube.material.color.setHSL((t * 0.21 + i / 20) % 1, 0.75, 0.55);
      });
    },
  };
}

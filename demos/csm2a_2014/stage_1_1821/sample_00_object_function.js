import * as THREE from 'three';

export function addCubes(scene) {
  const geometry = new THREE.BoxGeometry(1, 1, 1);
  const material = new THREE.MeshToonMaterial({ color: 0xfacc15 });
  const cubes = [];
  for (let i = 0; i < 8; i++) {
    const cube = new THREE.Mesh(geometry, material);
    cube.position.set((i - 3.5) * 3, 0.5, 0);
    cube.castShadow = true;
    scene.add(cube);
    cubes.push(cube);
  }

  return {
    cubes,
    update(t) {
      cubes.forEach((cube, i) => {
        cube.position.y = 0.5 + Math.abs(Math.sin(t * 1.8 + i * 0.5)) * 2.1;
      });
    },
  };
}

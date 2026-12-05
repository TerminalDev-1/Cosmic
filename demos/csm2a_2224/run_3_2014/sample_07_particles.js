import * as THREE from 'three';

export function buildCubes(scene) {
  const geometry = new THREE.BoxGeometry(1, 1, 1);
  const material = new THREE.MeshStandardMaterial({ color: 0xff6b4a, roughness: 0.6, metalness: 0.1 });
  const cubes = [];
  for (let i = 0; i < 7; i++) {
    const cube = new THREE.Mesh(geometry, material);
    cube.position.set((i - 3) * 2.3, 1.35, 0);
    cube.castShadow = true;
    scene.add(cube);
    cubes.push(cube);
  }

  return {
    cubes,
    update(t) {
      cubes.forEach((cube, i) => {
        cube.position.y = 1.35 + Math.sin(t * 1.9 + i * 0.6) * 0.54;
      });
    },
  };
}

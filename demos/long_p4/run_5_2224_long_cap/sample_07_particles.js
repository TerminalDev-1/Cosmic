import * as THREE from 'three';

export function spawnCubes(scene) {
  const geometry = new THREE.BoxGeometry(0.84, 0.84, 0.84);
  const material = new THREE.MeshStandardMaterial({ color: 0xef4444, roughness: 0.6, metalness: 0 });
  const cubes = [];
  for (let i = 0; i < 4; i++) {
    const cube = new THREE.Mesh(geometry, material);
    cube.position.set((i - 1.5) * 1.5, 0.42, 0);
    cube.castShadow = true;
    scene.add(cube);
    cubes.push(cube);
  }
  return { cubes };
}

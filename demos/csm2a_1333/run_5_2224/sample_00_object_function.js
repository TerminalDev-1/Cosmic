import * as THREE from 'three';

export function setupCubes(scene) {
  const geometry = new THREE.BoxGeometry(1, 1, 1);
  const material = new THREE.MeshStandardMaterial({ color: 0x10b981, roughness: 0.2, metalness: 1 });
  const cubes = [];
  for (let i = 0; i < 8; i++) {
    const cube = new THREE.Mesh(geometry, material);
    cube.position.set((i - 3.5) * 1.9, 0.5, 0);
    cube.castShadow = true;
    scene.add(cube);
    cubes.push(cube);
  }

  return {
    cubes,
    update(t) {
      cubes.forEach((cube, i) => {
        cube.position.y = 0.5 + Math.abs(Math.sin(t * 1.3 + i * 0.5)) * 1.3;
      });
    },
  };
}

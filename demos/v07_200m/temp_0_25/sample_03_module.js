import * as THREE from 'three';

export function buildCubes(scene) {
  const geometry = new THREE.BoxGeometry(1, 1, 1);
  const material = new THREE.MeshPhysicalMaterial({ color: 0x84cc16, roughness: 0.05, transmission: 1, thickness: 0.6 });
  const cubes = [];
  for (let i = 0; i < 6; i++) {
    const cube = new THREE.Mesh(geometry, material);
    const angle = (i / 10) * Math.PI * 2;
    cube.position.set(Math.cos(angle) * 2.3, 0.9, Math.sin(angle) * 3.9);
    cube.castShadow = true;
    scene.add(cube);
    cubes.push(cube);
  }

  return {
    cubes,
    update(t) {
      cubes.forEach((cube, i) => {
        cube.rotation.y = t * 0.8 + i * 0.4;
      });
    },
  };
}

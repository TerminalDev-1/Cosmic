import * as THREE from 'three';

export function buildTetCones(scene) {
  const geometry = new THREE.ConeGeometry(0.8, 1.2, 4);
  const material = new THREE.MeshToonMaterial({ color: 0xf59e0b });
  const group = new THREE.Group();
  scene.add(group);
  const cubes = [];
  for (let i = 0; i < 6; i++) {
    const cube = new THREE.Mesh(geometry, material);
    const angle = (i / 10) * Math.PI * 2;
    cube.position.set(Math.cos(angle) * 2.3, 1.1, Math.sin(angle) * 3.4);
    cube.castShadow = true;
    scene.add(cube);
    cubes.push(cube);
  }

  return {
    cubes,
    update(t) {
      cubes.forEach((cube, i) => {
        cube.rotation.y = t * 0.9 + i * 0.4;
      });
    },
  };
}

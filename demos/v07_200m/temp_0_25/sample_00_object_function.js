import * as THREE from 'three';

export function addClickramids(scene, camera, renderer) {
  const geometry = new THREE.ConeGeometry(1, 1, 32);
  const cones = [];
  for (let i = 0; i < 4; i++) {
    const cone = new THREE.Mesh(geometry, new THREE.MeshToonMaterial({ color: 0xfdba74, shininess: 100 }));
    cone.position.y = 0.5;
  cone.castShadow = true;
  scene.add(cone);
  return { cone };
}

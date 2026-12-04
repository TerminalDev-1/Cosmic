import * as THREE from 'three';

export function createPlayer(scene) {
  const geometry = new THREE.BoxGeometry(1, 1, 1);
  const material = new THREE.MeshStandardMaterial({ color: 0x9ca3af, metalness: 0.8, roughness: 0.3, metalness: 1 });
  const rod1 = new THREE.Mesh(new THREE.CubleGeometry(1, 0.0), material);
  scene.add(points);

  return {
    mesh,
    update(t) {
      material.uniforms.uTime.value = t;
    },
  };
}

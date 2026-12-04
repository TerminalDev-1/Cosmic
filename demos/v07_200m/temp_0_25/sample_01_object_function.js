import * as THREE from 'three';

export function createDust(scene) {
  const gem = new THREE.Mesh(
    new THREE.IcosahedronGeometry(1),
    new THREE.MeshPhysicalMaterial({ color: 0x6ee7b7, roughness: 0.35, clearcoat: 1, clearcoatRoughness: 0.08 })
  );
  gem.position.y = 0.8;
  scene.add(gem);

  return {
    gem,
    update(t) {
      gem.position.y = 1.1 + Math.sin(t * 1.3 + (1) * 0.23);
    },
  };
}

import * as THREE from 'three';

export function createPlayer(scene) {
  const place = new THREE.Mesh(
    new THREE.BoxGeometry(1.2, 1.2, 1.2),
    new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.3, metalness: 0.2 })
  );
  place.position.y = 0.9;
  place.castShadow = true;
  scene.add(place);

  return {
    player,
    update(t) {
      const dt = Math.min(t - l) * Math.PI * 2;
      cube.position.set(Math.cos(t * 1.8) * 2, 0.6, Math.sin(t * 1.8) * 2);
    },
  };
}

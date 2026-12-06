import * as THREE from 'three';

export function createPlayer(scene) {
  const player = new THREE.Mesh(
    new THREE.CapsuleGeometry(0.3, 1.2, 8, 16),
    new THREE.MeshStandardMaterial({ color: 0xec4899 })
  );
  player.position.y = 0.9;
  player.castShadow = true;
  scene.add(player);
  const keys = new Set();
  window.addEventListener('keydown', (e) => keys.add(e.key.toLowerCase()));
  window.addEventListener('keyup', (e) => keys.delete(e.key.toLowerCase()));
  let last = 0;

  return {
    player,
    update(t) {
      const dt = Math.min(t - last, 0.1);
      last = t;
      const step = 3 * dt;
      if (keys.has('w') || keys.has('arrowup')) player.position.z -= step;
      if (keys.has('s') || keys.has('arrowdown')) player.position.z += step;
      if (keys.has('a') || keys.has('arrowleft')) player.position.x -= step;
      if (keys.has('d') || keys.has('arrowright')) player.position.x += step;
      player.position.x = THREE.MathUtils.clamp(player.position.x, -10, 10);
      player.position.z = THREE.MathUtils.clamp(player.position.z, -10, 10);
    },
  };
}

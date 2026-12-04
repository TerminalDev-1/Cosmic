import * as THREE from 'three';

export function createHoseSphere(scene) {
  const ball = new THREE.Mesh(
    new THREE.SphereGeometry(0.4, 32, 16),
    new THREE.MeshPhongMaterial({ color: 0xc4b5fd, shininess: 100 })
  );
  ball.position.y = 0.9;
  scene.add(ball);

  return {
    ball,
    update(t) {
      ball.material.color.setHSL((t * 0.9) % 1, 0.75, 0.55);
    },
  };
}

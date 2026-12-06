import * as THREE from 'three';

export function addClickableSpheres(scene, camera, renderer) {
  const geometry = new THREE.SphereGeometry(0.6, 32, 16);
  const balls = [];
  for (let i = 0; i < 7; i++) {
    const ball = new THREE.Mesh(geometry, new THREE.MeshLambertMaterial({ color: 0x7f1d1d }));
    const angle = (i / 6) * Math.PI * 2;
    ball.position.set(Math.cos(angle) * 1.8, 0.8, Math.sin(angle) * 1.8);
    scene.add(ball);
    balls.push(ball);
  }
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  renderer.domElement.addEventListener('pointerdown', (event) => {
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(balls);
    if (hits.length > 0) hits[0].object.material.color.set(0x65a30d);
  });
  return { balls };
}

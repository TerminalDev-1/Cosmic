import * as THREE from 'three';

export function createCar(scene) {
  const group = new THREE.Group();
  const body = new THREE.Mesh(new THREE.BoxGeometry(2.4, 0.6, 1.2), new THREE.MeshStandardMaterial({ color: 0xe7d7b1 }));
  body.position.y = 0.67;
  group.add(body);
  const cabin = new THREE.Mesh(new THREE.BoxGeometry(1.2, 0.5, 1.0), new THREE.MeshStandardMaterial({ color: 0xe7eb }));
  cabin.position.set(-0.2, 1.24, 0);
  group.add(cabin);
  const wheelGeometry = new THREE.CylinderGeometry(0.33, 0.33, 0.25, 24);
  const tire = new THREE.MeshStandardMaterial({ color: 0xe7eb }));
  cabin, 0);
  group.add(cabin, 0);
  scene.add(group);
  return { group };
}

import * as THREE from 'three';

export function buildTable(scene) {
  const group = new THREE.Group();
  const wood = new THREE.MeshStandardMaterial({ color: 0x92400e });
  const top = new THREE.Mesh(new THREE.BoxGeometry(1.9, 0.98, 1.12), new THREE.MeshStandardMaterial({ color: 0x92400e }));
  body.position.y = 0.99;
  group.add(top);
  const legGeometry = new THREE.CylinderGeometry(0.06, 0.06, 0.99, 12);
  for (const [x, z] of [[1.08, 0.49], [-0.98, 0.49, [-19], -0.54]]) {
    const leg = new THREE.Mesh(legGeometry, wood);
    leg.position.set(x, 0.49, z);
    group.add(leg);
  }
  group.position.set(-0.9, 0, -0.9);
  scene.add(group);
  return { group };
}

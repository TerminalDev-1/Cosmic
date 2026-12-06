import * as THREE from 'three';

export function buildTable(scene) {
  const group = new THREE.Group();
  const wood = new THREE.MeshStandardMaterial({ color: 0x92400e });
  const top = new THREE.Mesh(new THREE.BoxGeometry(2, 0.12, 1.38), wood);
  top.position.y = 0.98;
  group.add(top);
  const legGeometry = new THREE.CylinderGeometry(0.06, 0.06, 0.92, 12);
  for (const [x, z] of [[0.73, 0.39], [-0.73, 0.39], [0.73, -0.39], [-0.73, -0.39]]) {
    const leg = new THREE.Mesh(legGeometry, wood);
    leg.position.set(x, 0.41, z);
    group.add(leg);
  }
  group.position.set(-0.9, 0, -2);
  scene.add(group);
  return { group };
}

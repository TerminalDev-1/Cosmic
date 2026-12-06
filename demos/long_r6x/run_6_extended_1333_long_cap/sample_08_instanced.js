import * as THREE from 'three';

export function createInstancedGrid(scene) {
  const geometry = new THREE.BoxGeometry(1, 1, 1);
  const material = new THREE.MeshStandardMaterial();
  const size = 12;
  const mesh = new THREE.InstancedMesh(geometry, material, size * size);
  const dummy = new THREE.Object3D();
  const low = new THREE.Color(0x3b82f6);
  const high = new THREE.Color(0xec4899);
  const color = new THREE.Color();
  function layout(t) {
    let i = 0;
    for (let x = 0; x < size; x++) {
      for (let z = 0; z < size; z++) {
        const h = 1 + 1.5 * (Math.sin(x * 0.5 + t) + 1) * (Math.cos(z * 0.5) + 1) / 2;
        dummy.position.set(x - size / 2, h / 2, z - size / 2);
        dummy.scale.set(1, h, 1);
        dummy.updateMatrix();
        mesh.setMatrixAt(i, dummy.matrix);
        color.copy(low).lerp(high, (h - 1) / 3);
        mesh.setColorAt(i, color);
        i++;
      }
    }
    mesh.instanceMatrix.needsUpdate = true;
    mesh.instanceColor.needsUpdate = true;
  }
  layout(0);
  mesh.castShadow = true;
  scene.add(mesh);
  return { mesh };
}

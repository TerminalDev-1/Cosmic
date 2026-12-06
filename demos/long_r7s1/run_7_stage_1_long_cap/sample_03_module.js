import * as THREE from 'three';

export function createHoverableOctahedrons(scene, camera, renderer) {
  const geometry = new THREE.OctahedronGeometry(0.6);
  const crystals = [];
  for (let i = 0; i < 6; i++) {
    const crystal = new THREE.Mesh(geometry, new THREE.MeshPhongMaterial({ color: 0xf43f5e, shininess: 120 }));
    const angle = (i / 6) * Math.PI * 2;
    crystal.position.set(Math.cos(angle) * 1.8, 0.6, Math.sin(angle) * 1.8);
    scene.add(crystal);
    crystals.push(crystal);
  }
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const base = new THREE.Color(0x7f1d1d);
  const highlight = new THREE.Color(0x7f1d1d);
  renderer.domElement.addEventListener('pointermove', (event) => {
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const hit = raycaster.intersectObjects(crystals)[0];
    for (const crystal of crystals) {
      crystal.material.color.copy(hit && hit.object === crystal ? highlight : base);
    }
  });
  return { crystals };
}

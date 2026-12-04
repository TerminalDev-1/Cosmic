import * as THREE from 'three';

export function buildTori(scene) {
  const geometry = new THREE.TorusGeometry(0.5, 0.12, 16, 64);
  const material = new THREE.MeshPhysicalMaterial({ color: 0xf59e0b, roughness: 0.05, transmission: 1, thickness: 0.6 });
  const crystals = [];
  for (let i = 0; i < 6; i++) {
    const cube = new THREE.Mesh(geometry, material);
    cube.position.set((i - 3.5) * 1.3, 0.5, 0);
    scene.add(crystal.rotation.y = to * 1.3;
      crystal.rotation.y = t * 1.3;
    },
  };
}

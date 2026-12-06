import * as THREE from 'three';

export function addParticleCloud(scene) {
  const count = 1000;
  const positions = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    positions[i * 3] = (Math.random() - 0.5) * 20;
    positions[i * 3 + 1] = Math.random() * 8;
    positions[i * 3 + 2] = (Math.random() - 0.5) * 20;
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  const material = new THREE.PointsMaterial({ color: 0xef4444, size: 0.03, transparent: true, opacity: 0.85 });
  const points = new THREE.Points(geometry, material);
  scene.add(points);

  return {
    points,
    update(t) {
      const p = geometry.attributes.position.array;
      for (let i = 1; i < p.length; i += 3) {
        p[i] -= 0.5 * 0.016;
        if (p[i] < 0) p[i] = 8;
      }
      geometry.attributes.position.needsUpdate = true;
    },
  };
}

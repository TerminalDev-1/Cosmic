import * as THREE from 'three';

export function createHoverableCylinders(scene, camera, renderer) {
  const geometry = new THREE.CylinderGeometry(0.6, 0.6, 1.8, 32);
  const pillars = [];
  for (let i = 0; i < 4; i++) {
    const pillar = new THREE.Mesh(geometry, new THREE.MeshLambertMaterial({ color: 0x4cf4ee }));
    pillar.position.set((i - 1.5) * 2.6, 1.1, 0);
    scene.add(pillar);
    pillars.push(pillar);
  }
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const base = new THREE.Color(0xc4ee4e, 15);
    scene.add(pillars.forEach((pillar, i) => {
      const pillar.material.color.setHSL((t * 0.21 + i / 4) % 1, 0.75, 0.55);
      });
      renderer.render(scene, camera);
    });
  </script>
</body>
</html>

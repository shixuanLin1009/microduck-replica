import * as THREE from 'three';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';

const loader = new STLLoader();

export const loadStl = (url: string): Promise<THREE.BufferGeometry> => loader.loadAsync(url);

const SIZE = 112;
let studio: ReturnType<typeof createStudio> | undefined;

function createStudio() {
  const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
  renderer.setSize(SIZE, SIZE);
  const scene = new THREE.Scene();
  const light = new THREE.DirectionalLight('#ffffff', 2.5);
  light.position.set(1, -2, 3);
  scene.add(new THREE.HemisphereLight('#ffffff', '#777777', 2), light);
  const camera = new THREE.PerspectiveCamera(30, 1, 1, 5000);
  camera.up.set(0, 0, 1);
  const mesh = new THREE.Mesh(undefined, new THREE.MeshStandardMaterial({ color: '#8ea4bd' }));
  scene.add(mesh);
  return { renderer, scene, camera, mesh };
}

/** Small picture of a part. All thumbnails share one renderer: browsers allow only a few. */
export function thumbnail(geometry: THREE.BufferGeometry): string {
  studio ??= createStudio();
  const { renderer, scene, camera, mesh } = studio;
  geometry.computeBoundingSphere();
  const distance = geometry.boundingSphere!.radius / Math.sin((15 * Math.PI) / 180);
  camera.position.set(0.55, -0.65, 0.52).normalize().multiplyScalar(distance);
  camera.lookAt(0, 0, 0);
  mesh.geometry = geometry;
  renderer.render(scene, camera);
  return renderer.domElement.toDataURL();
}

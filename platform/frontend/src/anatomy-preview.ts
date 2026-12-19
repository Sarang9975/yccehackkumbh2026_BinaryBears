import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';

const app = document.getElementById('app')!;
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;
renderer.outputColorSpace = THREE.SRGBColorSpace;
app.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color('#06070a');
const camera = new THREE.PerspectiveCamera(32, innerWidth / innerHeight, 0.02, 30);
camera.position.set(0, 1.02, 4.0);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0.95, 0);
controls.enableDamping = true;
controls.update();

const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;

scene.add(new THREE.HemisphereLight(0xdbeafe, 0x1b1410, 0.9));
const key = new THREE.DirectionalLight(0xfff1e0, 2.8);
key.position.set(2.2, 3.0, 3.2);
scene.add(key);
const rim = new THREE.DirectionalLight(0x38bdf8, 2.2);
rim.position.set(-2.6, 1.8, -2.4);
scene.add(rim);
const fill = new THREE.DirectionalLight(0xfb7185, 0.8);
fill.position.set(-1.5, 0.6, 2.0);
scene.add(fill);

const catalog = new Map<string, any>();
const skinMat = new THREE.MeshPhysicalMaterial({
  color: 0xd9a184, roughness: 0.5, metalness: 0, clearcoat: 0.4, clearcoatRoughness: 0.4,
  transparent: true, opacity: 0.34, depthWrite: false, side: THREE.FrontSide,
});
const boneMat = new THREE.MeshStandardMaterial({ color: 0xd8cfbf, roughness: 0.62, transparent: true, opacity: 0.34, depthWrite: false });
const vesselsMat = new THREE.MeshStandardMaterial({ color: 0xb91c1c, roughness: 0.5, emissive: 0x450a0a, emissiveIntensity: 0.3, transparent: true, opacity: 0.4, depthWrite: false });
const nervesMat = new THREE.MeshStandardMaterial({ color: 0xf59e0b, roughness: 0.5, emissive: 0x78350f, emissiveIntensity: 0.2, transparent: true, opacity: 0.35, depthWrite: false });

fetch('/models/anatomy-catalog.json').then((r) => r.json()).then((arr) => {
  arr.forEach((c: any) => catalog.set(c.key, c));
  const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  loader.load('/models/human-anatomy.glb', (gltf) => {
    const root = gltf.scene;
    root.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (!mesh.isMesh) return;
      const name = mesh.name;
      const meta = catalog.get(name);
      if (meta?.system === 'skin') {
        mesh.material = skinMat;
        mesh.renderOrder = 4;
      } else if (meta?.system === 'skeleton') {
        mesh.material = boneMat;
        mesh.renderOrder = 3;
      } else if (meta?.system === 'vessels') {
        mesh.material = vesselsMat;
        mesh.renderOrder = 2;
      } else if (meta?.system === 'nerves') {
        mesh.material = nervesMat;
        mesh.renderOrder = 2;
      } else if (meta?.system === 'muscles') {
        mesh.visible = false;
        mesh.material = boneMat;
      } else if (meta?.system === 'organs') {
        const color = new THREE.Color(meta.color || '#c9847a');
        mesh.material = new THREE.MeshPhysicalMaterial({
          color, roughness: 0.38, metalness: 0, clearcoat: 0.55, clearcoatRoughness: 0.3,
          emissive: color.clone().multiplyScalar(0.6), emissiveIntensity: 0.18,
        });
        mesh.renderOrder = 1;
      } else {
        mesh.material = boneMat;
      }
    });
    scene.add(root);
    const box = new THREE.Box3().setFromObject(root);
    console.log('BBOX', box.min.toArray(), box.max.toArray(), box.getSize(new THREE.Vector3()).toArray());
    let count = 0;
    root.traverse((o) => { if ((o as THREE.Mesh).isMesh) count++; });
    console.log('MESHES', count);
  });
});

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

function tick() {
  requestAnimationFrame(tick);
  controls.update();
  renderer.render(scene, camera);
}
tick();

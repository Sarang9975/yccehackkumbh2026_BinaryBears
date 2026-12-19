import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import {
  Crosshair,
  Eye,
  Flame,
  Layers,
  Maximize2,
  Minimize2,
  RotateCcw,
  RotateCw,
  Scissors,
  Sparkles,
} from 'lucide-react';
import type { OdeSimulationResponse, OrganTropismItem } from '../types';

export type OrganKey = 'cns' | 'nasal' | 'lung' | 'liver' | 'gut';
type ViewMode = 'xray' | 'thermal' | 'isolate';

interface Props {
  organs: OrganTropismItem[];
  odeResult: OdeSimulationResponse | null;
  selectedOrgan: OrganKey;
  focusedOrgan: OrganKey | null;
  onSelectOrgan: (organ: OrganKey, openDetail?: boolean) => void;
  onResetFocus: () => void;
  onSubstructuresLoaded?: (organ: OrganKey, names: string[]) => void;
}

interface OrganModelSpec {
  key: OrganKey;
  url: string;
  label: string;
  baseColor: number;
  cameraPos: [number, number, number];
  target: [number, number, number];
}

const ORGAN_MODELS: OrganModelSpec[] = [
  {
    key: 'nasal',
    url: '/models/larynx.glb',
    label: 'Upper Airway / Nasopharynx',
    baseColor: 0x38bdf8,
    cameraPos: [0.16, 0.70, 0.30],
    target: [0.0, 0.665, 0.04],
  },
  {
    key: 'gut',
    url: '/models/gut.glb',
    label: 'GI Tract / Small Intestine',
    baseColor: 0x34d399,
    cameraPos: [0.14, 0.25, 0.46],
    target: [0.03, 0.23, 0.06],
  },
  {
    key: 'liver',
    url: '/models/liver.glb',
    label: 'Hepatic / Liver',
    baseColor: 0xc084fc,
    cameraPos: [-0.22, 0.39, 0.40],
    target: [-0.04, 0.37, 0.01],
  },
  {
    key: 'lung',
    url: '/models/lung.glb',
    label: 'Pulmonary / Alveolar Lungs',
    baseColor: 0xf472b6,
    cameraPos: [0.18, 0.53, 0.52],
    target: [0.005, 0.50, 0.0],
  },
  {
    key: 'cns',
    url: '/models/brain.glb',
    label: 'CNS / Brain & Olfactory Bulb',
    baseColor: 0xa78bfa,
    cameraPos: [0.22, 0.86, 0.36],
    target: [0.0, 0.83, 0.0],
  },
];

const FULL_BODY_CAMERA = new THREE.Vector3(0.0, 0.50, 1.38);
const FULL_BODY_TARGET = new THREE.Vector3(0.0, 0.46, 0.0);

function getSeverityColor(score: number, deltaPct: number): THREE.Color {
  if (deltaPct >= 18 || score >= 78) return new THREE.Color('#ef4444');
  if (deltaPct >= 5 || score >= 55) return new THREE.Color('#f59e0b');
  if (score >= 35) return new THREE.Color('#06b6d4');
  return new THREE.Color('#10b981');
}

function getSeverityHex(score: number, deltaPct: number): string {
  if (deltaPct >= 18 || score >= 78) return '#ef4444';
  if (deltaPct >= 5 || score >= 55) return '#f59e0b';
  if (score >= 35) return '#06b6d4';
  return '#10b981';
}

function cleanMeshName(raw: string): string {
  return raw
    .replace(/^VH_M_/i, '')
    .replace(/^Allen_brain_/i, '')
    .replace(/^Allen_/i, '')
    .replace(/_/g, ' ')
    .replace(/\bL\b/g, '(Left)')
    .replace(/\bR\b/g, '(Right)')
    .replace(/\b\w/g, (c) => c.toUpperCase())
    .trim();
}

export const HumanBody3D: React.FC<Props> = ({
  organs,
  odeResult,
  selectedOrgan,
  focusedOrgan,
  onSelectOrgan,
  onResetFocus,
  onSubstructuresLoaded,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [viewMode, setViewMode] = useState<ViewMode>('xray');
  const [skinOpacity, setSkinOpacity] = useState<number>(0.24);
  const [autoRotate, setAutoRotate] = useState<boolean>(false);
  const [sliceY, setSliceY] = useState<number>(1.0);
  const [showParticles, setShowParticles] = useState<boolean>(true);
  const [isExpanded, setIsExpanded] = useState<boolean>(false);
  const [loadedCount, setLoadedCount] = useState<number>(0);
  const totalModels = 7;

  const [hoverInfo, setHoverInfo] = useState<{
    organ: OrganKey;
    subpart: string;
    x: number;
    y: number;
  } | null>(null);

  // Refs for syncing React state into Three.js animation loop without rebuilding scene
  const organsRef = useRef<OrganTropismItem[]>(organs);
  organsRef.current = organs;
  const selectedOrganRef = useRef<OrganKey>(selectedOrgan);
  selectedOrganRef.current = selectedOrgan;
  const focusedOrganRef = useRef<OrganKey | null>(focusedOrgan);
  focusedOrganRef.current = focusedOrgan;
  const viewModeRef = useRef<ViewMode>(viewMode);
  viewModeRef.current = viewMode;
  const skinOpacityRef = useRef<number>(skinOpacity);
  skinOpacityRef.current = skinOpacity;
  const autoRotateRef = useRef<boolean>(autoRotate);
  autoRotateRef.current = autoRotate;
  const sliceYRef = useRef<number>(sliceY);
  sliceYRef.current = sliceY;
  const showParticlesRef = useRef<boolean>(showParticles);
  showParticlesRef.current = showParticles;
  const onSelectOrganRef = useRef(onSelectOrgan);
  onSelectOrganRef.current = onSelectOrgan;
  const onSubstructuresLoadedRef = useRef(onSubstructuresLoaded);
  onSubstructuresLoadedRef.current = onSubstructuresLoaded;

  // Camera transition targets
  const desiredCamPosRef = useRef<THREE.Vector3>(FULL_BODY_CAMERA.clone());
  const desiredTargetRef = useRef<THREE.Vector3>(FULL_BODY_TARGET.clone());
  const isTransitioningRef = useRef<boolean>(false);
  const hoveredOrganRef = useRef<OrganKey | null>(null);

  // Trigger camera fly-to when focusedOrgan changes
  useEffect(() => {
    if (focusedOrgan) {
      const spec = ORGAN_MODELS.find((m) => m.key === focusedOrgan);
      if (spec) {
        desiredCamPosRef.current.set(...spec.cameraPos);
        desiredTargetRef.current.set(...spec.target);
        isTransitioningRef.current = true;
      }
    } else {
      desiredCamPosRef.current.copy(FULL_BODY_CAMERA);
      desiredTargetRef.current.copy(FULL_BODY_TARGET);
      isTransitioningRef.current = true;
      setSliceY(1.0);
    }
  }, [focusedOrgan]);

  // Main Three.js scene lifecycle
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const width = container.clientWidth || 520;
    const height = container.clientHeight || 540;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#06070A');
    scene.fog = new THREE.FogExp2('#06070A', 0.24);

    const camera = new THREE.PerspectiveCamera(36, width / height, 0.02, 20);
    camera.position.copy(FULL_BODY_CAMERA);

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.18;
    renderer.localClippingEnabled = true;
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    // Studio medical environment reflections
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envTex;

    // 3-point surgical lighting rig
    const ambient = new THREE.HemisphereLight(0x94d2ff, 0x0b1120, 0.85);
    scene.add(ambient);

    const keyLight = new THREE.DirectionalLight(0xe0f2fe, 2.2);
    keyLight.position.set(1.8, 2.2, 2.4);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x06b6d4, 1.8);
    rimLight.position.set(-2.2, 1.2, -1.6);
    scene.add(rimLight);

    const warmFill = new THREE.DirectionalLight(0xfda4af, 0.75);
    warmFill.position.set(1.2, -0.5, 1.5);
    scene.add(warmFill);

    const focusPointLight = new THREE.PointLight(0x22d3ee, 1.2, 1.4);
    focusPointLight.position.set(0, 0.5, 0.35);
    scene.add(focusPointLight);

    // OrbitControls
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.copy(FULL_BODY_TARGET);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.minDistance = 0.20;
    controls.maxDistance = 2.6;
    controls.maxPolarAngle = Math.PI * 0.88;
    controls.minPolarAngle = Math.PI * 0.12;
    controls.update();

    const stopTransition = () => {
      isTransitioningRef.current = false;
    };
    controls.addEventListener('start', stopTransition);

    // Clipping plane for organ cross-section dissection
    const clipPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 2.0);

    // Holographic surgical platform rings at waist/pelvis level
    const platformGroup = new THREE.Group();
    const ringGeo1 = new THREE.RingGeometry(0.32, 0.332, 72);
    const ringMat1 = new THREE.MeshBasicMaterial({
      color: 0x06b6d4,
      transparent: true,
      opacity: 0.25,
      side: THREE.DoubleSide,
    });
    const ring1 = new THREE.Mesh(ringGeo1, ringMat1);
    ring1.rotation.x = -Math.PI / 2;
    ring1.position.y = -0.02;
    platformGroup.add(ring1);

    const ringGeo2 = new THREE.RingGeometry(0.44, 0.446, 72);
    const ringMat2 = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.14,
      side: THREE.DoubleSide,
    });
    const ring2 = new THREE.Mesh(ringGeo2, ringMat2);
    ring2.rotation.x = -Math.PI / 2;
    ring2.position.y = -0.02;
    platformGroup.add(ring2);

    const gridHelper = new THREE.PolarGridHelper(0.46, 12, 6, 64, 0x0e7490, 0x0f172a);
    gridHelper.position.y = -0.022;
    (gridHelper.material as THREE.Material).transparent = true;
    (gridHelper.material as THREE.Material).opacity = 0.22;
    platformGroup.add(gridHelper);
    scene.add(platformGroup);

    // Subtle vertical bio-scan ring
    const scanRingGeo = new THREE.RingGeometry(0.27, 0.285, 64);
    const scanRingMat = new THREE.MeshBasicMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.18,
      side: THREE.DoubleSide,
    });
    const scanRing = new THREE.Mesh(scanRingGeo, scanRingMat);
    scanRing.rotation.x = -Math.PI / 2;
    scene.add(scanRing);

    // Anatomical pathogen trafficking particle streams
    const routes: { from: OrganKey; to: OrganKey; curve: THREE.CatmullRomCurve3 }[] = [
      {
        from: 'nasal',
        to: 'lung',
        curve: new THREE.CatmullRomCurve3([
          new THREE.Vector3(0.0, 0.67, 0.04),
          new THREE.Vector3(0.0, 0.60, 0.025),
          new THREE.Vector3(0.0, 0.52, 0.01),
        ]),
      },
      {
        from: 'nasal',
        to: 'cns',
        curve: new THREE.CatmullRomCurve3([
          new THREE.Vector3(0.0, 0.69, 0.04),
          new THREE.Vector3(0.0, 0.75, 0.045),
          new THREE.Vector3(0.0, 0.81, 0.02),
        ]),
      },
      {
        from: 'lung',
        to: 'liver',
        curve: new THREE.CatmullRomCurve3([
          new THREE.Vector3(-0.02, 0.48, 0.02),
          new THREE.Vector3(-0.05, 0.42, 0.03),
          new THREE.Vector3(-0.04, 0.37, 0.02),
        ]),
      },
      {
        from: 'lung',
        to: 'gut',
        curve: new THREE.CatmullRomCurve3([
          new THREE.Vector3(0.01, 0.46, 0.02),
          new THREE.Vector3(0.02, 0.36, 0.05),
          new THREE.Vector3(0.03, 0.25, 0.06),
        ]),
      },
    ];

    const particleGroup = new THREE.Group();
    const particleEntries: {
      mesh: THREE.Mesh;
      curve: THREE.CatmullRomCurve3;
      offset: number;
      toOrgan: OrganKey;
    }[] = [];

    const particleGeo = new THREE.SphereGeometry(0.0045, 8, 8);
    routes.forEach((route) => {
      // Faint trajectory tube
      const tubeGeo = new THREE.TubeGeometry(route.curve, 24, 0.0014, 6, false);
      const tubeMat = new THREE.MeshBasicMaterial({
        color: 0x22d3ee,
        transparent: true,
        opacity: 0.22,
      });
      particleGroup.add(new THREE.Mesh(tubeGeo, tubeMat));

      // Moving pathogen particles
      for (let i = 0; i < 6; i++) {
        const pMat = new THREE.MeshBasicMaterial({
          color: 0x38bdf8,
          transparent: true,
          opacity: 0.85,
        });
        const pMesh = new THREE.Mesh(particleGeo, pMat);
        particleGroup.add(pMesh);
        particleEntries.push({
          mesh: pMesh,
          curve: route.curve,
          offset: i / 6,
          toOrgan: route.to,
        });
      }
    });
    scene.add(particleGroup);

    // Track loaded organ meshes & skin/heart references
    const organGroups = new Map<OrganKey, THREE.Group>();
    const organMaterials = new Map<OrganKey, THREE.MeshPhysicalMaterial[]>();
    const interactableMeshes: THREE.Mesh[] = [];
    let skinMaterial: THREE.ShaderMaterial | null = null;
    let skinGroup: THREE.Group | null = null;
    let heartGroup: THREE.Group | null = null;
    let heartCenter = new THREE.Vector3(0.02, 0.475, 0.035);
    let disposed = false;

    const loader = new GLTFLoader();

    // Helper to load an affected organ GLB
    const loadOrgan = (spec: OrganModelSpec) => {
      loader.load(
        spec.url,
        (gltf) => {
          if (disposed) return;
          const group = gltf.scene;
          const mats: THREE.MeshPhysicalMaterial[] = [];
          const subNames = new Set<string>();

          group.traverse((obj) => {
            if ((obj as THREE.Mesh).isMesh) {
              const mesh = obj as THREE.Mesh;
              const pretty = cleanMeshName(mesh.name || spec.label);
              if (pretty && pretty.length > 2) subNames.add(pretty);

              const mat = new THREE.MeshPhysicalMaterial({
                color: new THREE.Color(spec.baseColor),
                emissive: new THREE.Color(spec.baseColor),
                emissiveIntensity: 0.25,
                roughness: 0.32,
                metalness: 0.06,
                clearcoat: 0.5,
                clearcoatRoughness: 0.22,
                transparent: true,
                opacity: 0.94,
                side: THREE.DoubleSide,
                clippingPlanes: [clipPlane],
              });
              mesh.material = mat;
              mesh.userData = { organKey: spec.key, subpart: pretty || spec.label };
              mats.push(mat);
              interactableMeshes.push(mesh);
            }
          });

          scene.add(group);
          organGroups.set(spec.key, group);
          organMaterials.set(spec.key, mats);
          setLoadedCount((c) => c + 1);
          if (onSubstructuresLoadedRef.current) {
            onSubstructuresLoadedRef.current(spec.key, Array.from(subNames).slice(0, 14));
          }
        },
        undefined,
        () => {
          if (!disposed) setLoadedCount((c) => c + 1);
        }
      );
    };

    // Load all 5 interactive tropism organs
    ORGAN_MODELS.forEach(loadOrgan);

    // Load reference Heart (subtle anatomical context with realistic heartbeat)
    loader.load(
      '/models/heart.glb',
      (gltf) => {
        if (disposed) return;
        const g = gltf.scene;
        const box = new THREE.Box3().setFromObject(g);
        heartCenter = box.getCenter(new THREE.Vector3());

        // Wrap in pivot at heart center so scaling pulses cleanly in place
        const pivot = new THREE.Group();
        pivot.position.copy(heartCenter);
        g.position.sub(heartCenter);
        g.traverse((obj) => {
          if ((obj as THREE.Mesh).isMesh) {
            const mesh = obj as THREE.Mesh;
            mesh.material = new THREE.MeshPhysicalMaterial({
              color: new THREE.Color('#9f1239'),
              emissive: new THREE.Color('#881337'),
              emissiveIntensity: 0.18,
              roughness: 0.35,
              clearcoat: 0.4,
              transparent: true,
              opacity: 0.42,
              depthWrite: false,
            });
          }
        });
        pivot.add(g);
        scene.add(pivot);
        heartGroup = pivot;
        setLoadedCount((c) => c + 1);
      },
      undefined,
      () => {
        if (!disposed) setLoadedCount((c) => c + 1);
      }
    );

    // Load Full Human Body Shell (Visible Human Male Skin) with Custom Fresnel X-Ray Glass Shader
    loader.load(
      '/models/skin.glb',
      (gltf) => {
        if (disposed) return;
        const g = gltf.scene;
        const fresnelMat = new THREE.ShaderMaterial({
          uniforms: {
            uColor: { value: new THREE.Color('#38bdf8') },
            uRimColor: { value: new THREE.Color('#a5f3fc') },
            uOpacity: { value: skinOpacityRef.current },
            uTime: { value: 0 },
          },
          vertexShader: `
            varying vec3 vNormal;
            varying vec3 vViewPos;
            varying float vWorldY;
            void main() {
              vec4 worldPos = modelMatrix * vec4(position, 1.0);
              vWorldY = worldPos.y;
              vec4 mvPos = viewMatrix * worldPos;
              vViewPos = -mvPos.xyz;
              vNormal = normalize(normalMatrix * normal);
              gl_Position = projectionMatrix * mvPos;
            }
          `,
          fragmentShader: `
            uniform vec3 uColor;
            uniform vec3 uRimColor;
            uniform float uOpacity;
            uniform float uTime;
            varying vec3 vNormal;
            varying vec3 vViewPos;
            varying float vWorldY;
            void main() {
              vec3 N = normalize(vNormal);
              vec3 V = normalize(vViewPos);
              float fresnel = pow(1.0 - abs(dot(N, V)), 2.3);
              // Subtle scanline shimmer
              float scan = 0.5 + 0.5 * sin(vWorldY * 95.0 - uTime * 2.4);
              vec3 col = mix(uColor * 0.45, uRimColor, fresnel) + uRimColor * scan * 0.04;
              // Fade out below mid-thigh so torso/head stands cleanly above holographic ring
              float lowerFade = smoothstep(-0.22, 0.05, vWorldY);
              float alpha = (0.06 + fresnel * 0.82) * uOpacity * lowerFade;
              if (alpha < 0.008) discard;
              gl_FragColor = vec4(col, alpha);
            }
          `,
          transparent: true,
          depthWrite: false,
          side: THREE.FrontSide,
          blending: THREE.AdditiveBlending,
        });

        g.traverse((obj) => {
          if ((obj as THREE.Mesh).isMesh) {
            (obj as THREE.Mesh).material = fresnelMat;
            (obj as THREE.Mesh).renderOrder = 2;
          }
        });
        scene.add(g);
        skinGroup = g;
        skinMaterial = fresnelMat;
        setLoadedCount((c) => c + 1);
      },
      undefined,
      () => {
        if (!disposed) setLoadedCount((c) => c + 1);
      }
    );

    // Raycasting for hover & click
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let pointerDownPos = { x: 0, y: 0 };

    const getHit = (e: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(interactableMeshes, false);
      return { hit: hits.length > 0 ? hits[0] : null, rect };
    };

    const handlePointerMove = (e: PointerEvent) => {
      const { hit, rect } = getHit(e);
      if (hit && hit.object.userData?.organKey) {
        const organ = hit.object.userData.organKey as OrganKey;
        const subpart = hit.object.userData.subpart as string;
        hoveredOrganRef.current = organ;
        renderer.domElement.style.cursor = 'pointer';
        setHoverInfo({
          organ,
          subpart,
          x: e.clientX - rect.left,
          y: e.clientY - rect.top,
        });
      } else {
        hoveredOrganRef.current = null;
        renderer.domElement.style.cursor = 'grab';
        setHoverInfo(null);
      }
    };

    const handlePointerDown = (e: PointerEvent) => {
      pointerDownPos = { x: e.clientX, y: e.clientY };
    };

    const handlePointerUp = (e: PointerEvent) => {
      const dist = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
      if (dist > 6) return; // user was orbiting, not clicking
      const { hit } = getHit(e);
      if (hit && hit.object.userData?.organKey) {
        const organ = hit.object.userData.organKey as OrganKey;
        onSelectOrganRef.current(organ, true);
      }
    };

    const handlePointerLeave = () => {
      hoveredOrganRef.current = null;
      setHoverInfo(null);
    };

    renderer.domElement.addEventListener('pointermove', handlePointerMove);
    renderer.domElement.addEventListener('pointerdown', handlePointerDown);
    renderer.domElement.addEventListener('pointerup', handlePointerUp);
    renderer.domElement.addEventListener('pointerleave', handlePointerLeave);

    // Resize observer
    const resizeObserver = new ResizeObserver(() => {
      if (!container || disposed) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w > 0 && h > 0) {
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      }
    });
    resizeObserver.observe(container);

    // Animation loop
    const clock = new THREE.Clock();
    let animId = 0;

    const animate = () => {
      if (disposed) return;
      animId = requestAnimationFrame(animate);
      const t = clock.getElapsedTime();

      // Smooth camera fly-to
      if (isTransitioningRef.current) {
        camera.position.lerp(desiredCamPosRef.current, 0.085);
        controls.target.lerp(desiredTargetRef.current, 0.085);
        if (
          camera.position.distanceTo(desiredCamPosRef.current) < 0.004 &&
          controls.target.distanceTo(desiredTargetRef.current) < 0.004
        ) {
          isTransitioningRef.current = false;
        }
      }

      controls.autoRotate = autoRotateRef.current;
      controls.autoRotateSpeed = focusedOrganRef.current ? 1.8 : 0.9;
      controls.update();

      // Update vertical bio-scan ring
      const scanY = 0.05 + ((t * 0.14) % 0.88);
      scanRing.position.y = scanY;
      scanRing.visible = !focusedOrganRef.current && viewModeRef.current !== 'isolate';
      scanRingMat.opacity = 0.16 * Math.sin(((scanY - 0.05) / 0.88) * Math.PI);

      // Update cross-section clipping plane (maps sliceY [0..1] to organ Y range)
      const focused = focusedOrganRef.current;
      if (focused && sliceYRef.current < 0.99) {
        const spec = ORGAN_MODELS.find((m) => m.key === focused);
        const yCenter = spec ? spec.target[1] : 0.5;
        clipPlane.constant = yCenter - 0.14 + sliceYRef.current * 0.28;
      } else {
        clipPlane.constant = 2.0;
      }

      // Update skin Fresnel shader
      if (skinMaterial && skinGroup) {
        skinMaterial.uniforms.uTime.value = t;
        const hideSkin = viewModeRef.current === 'isolate' || Boolean(focused);
        skinGroup.visible = !hideSkin || skinOpacityRef.current > 0.01;
        skinMaterial.uniforms.uOpacity.value = hideSkin
          ? skinOpacityRef.current * 0.18
          : skinOpacityRef.current;
      }

      // Heartbeat animation (realistic lub-dub)
      if (heartGroup) {
        const beatPhase = (t * 1.15) % 1.0;
        const pulse =
          beatPhase < 0.12
            ? Math.sin((beatPhase / 0.12) * Math.PI) * 0.045
            : beatPhase > 0.20 && beatPhase < 0.34
            ? Math.sin(((beatPhase - 0.20) / 0.14) * Math.PI) * 0.03
            : 0;
        const s = 1 + pulse;
        heartGroup.scale.set(s, s, s);
        heartGroup.visible = viewModeRef.current !== 'isolate' && !focused;
      }

      // Update each organ's physical material based on tropism severity, selection, hover, and mode
      const currentOrgans = organsRef.current;
      const mode = viewModeRef.current;
      const hovered = hoveredOrganRef.current;
      const sel = selectedOrganRef.current;

      for (const spec of ORGAN_MODELS) {
        const mats = organMaterials.get(spec.key);
        const grp = organGroups.get(spec.key);
        if (!mats || !grp) continue;

        const orgData = currentOrgans.find((o) => o.organ === spec.key);
        const score = orgData?.mutant_score ?? 40;
        const delta = orgData?.delta_pct ?? 0;
        const sevCol = getSeverityColor(score, delta);
        const isSel = sel === spec.key;
        const isFocused = focused === spec.key;
        const isHov = hovered === spec.key;
        const isDimmed = (focused !== null && !isFocused) || (mode === 'isolate' && !isSel);

        // Gentle breathing / threat pulse
        const threatIntensity = Math.max(0.15, Math.min(1.0, score / 100));
        const pulseWave = 0.5 + 0.5 * Math.sin(t * (2.2 + threatIntensity * 2.5));

        if (isFocused || isSel) {
          focusPointLight.position.set(spec.target[0], spec.target[1], spec.target[2] + 0.28);
          focusPointLight.color.copy(sevCol);
        }

        mats.forEach((mat) => {
          if (mode === 'thermal') {
            mat.color.copy(sevCol);
            mat.emissive.copy(sevCol);
            mat.emissiveIntensity = isDimmed
              ? 0.04
              : 0.45 + threatIntensity * 0.65 * (0.65 + 0.35 * pulseWave) + (isHov ? 0.35 : 0);
          } else {
            // Realistic anatomical shading blended with severity
            const base = new THREE.Color(spec.baseColor).lerp(sevCol, 0.68);
            mat.color.copy(base);
            mat.emissive.copy(sevCol);
            mat.emissiveIntensity = isDimmed
              ? 0.03
              : (isFocused || isSel ? 0.38 : 0.18) +
                threatIntensity * 0.34 * pulseWave +
                (isHov ? 0.3 : 0);
          }

          mat.opacity = isDimmed ? 0.09 : isFocused ? 0.98 : 0.92;
          mat.depthWrite = !isDimmed;
          mat.wireframe = false;
        });
      }

      // Animate pathogen trafficking particles
      particleGroup.visible = showParticlesRef.current && !focused && mode !== 'isolate';
      if (particleGroup.visible) {
        particleEntries.forEach((p) => {
          const targetOrg = currentOrgans.find((o) => o.organ === p.toOrgan);
          const score = targetOrg?.mutant_score ?? 45;
          const delta = targetOrg?.delta_pct ?? 0;
          const speed = 0.14 + (score / 100) * 0.28;
          const u = (p.offset + t * speed) % 1.0;
          p.curve.getPointAt(u, p.mesh.position);
          const col = getSeverityColor(score, delta);
          (p.mesh.material as THREE.MeshBasicMaterial).color.copy(col);
        });
      }

      renderer.render(scene, camera);
    };

    animate();

    return () => {
      disposed = true;
      cancelAnimationFrame(animId);
      resizeObserver.disconnect();
      controls.removeEventListener('start', stopTransition);
      controls.dispose();
      renderer.domElement.removeEventListener('pointermove', handlePointerMove);
      renderer.domElement.removeEventListener('pointerdown', handlePointerDown);
      renderer.domElement.removeEventListener('pointerup', handlePointerUp);
      renderer.domElement.removeEventListener('pointerleave', handlePointerLeave);
      envTex.dispose();
      pmrem.dispose();
      renderer.dispose();
    };
  }, []);

  const hoveredOrganData = hoverInfo ? organs.find((o) => o.organ === hoverInfo.organ) : null;
  const focusedOrganData = focusedOrgan ? organs.find((o) => o.organ === focusedOrgan) : null;

  return (
    <div
      className={`relative rounded-2xl bg-[#06070A] border border-white/[0.08] overflow-hidden flex flex-col transition-all ${
        isExpanded ? 'fixed inset-4 z-50 shadow-2xl shadow-black/80' : 'h-[580px]'
      }`}
    >
      {/* 3D WebGL Canvas Mount */}
      <div ref={containerRef} className="w-full h-full" />

      {/* Loading Progress HUD */}
      {loadedCount < totalModels && (
        <div className="pointer-events-none absolute top-14 left-1/2 -translate-x-1/2 z-20 flex items-center gap-2.5 rounded-full bg-[#0B0C10]/90 border border-teal-400/30 backdrop-blur-xl px-3.5 py-1.5 text-[11px] font-mono text-teal-300">
          <span className="w-2 h-2 rounded-full bg-teal-400 animate-ping" />
          <span>
            Streaming NIH HRA 3D Anatomy ({loadedCount}/{totalModels})
          </span>
        </div>
      )}

      {/* Top-Left HUD: Render Mode Selector */}
      <div className="absolute top-3 left-3 z-10 flex flex-wrap items-center gap-1.5">
        <div className="flex items-center rounded-xl bg-[#0B0C10]/85 border border-white/[0.08] backdrop-blur-xl p-0.5">
          <button
            type="button"
            onClick={() => setViewMode('xray')}
            className={`flex items-center gap-1 px-2.5 py-1 rounded-lg text-[10px] font-mono uppercase tracking-wider transition-all ${
              viewMode === 'xray'
                ? 'bg-teal-400/15 text-teal-300 border border-teal-400/35'
                : 'text-zinc-400 hover:text-zinc-200 border border-transparent'
            }`}
          >
            <Eye className="w-3 h-3" />
            X-Ray Glass
          </button>
          <button
            type="button"
            onClick={() => setViewMode('thermal')}
            className={`flex items-center gap-1 px-2.5 py-1 rounded-lg text-[10px] font-mono uppercase tracking-wider transition-all ${
              viewMode === 'thermal'
                ? 'bg-rose-500/15 text-rose-300 border border-rose-500/35'
                : 'text-zinc-400 hover:text-zinc-200 border border-transparent'
            }`}
          >
            <Flame className="w-3 h-3" />
            Thermal
          </button>
          <button
            type="button"
            onClick={() => setViewMode('isolate')}
            className={`flex items-center gap-1 px-2.5 py-1 rounded-lg text-[10px] font-mono uppercase tracking-wider transition-all ${
              viewMode === 'isolate'
                ? 'bg-amber-500/15 text-amber-300 border border-amber-500/35'
                : 'text-zinc-400 hover:text-zinc-200 border border-transparent'
            }`}
          >
            <Layers className="w-3 h-3" />
            Isolate
          </button>
        </div>
      </div>

      {/* Top-Right HUD: Camera & Utility Controls */}
      <div className="absolute top-3 right-3 z-10 flex items-center gap-1.5">
        <button
          type="button"
          onClick={() => setShowParticles((v) => !v)}
          title="Toggle Pathogen Dissemination Flow"
          className={`p-1.5 rounded-lg border backdrop-blur-xl transition-all active:scale-95 ${
            showParticles
              ? 'bg-teal-400/15 border-teal-400/35 text-teal-300'
              : 'bg-[#0B0C10]/85 border-white/[0.08] text-zinc-400 hover:text-zinc-200'
          }`}
        >
          <Sparkles className="w-3.5 h-3.5" />
        </button>
        <button
          type="button"
          onClick={() => setAutoRotate((v) => !v)}
          title="Toggle 360° Auto-Rotate"
          className={`p-1.5 rounded-lg border backdrop-blur-xl transition-all active:scale-95 ${
            autoRotate
              ? 'bg-teal-400/15 border-teal-400/35 text-teal-300'
              : 'bg-[#0B0C10]/85 border-white/[0.08] text-zinc-400 hover:text-zinc-200'
          }`}
        >
          <RotateCw className="w-3.5 h-3.5" />
        </button>
        <button
          type="button"
          onClick={() => {
            onResetFocus();
            desiredCamPosRef.current.copy(FULL_BODY_CAMERA);
            desiredTargetRef.current.copy(FULL_BODY_TARGET);
            isTransitioningRef.current = true;
          }}
          title="Reset Full-Body View"
          className="p-1.5 rounded-lg bg-[#0B0C10]/85 border border-white/[0.08] text-zinc-300 hover:text-white backdrop-blur-xl transition-all active:scale-95"
        >
          <RotateCcw className="w-3.5 h-3.5" />
        </button>
        <button
          type="button"
          onClick={() => setIsExpanded((v) => !v)}
          title={isExpanded ? 'Exit Fullscreen' : 'Expand 3D Atlas'}
          className="p-1.5 rounded-lg bg-[#0B0C10]/85 border border-white/[0.08] text-zinc-300 hover:text-white backdrop-blur-xl transition-all active:scale-95"
        >
          {isExpanded ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
        </button>
      </div>

      {/* Focused Organ Close-Up Banner */}
      {focusedOrgan && focusedOrganData && (
        <div className="absolute top-12 left-3 z-10 flex items-center gap-2 rounded-xl bg-[#0B0C10]/90 border border-teal-400/35 backdrop-blur-xl px-2.5 py-1.5">
          <Crosshair className="w-3.5 h-3.5 text-teal-400 animate-pulse" />
          <div className="text-[11px] font-mono">
            <span className="text-teal-300 font-semibold uppercase">{focusedOrganData.label}</span>
            <span className="text-zinc-400 ml-2">
              {focusedOrganData.mutant_score.toFixed(0)}/100 ({focusedOrganData.delta_pct >= 0 ? '+' : ''}
              {focusedOrganData.delta_pct}%)
            </span>
          </div>
          <button
            type="button"
            onClick={onResetFocus}
            className="ml-1 px-2 py-0.5 rounded bg-white/10 hover:bg-white/20 text-[10px] font-mono text-zinc-200 transition-colors"
          >
            Full Body
          </button>
        </div>
      )}

      {/* Floating 3D Hover Tooltip */}
      {hoverInfo && hoveredOrganData && (
        <div
          className="pointer-events-none absolute z-20 rounded-xl bg-[#0B0C10]/95 border border-teal-400/40 backdrop-blur-xl px-3 py-2 shadow-2xl max-w-[240px]"
          style={{
            left: Math.min(hoverInfo.x + 14, 280),
            top: Math.max(hoverInfo.y - 12, 48),
          }}
        >
          <div className="flex items-center justify-between gap-2 text-[11px] font-mono font-semibold text-zinc-100">
            <span>{hoveredOrganData.label}</span>
            <span
              className="tabular-nums"
              style={{ color: getSeverityHex(hoveredOrganData.mutant_score, hoveredOrganData.delta_pct) }}
            >
              {hoveredOrganData.mutant_score.toFixed(0)}/100
            </span>
          </div>
          <div className="text-[10px] font-mono text-teal-300/90 mt-0.5 truncate">
            Region: {hoverInfo.subpart}
          </div>
          <div className="flex items-center justify-between text-[10px] font-mono text-zinc-400 mt-1">
            <span>
              Shift:{' '}
              <span className={hoveredOrganData.delta_pct >= 0 ? 'text-rose-300' : 'text-emerald-300'}>
                {hoveredOrganData.delta_pct >= 0 ? '+' : ''}
                {hoveredOrganData.delta_pct}%
              </span>
            </span>
            {odeResult?.mutant_metrics?.[hoveredOrganData.organ]?.peak_log10 !== undefined && (
              <span>
                Peak {odeResult.mutant_metrics[hoveredOrganData.organ].peak_log10.toFixed(1)} log
              </span>
            )}
          </div>
          <div className="text-[9px] font-mono uppercase tracking-wider text-teal-400 mt-1">
            Click to zoom &amp; inspect pathology →
          </div>
        </div>
      )}

      {/* Bottom HUD: Quick Organ Focus Pills + Dermal Peel / Dissection Slice Sliders */}
      <div className="absolute bottom-3 left-3 right-3 z-10 flex flex-col gap-2">
        {/* Organ Quick-Jump Chips */}
        <div className="flex flex-wrap items-center gap-1.5">
          {organs.map((o) => {
            const hex = getSeverityHex(o.mutant_score, o.delta_pct);
            const active = selectedOrgan === o.organ;
            return (
              <button
                key={o.organ}
                type="button"
                onClick={() => onSelectOrgan(o.organ, true)}
                className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[10px] font-mono backdrop-blur-xl border transition-all active:scale-95 ${
                  active
                    ? 'bg-[#16181F]/95 border-teal-400/60 text-white shadow-[0_0_12px_rgba(45,212,191,0.18)]'
                    : 'bg-[#0B0C10]/85 border-white/[0.08] text-zinc-300 hover:border-white/25'
                }`}
              >
                <span className="w-2 h-2 rounded-full" style={{ backgroundColor: hex }} />
                <span className="uppercase font-semibold">{o.organ}</span>
                <span className="tabular-nums text-zinc-400">{o.mutant_score.toFixed(0)}</span>
              </button>
            );
          })}
        </div>

        {/* Dermal Shell Opacity or Cross-Section Dissection Slider */}
        <div className="flex items-center justify-between gap-3 rounded-xl bg-[#0B0C10]/85 border border-white/[0.08] backdrop-blur-xl px-3 py-2">
          {focusedOrgan ? (
            <label className="flex items-center gap-2 flex-1 text-[10px] font-mono text-zinc-300">
              <Scissors className="w-3.5 h-3.5 text-teal-400 shrink-0" />
              <span className="uppercase tracking-wider shrink-0">Dissection Slice</span>
              <input
                type="range"
                min={0.15}
                max={1.0}
                step={0.01}
                value={sliceY}
                onChange={(e) => setSliceY(parseFloat(e.target.value))}
                className="w-full instrument-slider cursor-pointer"
              />
              <span className="tabular-nums w-8 text-right text-teal-300">
                {Math.round(sliceY * 100)}%
              </span>
            </label>
          ) : (
            <label className="flex items-center gap-2 flex-1 text-[10px] font-mono text-zinc-300">
              <span className="uppercase tracking-wider shrink-0 text-zinc-400">Body Shell</span>
              <input
                type="range"
                min={0}
                max={0.65}
                step={0.01}
                value={skinOpacity}
                onChange={(e) => setSkinOpacity(parseFloat(e.target.value))}
                className="w-full instrument-slider cursor-pointer"
              />
              <span className="tabular-nums w-8 text-right text-teal-300">
                {Math.round((skinOpacity / 0.65) * 100)}%
              </span>
            </label>
          )}
          <span className="text-[9px] font-mono text-zinc-500 hidden sm:inline shrink-0">
            NIH HRA 3D • Drag to orbit • Scroll to zoom
          </span>
        </div>
      </div>
    </div>
  );
};

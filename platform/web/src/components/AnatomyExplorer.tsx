'use client';

import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import {
  Activity,
  Dna,
  Eye,
  Flame,
  Info,
  Layers,
  Maximize2,
  Minimize2,
  RotateCcw,
  RotateCw,
  Scissors,
  Search,
} from 'lucide-react';
import { api } from '@/lib/api';
import type { AnatomyTissuesResponse, OrganKey } from '@/lib/types';
import { EpistemicBadge, ProvenanceBadge } from './EpistemicBadge';
import { PlotlyChart } from './PlotlyChart';

type ViewMode = 'xray' | 'thermal' | 'isolate';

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
    cameraPos: [0.16, 0.7, 0.3],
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
    cameraPos: [-0.22, 0.39, 0.4],
    target: [-0.04, 0.37, 0.01],
  },
  {
    key: 'lung',
    url: '/models/lung.glb',
    label: 'Pulmonary / Alveolar Lungs',
    baseColor: 0xf472b6,
    cameraPos: [0.18, 0.53, 0.52],
    target: [0.005, 0.5, 0.0],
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

const FULL_BODY_CAMERA = new THREE.Vector3(0.0, 0.5, 1.38);
const FULL_BODY_TARGET = new THREE.Vector3(0.0, 0.46, 0.0);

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

/** Smooth continuous scientific colormap for normalized expression t in [0, 1]. */
function expressionRampColor(t: number): THREE.Color {
  const clamped = Math.max(0, Math.min(1, t));
  const c0 = new THREE.Color('#0f766e'); // deep teal (low)
  const c1 = new THREE.Color('#06b6d4'); // cyan
  const c2 = new THREE.Color('#f59e0b'); // amber (elevated)
  const c3 = new THREE.Color('#f43f5e'); // rose-crimson (peak)
  if (clamped < 0.33) {
    return c0.clone().lerp(c1, clamped / 0.33);
  }
  if (clamped < 0.66) {
    return c1.clone().lerp(c2, (clamped - 0.33) / 0.33);
  }
  return c2.clone().lerp(c3, (clamped - 0.66) / 0.34);
}

function expressionRampHex(t: number): string {
  return `#${expressionRampColor(t).getHexString()}`;
}

export const AnatomyExplorer: React.FC = () => {
  const containerRef = useRef<HTMLDivElement | null>(null);

  const [atlas, setAtlas] = useState<AnatomyTissuesResponse | null>(null);
  const [loadingAtlas, setLoadingAtlas] = useState(true);
  const [atlasError, setAtlasError] = useState<string | null>(null);

  const [selectedGene, setSelectedGene] = useState<string>('ACE2');
  const [selectedOrgan, setSelectedOrgan] = useState<OrganKey>('lung');
  const [focusedOrgan, setFocusedOrgan] = useState<OrganKey | null>(null);
  const [viewMode, setViewMode] = useState<ViewMode>('thermal');
  const [skinOpacity, setSkinOpacity] = useState<number>(0.24);
  const [autoRotate, setAutoRotate] = useState<boolean>(false);
  const [sliceY, setSliceY] = useState<number>(1.0);
  const [isExpanded, setIsExpanded] = useState<boolean>(false);
  const [loadedCount, setLoadedCount] = useState<number>(0);
  const [barMode, setBarMode] = useState<'by_gene' | 'by_organ'>('by_gene');
  const [geneSearch, setGeneSearch] = useState('');
  const [substructures, setSubstructures] = useState<Record<string, string[]>>({});

  const [hoverInfo, setHoverInfo] = useState<{
    organ: OrganKey;
    subpart: string;
    x: number;
    y: number;
  } | null>(null);

  const totalModels = 7;

  // Fetch /api/v1/anatomy/tissues
  useEffect(() => {
    let cancelled = false;
    setLoadingAtlas(true);
    api
      .getAnatomyTissues()
      .then((res) => {
        if (!cancelled) {
          setAtlas(res);
          if (res.genes?.length && !res.genes.some((g) => g.symbol === 'ACE2')) {
            setSelectedGene(res.genes[0].symbol);
          }
        }
      })
      .catch((err) => {
        if (!cancelled) setAtlasError(err?.message || 'Failed to load tissue expression atlas');
      })
      .finally(() => {
        if (!cancelled) setLoadingAtlas(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Compute per-organ nTPM and normalized [0..1] intensity for selected gene
  const organExpressionMap = useMemo(() => {
    const raw: Record<OrganKey, number> = {
      nasal: 0,
      lung: 0,
      gut: 0,
      cns: 0,
      liver: 0,
    };
    if (!atlas) return { raw, norm: raw, maxVal: 1 };

    let maxVal = 0.001;
    for (const o of atlas.organs) {
      const val =
        selectedGene === 'PANEL_MEAN'
          ? o.mean_panel_ntpm
          : o.expression_ntpm?.[selectedGene] ?? 0;
      raw[o.organ] = val;
      if (val > maxVal) maxVal = val;
    }

    // Use log1p normalization so high-dynamic-range HPA nTPM values stay visually expressive
    const logMax = Math.log1p(maxVal);
    const norm: Record<OrganKey, number> = {
      nasal: Math.log1p(raw.nasal) / Math.max(logMax, 1e-6),
      lung: Math.log1p(raw.lung) / Math.max(logMax, 1e-6),
      gut: Math.log1p(raw.gut) / Math.max(logMax, 1e-6),
      cns: Math.log1p(raw.cns) / Math.max(logMax, 1e-6),
      liver: Math.log1p(raw.liver) / Math.max(logMax, 1e-6),
    };
    return { raw, norm, maxVal };
  }, [atlas, selectedGene]);

  // Refs to stream React state into Three.js animation loop without rebuilding WebGL scene
  const exprNormRef = useRef(organExpressionMap.norm);
  exprNormRef.current = organExpressionMap.norm;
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

  const desiredCamPosRef = useRef<THREE.Vector3>(FULL_BODY_CAMERA.clone());
  const desiredTargetRef = useRef<THREE.Vector3>(FULL_BODY_TARGET.clone());
  const isTransitioningRef = useRef<boolean>(false);
  const hoveredOrganRef = useRef<OrganKey | null>(null);

  // Smooth camera fly-to when focusedOrgan changes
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

  // Three.js WebGL scene setup (exact NIH HRA geometry coordinates & Fresnel shell)
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const width = container.clientWidth || 540;
    const height = container.clientHeight || 560;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#050811');
    scene.fog = new THREE.FogExp2('#050811', 0.24);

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

    const pmrem = new THREE.PMREMGenerator(renderer);
    const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envTex;

    // 3-point surgical instrumentation lighting rig
    scene.add(new THREE.HemisphereLight(0x94d2ff, 0x0b1120, 0.85));

    const keyLight = new THREE.DirectionalLight(0xe0f2fe, 2.2);
    keyLight.position.set(1.8, 2.2, 2.4);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x06b6d4, 1.8);
    rimLight.position.set(-2.2, 1.2, -1.6);
    scene.add(rimLight);

    const warmFill = new THREE.DirectionalLight(0xfda4af, 0.72);
    warmFill.position.set(1.2, -0.5, 1.5);
    scene.add(warmFill);

    const focusPointLight = new THREE.PointLight(0x22d3ee, 1.25, 1.4);
    focusPointLight.position.set(0, 0.5, 0.35);
    scene.add(focusPointLight);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.copy(FULL_BODY_TARGET);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.minDistance = 0.2;
    controls.maxDistance = 2.6;
    controls.maxPolarAngle = Math.PI * 0.88;
    controls.minPolarAngle = Math.PI * 0.12;
    controls.update();

    const stopTransition = () => {
      isTransitioningRef.current = false;
    };
    controls.addEventListener('start', stopTransition);

    // Cross-section clipping plane
    const clipPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 2.0);

    // Holographic calibration plinth rings
    const platformGroup = new THREE.Group();
    const ring1 = new THREE.Mesh(
      new THREE.RingGeometry(0.32, 0.332, 72),
      new THREE.MeshBasicMaterial({
        color: 0x06b6d4,
        transparent: true,
        opacity: 0.25,
        side: THREE.DoubleSide,
      })
    );
    ring1.rotation.x = -Math.PI / 2;
    ring1.position.y = -0.02;
    platformGroup.add(ring1);

    const ring2 = new THREE.Mesh(
      new THREE.RingGeometry(0.44, 0.446, 72),
      new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.14,
        side: THREE.DoubleSide,
      })
    );
    ring2.rotation.x = -Math.PI / 2;
    ring2.position.y = -0.02;
    platformGroup.add(ring2);

    const gridHelper = new THREE.PolarGridHelper(0.46, 12, 6, 64, 0x0e7490, 0x0f172a);
    gridHelper.position.y = -0.022;
    (gridHelper.material as THREE.Material).transparent = true;
    (gridHelper.material as THREE.Material).opacity = 0.22;
    platformGroup.add(gridHelper);
    scene.add(platformGroup);

    // Subtle bio-scan vertical plane ring
    const scanRingMat = new THREE.MeshBasicMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.16,
      side: THREE.DoubleSide,
    });
    const scanRing = new THREE.Mesh(new THREE.RingGeometry(0.27, 0.285, 64), scanRingMat);
    scanRing.rotation.x = -Math.PI / 2;
    scene.add(scanRing);

    const organGroups = new Map<OrganKey, THREE.Group>();
    const organMaterials = new Map<OrganKey, THREE.MeshPhysicalMaterial[]>();
    const interactableMeshes: THREE.Mesh[] = [];
    let skinMaterial: THREE.ShaderMaterial | null = null;
    let skinGroup: THREE.Group | null = null;
    let heartGroup: THREE.Group | null = null;
    let disposed = false;

    const loader = new GLTFLoader();

    // Load 5 interactive NIH HRA organ assemblies
    ORGAN_MODELS.forEach((spec) => {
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
          setSubstructures((prev) => ({
            ...prev,
            [spec.key]: Array.from(subNames).slice(0, 12),
          }));
        },
        undefined,
        () => {
          if (!disposed) setLoadedCount((c) => c + 1);
        }
      );
    });

    // Reference Heart (anatomical context with subtle lub-dub pulse)
    loader.load(
      '/models/heart.glb',
      (gltf) => {
        if (disposed) return;
        const g = gltf.scene;
        const box = new THREE.Box3().setFromObject(g);
        const center = box.getCenter(new THREE.Vector3());
        const pivot = new THREE.Group();
        pivot.position.copy(center);
        g.position.sub(center);
        g.traverse((obj) => {
          if ((obj as THREE.Mesh).isMesh) {
            (obj as THREE.Mesh).material = new THREE.MeshPhysicalMaterial({
              color: new THREE.Color('#9f1239'),
              emissive: new THREE.Color('#881337'),
              emissiveIntensity: 0.16,
              roughness: 0.35,
              clearcoat: 0.4,
              transparent: true,
              opacity: 0.38,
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

    // Visible Human Body Shell with Fresnel Glass Shader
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
              float scan = 0.5 + 0.5 * sin(vWorldY * 95.0 - uTime * 2.2);
              vec3 col = mix(uColor * 0.45, uRimColor, fresnel) + uRimColor * scan * 0.04;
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

    // Raycast hover & click
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downPos = { x: 0, y: 0 };

    const getHit = (e: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(interactableMeshes, false);
      return { hit: hits.length > 0 ? hits[0] : null, rect };
    };

    const onPointerMove = (e: PointerEvent) => {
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

    const onPointerDown = (e: PointerEvent) => {
      downPos = { x: e.clientX, y: e.clientY };
    };

    const onPointerUp = (e: PointerEvent) => {
      if (Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y) > 6) return;
      const { hit } = getHit(e);
      if (hit && hit.object.userData?.organKey) {
        const organ = hit.object.userData.organKey as OrganKey;
        setSelectedOrgan(organ);
        setFocusedOrgan(organ);
      }
    };

    const onPointerLeave = () => {
      hoveredOrganRef.current = null;
      setHoverInfo(null);
    };

    renderer.domElement.addEventListener('pointermove', onPointerMove);
    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointerup', onPointerUp);
    renderer.domElement.addEventListener('pointerleave', onPointerLeave);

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

    const clock = new THREE.Clock();
    let animId = 0;

    const animate = () => {
      if (disposed) return;
      animId = requestAnimationFrame(animate);
      const t = clock.getElapsedTime();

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

      const scanY = 0.05 + ((t * 0.14) % 0.88);
      scanRing.position.y = scanY;
      scanRing.visible = !focusedOrganRef.current && viewModeRef.current !== 'isolate';
      scanRingMat.opacity = 0.15 * Math.sin(((scanY - 0.05) / 0.88) * Math.PI);

      const focused = focusedOrganRef.current;
      if (focused && sliceYRef.current < 0.99) {
        const spec = ORGAN_MODELS.find((m) => m.key === focused);
        const yCenter = spec ? spec.target[1] : 0.5;
        clipPlane.constant = yCenter - 0.14 + sliceYRef.current * 0.28;
      } else {
        clipPlane.constant = 2.0;
      }

      if (skinMaterial && skinGroup) {
        skinMaterial.uniforms.uTime.value = t;
        const hideSkin = viewModeRef.current === 'isolate' || Boolean(focused);
        skinGroup.visible = !hideSkin || skinOpacityRef.current > 0.01;
        skinMaterial.uniforms.uOpacity.value = hideSkin
          ? skinOpacityRef.current * 0.18
          : skinOpacityRef.current;
      }

      if (heartGroup) {
        const beatPhase = (t * 1.1) % 1.0;
        const pulse =
          beatPhase < 0.12
            ? Math.sin((beatPhase / 0.12) * Math.PI) * 0.04
            : beatPhase > 0.2 && beatPhase < 0.34
            ? Math.sin(((beatPhase - 0.2) / 0.14) * Math.PI) * 0.025
            : 0;
        const s = 1 + pulse;
        heartGroup.scale.set(s, s, s);
        heartGroup.visible = viewModeRef.current !== 'isolate' && !focused;
      }

      const normExpr = exprNormRef.current;
      const mode = viewModeRef.current;
      const hovered = hoveredOrganRef.current;
      const sel = selectedOrganRef.current;

      for (const spec of ORGAN_MODELS) {
        const mats = organMaterials.get(spec.key);
        if (!mats) continue;

        const exprT = normExpr[spec.key] ?? 0.2;
        const rampCol = expressionRampColor(exprT);
        const isSel = sel === spec.key;
        const isFocused = focused === spec.key;
        const isHov = hovered === spec.key;
        const isDimmed = (focused !== null && !isFocused) || (mode === 'isolate' && !isSel);
        const pulseWave = 0.5 + 0.5 * Math.sin(t * (2.0 + exprT * 2.2));

        if (isFocused || isSel) {
          focusPointLight.position.set(spec.target[0], spec.target[1], spec.target[2] + 0.28);
          focusPointLight.color.copy(rampCol);
        }

        mats.forEach((mat) => {
          if (mode === 'thermal') {
            mat.color.copy(rampCol);
            mat.emissive.copy(rampCol);
            mat.emissiveIntensity = isDimmed
              ? 0.04
              : 0.38 + exprT * 0.68 * (0.7 + 0.3 * pulseWave) + (isHov ? 0.32 : 0);
          } else {
            const base = new THREE.Color(spec.baseColor).lerp(rampCol, 0.52);
            mat.color.copy(base);
            mat.emissive.copy(rampCol);
            mat.emissiveIntensity = isDimmed
              ? 0.03
              : (isFocused || isSel ? 0.34 : 0.16) + exprT * 0.32 * pulseWave + (isHov ? 0.28 : 0);
          }
          mat.opacity = isDimmed ? 0.09 : isFocused ? 0.98 : 0.92;
          mat.depthWrite = !isDimmed;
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
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      renderer.domElement.removeEventListener('pointerleave', onPointerLeave);
      envTex.dispose();
      pmrem.dispose();
      renderer.dispose();
    };
  }, []);

  // Build Organ Expression Bar Chart (Plotly)
  const barFigure = useMemo(() => {
    if (!atlas) return null;
    if (barMode === 'by_gene') {
      const labels = atlas.organs.map((o) => o.label.split('/')[0].trim());
      const values = atlas.organs.map((o) =>
        selectedGene === 'PANEL_MEAN' ? o.mean_panel_ntpm : o.expression_ntpm[selectedGene] ?? 0
      );
      const colors = atlas.organs.map((o) => expressionRampHex(organExpressionMap.norm[o.organ]));
      return {
        data: [
          {
            type: 'bar',
            x: labels,
            y: values,
            marker: { color: colors, line: { color: 'rgba(255,255,255,0.2)', width: 1 } },
            hovertemplate: '<b>%{x}</b><br>Expression: %{y:.1f} nTPM<extra></extra>',
          },
        ],
        layout: {
          title: {
            text:
              selectedGene === 'PANEL_MEAN'
                ? 'Mean 13-Gene Panel Expression across Organs (nTPM)'
                : `${selectedGene} Baseline Expression across Anatomical Regions (nTPM)`,
            font: { size: 12, color: '#e2e8f0' },
          },
          yaxis: { title: 'nTPM (HPA v23 / GTEx v8)' },
          margin: { l: 55, r: 20, t: 42, b: 56 },
        },
      };
    }

    const organItem = atlas.organs.find((o) => o.organ === selectedOrgan);
    if (!organItem) return null;
    const entries = Object.entries(organItem.expression_ntpm).sort((a, b) => b[1] - a[1]);
    return {
      data: [
        {
          type: 'bar',
          x: entries.map(([g]) => g),
          y: entries.map(([, v]) => v),
          marker: {
            color: entries.map(([g]) => (g === selectedGene ? '#f43f5e' : '#22d3ee')),
          },
          hovertemplate: '<b>%{x}</b><br>%{y:.1f} nTPM<extra></extra>',
        },
      ],
      layout: {
        title: {
          text: `${organItem.label} — Full 13-Gene Expression Profile (nTPM)`,
          font: { size: 12, color: '#e2e8f0' },
        },
        yaxis: { title: 'nTPM' },
        margin: { l: 55, r: 20, t: 42, b: 56 },
      },
    };
  }, [atlas, barMode, selectedGene, selectedOrgan, organExpressionMap.norm]);

  const activeOrganData = atlas?.organs.find((o) => o.organ === selectedOrgan) || null;
  const hoveredOrganData = hoverInfo ? atlas?.organs.find((o) => o.organ === hoverInfo.organ) : null;

  const filteredGenes = useMemo(() => {
    const list = atlas?.genes || [];
    const q = geneSearch.trim().toLowerCase();
    if (!q) return list;
    return list.filter(
      (g) =>
        g.symbol.toLowerCase().includes(q) ||
        g.full_name.toLowerCase().includes(q) ||
        g.function.toLowerCase().includes(q)
    );
  }, [atlas, geneSearch]);

  return (
    <div className="space-y-4 workspace-enter">
      {/* Header Row */}
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-[10px] font-mono uppercase tracking-[0.18em] text-teal-400">
              Three.js NIH HuBMAP HRA + HPA v23 / GTEx v8 Atlas
            </span>
            <EpistemicBadge status={atlas?.epistemic_status || 'LITERATURE_REPORTED'} />
            <ProvenanceBadge
              source="NIH HuBMAP HRA 3D"
              license="CC BY 4.0"
              url="https://humanatlas.io/3d-reference-library"
            />
            <ProvenanceBadge
              source="HPA v23 / GTEx v8"
              license="CC BY-SA 3.0"
              url="https://www.proteinatlas.org/"
            />
          </div>
          <h1 className="font-serif text-3xl text-slate-50 tracking-tight mt-1">
            3D Human Anatomy &amp; Reference Tissue Expression Explorer
          </h1>
        </div>

        {/* Active Gene Pill Switcher */}
        <div className="flex items-center gap-2">
          <span className="text-[10px] font-mono uppercase text-slate-400">3D Thermal Map Gene:</span>
          <select
            value={selectedGene}
            onChange={(e) => setSelectedGene(e.target.value)}
            className="px-3 py-1.5 rounded-xl bg-[#0c101b] border border-cyan-400/40 text-xs font-mono font-semibold text-cyan-200 outline-none focus:border-cyan-300"
          >
            <option value="PANEL_MEAN">PANEL MEAN (13 Genes)</option>
            {(atlas?.genes || []).map((g) => (
              <option key={g.symbol} value={g.symbol}>
                {g.symbol} — {g.full_name.slice(0, 32)}
              </option>
            ))}
          </select>
        </div>
      </div>

      {atlasError && (
        <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/25 text-xs font-mono text-rose-300">
          {atlasError}
        </div>
      )}

      {/* Main Split: 3D Three.js Anatomy Viewport + Interactive Plotly Atlas */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        {/* Left: Three.js 3D Anatomy Canvas */}
        <div className="xl:col-span-6 space-y-3">
          <div
            className={`relative rounded-2xl bg-[#050811] border border-white/[0.08] overflow-hidden flex flex-col transition-all ${
              isExpanded ? 'fixed inset-4 z-50 shadow-2xl shadow-black/90' : 'h-[580px]'
            }`}
          >
            <div ref={containerRef} className="w-full h-full" />

            {/* Model Streaming Pill */}
            {loadedCount < totalModels && (
              <div className="pointer-events-none absolute top-14 left-1/2 -translate-x-1/2 z-20 flex items-center gap-2 rounded-full hud-glass border-cyan-400/35 px-3.5 py-1.5 text-[11px] font-mono text-cyan-300">
                <span className="w-2 h-2 rounded-full bg-cyan-400 animate-ping" />
                <span>
                  Streaming NIH HRA 3D GLB Models ({loadedCount}/{totalModels})
                </span>
              </div>
            )}

            {/* Top Frosted HUD Controls */}
            <div className="absolute top-3 left-3 right-3 z-10 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
              <div className="pointer-events-auto hud-glass rounded-xl p-1 flex items-center gap-1">
                {(
                  [
                    { id: 'thermal', label: 'Expression', icon: Flame },
                    { id: 'xray', label: 'X-Ray', icon: Eye },
                    { id: 'isolate', label: 'Isolate', icon: Layers },
                  ] as const
                ).map((m) => {
                  const Icon = m.icon;
                  return (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => setViewMode(m.id)}
                      className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[10px] font-mono uppercase transition-all ${
                        viewMode === m.id
                          ? 'bg-cyan-500/18 text-cyan-200 border border-cyan-400/40'
                          : 'text-slate-400 hover:text-slate-100 border border-transparent'
                      }`}
                    >
                      <Icon className="w-3 h-3" />
                      {m.label}
                    </button>
                  );
                })}
              </div>

              <div className="pointer-events-auto hud-glass rounded-xl p-1 flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => setAutoRotate((v) => !v)}
                  title="Toggle Auto-Rotate"
                  className={`p-1.5 rounded-lg border transition-colors ${
                    autoRotate
                      ? 'bg-cyan-500/18 text-cyan-300 border-cyan-400/35'
                      : 'text-slate-400 hover:text-slate-100 border-transparent'
                  }`}
                >
                  <RotateCw className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => setFocusedOrgan(null)}
                  title="Reset Full-Body View"
                  className="inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[10px] font-mono text-slate-300 hover:text-white hover:bg-white/[0.08]"
                >
                  <RotateCcw className="w-3 h-3" />
                  Reset
                </button>
                <button
                  type="button"
                  onClick={() => setIsExpanded((v) => !v)}
                  title="Toggle Fullscreen"
                  className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-white/[0.08]"
                >
                  {isExpanded ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
                </button>
              </div>
            </div>

            {/* Hover Raycast Tooltip */}
            {hoverInfo && hoveredOrganData && (
              <div
                className="pointer-events-none absolute z-30 hud-glass rounded-xl px-3 py-2 border-cyan-400/35 max-w-[230px]"
                style={{
                  left: Math.min(hoverInfo.x + 14, 320),
                  top: Math.max(hoverInfo.y - 16, 56),
                }}
              >
                <div className="text-[10px] font-mono uppercase text-cyan-300">
                  {hoveredOrganData.label}
                </div>
                <div className="text-[11px] text-slate-200 font-medium mt-0.5 truncate">
                  {hoverInfo.subpart}
                </div>
                <div className="mt-1 pt-1 border-t border-white/[0.08] flex items-center justify-between text-[10px] font-mono tabular-nums">
                  <span className="text-slate-400">{selectedGene}:</span>
                  <span className="text-amber-300 font-semibold">
                    {organExpressionMap.raw[hoverInfo.organ].toFixed(1)} nTPM
                  </span>
                </div>
              </div>
            )}

            {/* Bottom Controls: Fresnel Shell Opacity, Cross-Section Slicer & Thermal Ramp Legend */}
            <div className="absolute bottom-3 left-3 right-3 z-10 flex flex-wrap items-end justify-between gap-2 pointer-events-none">
              <div className="pointer-events-auto hud-glass rounded-xl px-3 py-2 space-y-1.5 min-w-[205px]">
                <div className="flex items-center justify-between text-[10px] font-mono">
                  <span className="text-slate-400 uppercase">Fresnel Body Shell</span>
                  <span className="text-cyan-300 tabular-nums">{Math.round(skinOpacity * 100)}%</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={0.65}
                  step={0.02}
                  value={skinOpacity}
                  onChange={(e) => setSkinOpacity(Number(e.target.value))}
                  className="w-full lab-slider"
                />

                {focusedOrgan && (
                  <div className="pt-1 border-t border-white/[0.06] space-y-1">
                    <div className="flex items-center justify-between text-[10px] font-mono">
                      <span className="text-amber-300 flex items-center gap-1 uppercase">
                        <Scissors className="w-3 h-3" /> Cross-Section
                      </span>
                      <span className="text-amber-200 tabular-nums">{Math.round(sliceY * 100)}%</span>
                    </div>
                    <input
                      type="range"
                      min={0.15}
                      max={1.0}
                      step={0.01}
                      value={sliceY}
                      onChange={(e) => setSliceY(Number(e.target.value))}
                      className="w-full lab-slider"
                    />
                  </div>
                )}
              </div>

              {/* Expression Colorbar Legend */}
              <div className="pointer-events-auto hud-glass rounded-xl px-3 py-2 space-y-1">
                <div className="text-[10px] font-mono text-slate-300 flex items-center justify-between gap-3">
                  <span className="font-semibold text-cyan-300">{selectedGene}</span>
                  <span className="text-slate-400 tabular-nums">
                    0 → {organExpressionMap.maxVal.toFixed(0)} nTPM
                  </span>
                </div>
                <div
                  className="h-2 w-40 rounded-full border border-white/10"
                  style={{
                    background: 'linear-gradient(to right, #0f766e, #06b6d4, #f59e0b, #f43f5e)',
                  }}
                />
                <div className="text-[9px] font-mono text-slate-500">
                  Log1p thermal ramp • Click organ to fly-to
                </div>
              </div>
            </div>
          </div>

          {/* 5-Organ Camera Fly-To Strip */}
          <div className="grid grid-cols-5 gap-2">
            {ORGAN_MODELS.map((spec) => {
              const val = organExpressionMap.raw[spec.key];
              const isSel = selectedOrgan === spec.key;
              const isFocused = focusedOrgan === spec.key;
              return (
                <button
                  key={spec.key}
                  type="button"
                  onClick={() => {
                    setSelectedOrgan(spec.key);
                    setFocusedOrgan(isFocused ? null : spec.key);
                  }}
                  className={`p-2.5 rounded-xl border text-left transition-all active:scale-[0.98] ${
                    isFocused
                      ? 'bg-cyan-500/15 border-cyan-400/50'
                      : isSel
                      ? 'bg-[#111726] border-white/[0.16]'
                      : 'bg-[#0c101b]/90 border-white/[0.08] hover:border-white/[0.14]'
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-[10px] font-mono uppercase text-slate-400">{spec.key}</span>
                    <span
                      className="w-2 h-2 rounded-full"
                      style={{ backgroundColor: expressionRampHex(organExpressionMap.norm[spec.key]) }}
                    />
                  </div>
                  <div className="text-xs font-mono font-semibold text-slate-100 tabular-nums mt-1">
                    {val.toFixed(1)}
                  </div>
                  <div className="text-[9px] font-mono text-slate-500">nTPM</div>
                </button>
              );
            })}
          </div>
        </div>

        {/* Right: Interactive Plotly Heatmap + Organ Bar Chart + Selected Organ Details */}
        <div className="xl:col-span-6 space-y-4">
          {/* Plotly Gene × Tissue Expression Heatmap */}
          <div className="surface-panel rounded-2xl p-4 space-y-2">
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">
                  Reference Gene × Tissue Expression Heatmap (HPA v23 / GTEx v8)
                </h2>
                <p className="text-[11px] text-slate-400">
                  Click any cell to recolor the 3D anatomy by that gene and fly-to the tissue.
                </p>
              </div>
              <EpistemicBadge status="LITERATURE_REPORTED" compact />
            </div>

            {loadingAtlas ? (
              <div className="h-[310px] flex items-center justify-center text-xs font-mono text-cyan-400 animate-pulse">
                LOADING HPA/GTEX EXPRESSION MATRIX...
              </div>
            ) : atlas?.plotly_heatmap ? (
              <PlotlyChart
                figure={atlas.plotly_heatmap}
                height={320}
                onPointClick={(pt) => {
                  if (typeof pt.y === 'string') {
                    setSelectedGene(pt.y);
                  }
                  if (typeof pt.x === 'string' && atlas) {
                    const matched = atlas.organs.find((o) => o.label === pt.x);
                    if (matched) {
                      setSelectedOrgan(matched.organ);
                      setFocusedOrgan(matched.organ);
                    }
                  }
                }}
              />
            ) : null}
          </div>

          {/* Organ Expression Bar Chart */}
          <div className="surface-panel rounded-2xl p-4 space-y-2.5">
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <h2 className="text-sm font-semibold text-slate-100 flex items-center gap-2">
                <Activity className="w-4 h-4 text-teal-400" />
                Tissue Expression Distribution
              </h2>
              <div className="flex items-center gap-1 p-0.5 rounded-lg bg-[#070b15] border border-white/[0.08]">
                <button
                  type="button"
                  onClick={() => setBarMode('by_gene')}
                  className={`px-2 py-1 rounded-md text-[10px] font-mono ${
                    barMode === 'by_gene' ? 'bg-cyan-500/20 text-cyan-200' : 'text-slate-400'
                  }`}
                >
                  Gene across Organs
                </button>
                <button
                  type="button"
                  onClick={() => setBarMode('by_organ')}
                  className={`px-2 py-1 rounded-md text-[10px] font-mono ${
                    barMode === 'by_organ' ? 'bg-cyan-500/20 text-cyan-200' : 'text-slate-400'
                  }`}
                >
                  All Genes in {selectedOrgan.toUpperCase()}
                </button>
              </div>
            </div>

            {barFigure && <PlotlyChart figure={barFigure} height={240} />}

            {/* Selected Organ Substructures (extracted live from NIH HRA GLB meshes) */}
            {activeOrganData && (
              <div className="p-3 rounded-xl bg-[#070b15] border border-white/[0.06] space-y-2">
                <div className="flex items-center justify-between text-[11px] font-mono">
                  <span className="text-slate-200 font-semibold">{activeOrganData.label}</span>
                  <span className="text-slate-400 tabular-nums">
                    Panel Mean: {activeOrganData.mean_panel_ntpm.toFixed(1)} nTPM
                  </span>
                </div>
                {substructures[selectedOrgan]?.length ? (
                  <div className="flex flex-wrap gap-1">
                    {substructures[selectedOrgan].map((name) => (
                      <span
                        key={name}
                        className="px-2 py-0.5 rounded-md bg-white/[0.04] border border-white/[0.06] text-[10px] font-mono text-slate-300"
                      >
                        {name}
                      </span>
                    ))}
                  </div>
                ) : null}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Bottom Row: 13-Gene Functional Annotation Cards + Provenance & Disclaimer */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <div className="xl:col-span-8 surface-panel rounded-2xl p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Dna className="w-4 h-4 text-cyan-400" />
              <h2 className="text-sm font-semibold text-slate-100">
                13-Gene Reference Panel Annotations
              </h2>
            </div>
            <div className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-[#070b15] border border-white/[0.08]">
              <Search className="w-3.5 h-3.5 text-slate-400" />
              <input
                type="text"
                value={geneSearch}
                onChange={(e) => setGeneSearch(e.target.value)}
                placeholder="Search receptor/gene..."
                className="bg-transparent text-xs font-mono text-slate-200 placeholder-slate-500 outline-none w-44"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
            {filteredGenes.map((g) => {
              const active = selectedGene === g.symbol;
              const peakOrgan = atlas?.organs.reduce(
                (best, cur) =>
                  (cur.expression_ntpm[g.symbol] ?? 0) > (best.expression_ntpm[g.symbol] ?? -1)
                    ? cur
                    : best,
                atlas.organs[0]
              );
              const peakVal = peakOrgan?.expression_ntpm[g.symbol] ?? 0;

              return (
                <button
                  key={g.symbol}
                  type="button"
                  onClick={() => setSelectedGene(g.symbol)}
                  className={`p-3 rounded-xl border text-left transition-all ${
                    active
                      ? 'bg-cyan-500/12 border-cyan-400/45'
                      : 'bg-[#111726]/65 border-white/[0.06] hover:border-white/[0.15]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-xs font-semibold text-cyan-300">{g.symbol}</span>
                    {peakOrgan && (
                      <span className="font-mono text-[10px] text-amber-300 tabular-nums">
                        Peak: {peakOrgan.organ.toUpperCase()} ({peakVal.toFixed(0)})
                      </span>
                    )}
                  </div>
                  <div className="text-[11px] font-medium text-slate-200 mt-1 line-clamp-1">
                    {g.full_name}
                  </div>
                  <p className="text-[10px] text-slate-400 mt-1 line-clamp-2 leading-relaxed">
                    {g.function}
                  </p>
                </button>
              );
            })}
          </div>
        </div>

        {/* Provenance & Epistemic Boundary Card */}
        <div className="xl:col-span-4 surface-panel rounded-2xl p-4 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <span className="flex items-center gap-1.5 text-sm font-semibold text-slate-100">
              <Info className="w-4 h-4 text-amber-400" />
              Atlas Provenance &amp; Licensing
            </span>
            <EpistemicBadge status="LITERATURE_REPORTED" compact />
          </div>

          <div className="space-y-2">
            {(atlas?.provenance?.primary_sources || []).map((src) => (
              <a
                key={src.name}
                href={src.url}
                target="_blank"
                rel="noopener noreferrer"
                className="block p-2.5 rounded-xl bg-[#070b15] border border-white/[0.06] hover:border-cyan-400/35 transition-colors"
              >
                <div className="text-xs font-medium text-slate-100">{src.name}</div>
                <div className="text-[10px] font-mono text-cyan-300 mt-0.5">{src.license}</div>
              </a>
            ))}
          </div>

          <div className="p-3 rounded-xl bg-amber-500/8 border border-amber-500/25 text-[11px] text-amber-200/90 leading-relaxed">
            {atlas?.provenance?.validation_note ||
              'Expression values reflect public consensus baseline nTPM references (HPA v23 / GTEx v8) for exploratory anatomical visualization and require experimental validation before translational inference.'}
          </div>
        </div>
      </div>
    </div>
  );
};

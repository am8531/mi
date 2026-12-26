import { useEffect, useMemo, useRef } from 'react';
import { useFrame, useThree, type ThreeEvent } from '@react-three/fiber';
import * as THREE from 'three';
import {
  CAROUSEL_DAYLIGHT_VOID,
  CAROUSEL_INK,
  CAROUSEL_WINTER_SKY,
  createCarouselHalftoneMaterial,
  getAutumnGroundTexture,
  getAutumnLeafTexture,
  getCarouselOutlineMaterial,
  getCarouselSketchSunBoilFrames,
  getFootprintDecalTexture,
  getHollowSnowflakeTexture,
  getSakuraPetalTexture,
  getSketchStarTexture,
  getSpringGroundTexture,
  getSummerFireflyTexture,
  getSummerGroundTexture,
  getWinterSnowGroundTexture,
  resolveSeasonAtmosphereSpec,
  sharedCarouselUniforms,
} from './carouselMaterials';
import { getSoftContactShadowTexture } from './StudioMaterials';
import {
  CAROUSEL_DISC_RADIUS,
  CAROUSEL_WALKABLE_RADIUS,
  carouselLiveRef,
  carouselStore,
  useCarouselStore,
} from '../store/carouselStore';
import { worldStore } from '../store/worldStore';
import { worldEditStore } from '../store/worldEditStore';
import { miConfigRef } from '../config/miTuneConfig';
import { setAvatarWalkTarget, userAvatarState } from '../character/userAvatarState';
import { soundEngine } from '../audio/soundEngine';
import { miBrainRuntime } from '../brain/miBrainRuntime';

const NOOP_RAYCAST: THREE.Object3D['raycast'] = () => {};

// Pre-allocated scratch helpers outside useFrame (zero per-frame GC)
const _bgTarget = new THREE.Color(CAROUSEL_WINTER_SKY);
const _ambientTintTarget = new THREE.Color('#ffffff');
const _sunColorTarget = new THREE.Color('#ffffff');
const _discTintTarget = new THREE.Color('#f4f5f3');
const _dummy = new THREE.Object3D();

/**
 * Syncs Project Carousel sky/void background, zero-fog crisp horizon,
 * lighting, and shared warm-amber lantern uniforms across all 4 eras:
 *  - `ep12_winter` (default): Cool overcast `#D6D8D4` sky, snow patches, snowflakes, footprints
 *  - `daylight_void`: Stark pure off-white `#F6F5F0` void + sketchy ink sun
 *  - `white_void` (Ep 7): Pure `#F6F5F0` infinite blank void
 *  - `twilight`: Moody quiet indigo twilight `#272A3E` with bright warm amber lantern
 */
export function CarouselAtmosphere({ shadowsEnabled }: { shadowsEnabled: boolean }) {
  const { scene, gl } = useThree();
  const sunRef = useRef<THREE.DirectionalLight>(null);
  const hemiRef = useRef<THREE.HemisphereLight>(null);
  const bgCol = useMemo(() => new THREE.Color(CAROUSEL_WINTER_SKY), []);
  // Mobile/Android WebView GPUs sample 1024x1024 PCF shadow maps cleanly without 2048 texel shimmer
  const isMobileGpu = useMemo(
    () =>
      typeof window !== 'undefined' &&
      (window.innerWidth <= 900 ||
        'ontouchstart' in window ||
        /android|mobile/i.test(navigator.userAgent || '')),
    [],
  );
  const shadowMapRes: [number, number] = isMobileGpu ? [1024, 1024] : [2048, 2048];

  useEffect(() => {
    scene.background = bgCol;
    scene.fog = null;
    return () => {
      sharedCarouselUniforms.uLanternIntensity.value = 0;
    };
  }, [scene, bgCol]);

  useFrame((_, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    const alpha = 1 - Math.exp(-5.0 * dt);
    const era = carouselLiveRef.era;
    const isWhiteVoid = era === 'white_void';
    const isTwilight = !isWhiteVoid && (carouselLiveRef.twilightMode || era === 'twilight');
    const spec = resolveSeasonAtmosphereSpec(carouselLiveRef.season, isTwilight, isWhiteVoid);
    sharedCarouselUniforms.uPixelRatio.value = Math.max(1.0, Math.min(3.0, gl.getPixelRatio()));

    _bgTarget.set(spec.skyHex);
    _ambientTintTarget.set(spec.ambientTintHex);
    _sunColorTarget.set(spec.sunColorHex);

    if (scene.background instanceof THREE.Color) {
      scene.background.lerp(_bgTarget, alpha);
    }
    if (scene.fog !== null) {
      scene.fog = null;
    }

    sharedCarouselUniforms.uAmbientTint.value.lerp(_ambientTintTarget, alpha);
    sharedCarouselUniforms.uAmbientMix.value +=
      (spec.ambientMix - sharedCarouselUniforms.uAmbientMix.value) * alpha;

    // Sync live amber lantern position & glow to every halftone shader in the world
    const st = worldStore.getState();
    const lp = carouselLiveRef.lanternPos;
    sharedCarouselUniforms.uLanternPos.value.set(lp[0], lp[1], lp[2]);
    const desiredLantern =
      isWhiteVoid || !st.portableLanternLit
        ? 0
        : carouselLiveRef.lanternIntensity * spec.lanternBoost;
    sharedCarouselUniforms.uLanternIntensity.value +=
      (desiredLantern - sharedCarouselUniforms.uLanternIntensity.value) * alpha;

    if (sunRef.current) {
      sunRef.current.intensity += (spec.sunIntensity - sunRef.current.intensity) * alpha;
      sunRef.current.color.lerp(_sunColorTarget, alpha);
    }
    if (hemiRef.current) {
      hemiRef.current.intensity += (spec.hemiIntensity - hemiRef.current.intensity) * alpha;
    }
  });

  return (
    <>
      <hemisphereLight ref={hemiRef} args={['#ffffff', '#d8dbe2', 1.18]} />
      <directionalLight
        ref={sunRef}
        position={[-8.6, 10.2, 4.8]}
        intensity={1.25}
        color="#ffffff"
        castShadow={shadowsEnabled}
        shadow-mapSize={shadowMapRes}
        shadow-radius={isMobileGpu ? 1.8 : 2.2}
        shadow-camera-left={-11}
        shadow-camera-right={11}
        shadow-camera-top={11}
        shadow-camera-bottom={-11}
        shadow-camera-near={2.5}
        shadow-camera-far={28}
        shadow-bias={-0.0012}
        shadow-normalBias={0.048}
      />
    </>
  );
}

/**
 * Iconic Project Carousel Floating Circular White Disc (`r = 10.2m`)
 * with bold `#1E1D20` ink rim, snow-patched Ep 12 texture (or stark white daylight),
 * and live warm amber lantern falloff. Hidden in `white_void` (Ep 7).
 */
export function CarouselFloatingDisc() {
  const { era, season, twilightMode } = useCarouselStore();
  const winterTex = useMemo(() => getWinterSnowGroundTexture(), []);
  const springTex = useMemo(() => getSpringGroundTexture(), []);
  const summerTex = useMemo(() => getSummerGroundTexture(), []);
  const autumnTex = useMemo(() => getAutumnGroundTexture(), []);

  const discMat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        toneMapped: false,
        uniforms: {
          uMap: { value: winterTex },
          uTint: { value: new THREE.Color('#ffffff') },
          uLanternPos: sharedCarouselUniforms.uLanternPos,
          uLanternColor: sharedCarouselUniforms.uLanternColor,
          uLanternIntensity: sharedCarouselUniforms.uLanternIntensity,
        },
        vertexShader: /* glsl */ `
          varying vec2 vUv;
          varying vec3 vWorldPos;
          void main() {
            vUv = uv;
            vec4 wp = modelMatrix * vec4(position, 1.0);
            vWorldPos = wp.xyz;
            gl_Position = projectionMatrix * viewMatrix * wp;
          }
        `,
        fragmentShader: /* glsl */ `
          uniform sampler2D uMap;
          uniform vec3 uTint;
          uniform vec3 uLanternPos;
          uniform vec3 uLanternColor;
          uniform float uLanternIntensity;
          varying vec2 vUv;
          varying vec3 vWorldPos;
          void main() {
            vec3 col = texture2D(uMap, vUv).rgb * uTint;
            if (uLanternIntensity > 0.01) {
              vec2 d = vWorldPos.xz - uLanternPos.xz;
              float distSq = dot(d, d);
              float glow = exp(-distSq * 0.42) * uLanternIntensity * 0.28;
              col += uLanternColor * glow;
            }
            gl_FragColor = vec4(col, 1.0);
            #include <colorspace_fragment>
          }
        `,
      }),
    [winterTex],
  );

  useEffect(() => {
    return () => {
      discMat.dispose();
    };
  }, [discMat]);

  useEffect(() => {
    discMat.uniforms.uMap.value =
      season === 'spring'
        ? springTex
        : season === 'summer'
          ? summerTex
          : season === 'autumn'
            ? autumnTex
            : winterTex;
    const spec = resolveSeasonAtmosphereSpec(season, twilightMode || era === 'twilight', era === 'white_void');
    _discTintTarget.set(spec.discTintHex);
    discMat.uniforms.uTint.value.copy(_discTintTarget);
  }, [era, season, twilightMode, discMat, winterTex, springTex, summerTex, autumnTex]);

  const handleGroundClick = (e: ThreeEvent<MouseEvent>) => {
    if (worldEditStore.isEditMode()) return;
    const st = worldStore.getState();
    if (st.drawMode || st.isDraggingProp) return;
    if (performance.now() - worldStore.lastCharacterPointerAt < 350) return;
    if (performance.now() - worldStore.lastTripleTapAt < 650) return;
    if (e.delta > 5) return;
    e.stopPropagation();
    soundEngine.unlock();
    worldStore.selectProp(null);
    worldStore.setFocusTarget(null, { gaze: false });

    // When Walk With Yumi avatar mode is active, tapping the disc walks your avatar there!
    if (miConfigRef.current.avatar.avatarEnabled && userAvatarState.active) {
      setAvatarWalkTarget(e.point.x, e.point.z, CAROUSEL_WALKABLE_RADIUS);
      worldStore.triggerWalkRipple(e.point.x, e.point.z);
      soundEngine.playPaperPop();
      return;
    }

    worldStore.pokeGround(e.point.x, e.point.z);
    miBrainRuntime.recordTouchGesture('floor_tap', {
      worldPos: [e.point.x, 0, e.point.z],
    });
  };

  if (era === 'white_void') return null;

  return (
    <group name="carousel_floating_disc">
      {/* Main flat circular paper/snow disc */}
      <mesh
        position={[0, 0, 0]}
        rotation={[-Math.PI / 2, 0, 0]}
        material={discMat}
        onClick={handleGroundClick}
      >
        <circleGeometry args={[CAROUSEL_DISC_RADIUS, 96]} />
      </mesh>

      {/* Real-time soft directional cast shadow receiver overlay (polygonOffset prevents Android Z-fighting!) */}
      <mesh
        position={[0, 0.012, 0]}
        rotation={[-Math.PI / 2, 0, 0]}
        receiveShadow
        raycast={NOOP_RAYCAST}
        renderOrder={1}
      >
        <circleGeometry args={[CAROUSEL_DISC_RADIUS - 0.06, 96]} />
        <shadowMaterial
          transparent
          opacity={era === 'twilight' ? 0.28 : 0.18}
          color="#262e42"
          depthWrite={false}
          polygonOffset
          polygonOffsetFactor={-2}
          polygonOffsetUnits={-2}
        />
      </mesh>

      {/* Signature bold black-ink circular horizon rim */}
      <mesh position={[0, 0.014, 0]} rotation={[-Math.PI / 2, 0, 0]} raycast={NOOP_RAYCAST} renderOrder={2}>
        <ringGeometry args={[CAROUSEL_DISC_RADIUS - 0.075, CAROUSEL_DISC_RADIUS + 0.075, 96]} />
        <meshBasicMaterial
          color={CAROUSEL_INK}
          toneMapped={false}
          polygonOffset
          polygonOffsetFactor={-2}
          polygonOffsetUnits={-2}
        />
      </mesh>

      {/* Thin dark rim bevel beneath edge so elevated & low angles show the iconic dark lip */}
      <mesh position={[0, -0.14, 0]} raycast={NOOP_RAYCAST}>
        <cylinderGeometry args={[CAROUSEL_DISC_RADIUS + 0.04, CAROUSEL_DISC_RADIUS - 0.12, 0.26, 72, 1, true]} />
        <meshBasicMaterial color={CAROUSEL_INK} side={THREE.DoubleSide} toneMapped={false} />
      </mesh>
    </group>
  );
}

/**
 * Sparse flat-topped polygonal halftone gray pebbles (~9) & tiny clusters of
 * 2–3 monochrome white/gray ink-outlined spike cones — faithful to Ep 1–12.
 */
const CANONICAL_ROCKS: ReadonlyArray<{
  pos: [number, number, number];
  scale: [number, number, number];
  rot: number;
}> = [
  { pos: [-7.2, 0.16, -4.6], scale: [1.18, 0.42, 0.92], rot: 0.4 },
  { pos: [-8.1, 0.14, 1.4], scale: [0.95, 0.36, 0.82], rot: 1.5 },
  { pos: [-5.6, 0.16, 6.2], scale: [1.12, 0.38, 0.96], rot: -0.6 },
  { pos: [1.8, 0.18, 6.8], scale: [1.26, 0.44, 1.02], rot: 0.9 },
  { pos: [6.8, 0.16, 4.4], scale: [1.15, 0.4, 0.94], rot: -1.1 },
  { pos: [7.6, 0.14, -2.8], scale: [0.98, 0.36, 0.84], rot: 2.1 },
  { pos: [4.2, 0.15, -6.9], scale: [1.05, 0.38, 0.88], rot: 0.25 },
  { pos: [-1.4, 0.14, -7.8], scale: [0.92, 0.34, 0.78], rot: -0.8 },
  { pos: [5.4, 0.13, 1.1], scale: [0.76, 0.3, 0.68], rot: 1.3 },
];

const CANONICAL_SPIKE_CLUSTERS: ReadonlyArray<{ x: number; z: number; rot: number; scale: number }> = [
  { x: -6.2, z: 3.1, rot: 0.4, scale: 1.0 },
  { x: -4.4, z: 4.9, rot: 1.8, scale: 0.9 },
  { x: -2.6, z: 5.5, rot: 2.4, scale: 1.05 },
  { x: -0.5, z: 4.4, rot: 0.9, scale: 0.85 },
  { x: 1.6, z: 4.8, rot: 1.4, scale: 1.1 },
  { x: 4.4, z: 3.9, rot: 2.9, scale: 0.95 },
  { x: 5.8, z: 2.3, rot: 0.3, scale: 0.88 },
  { x: 6.4, z: -1.1, rot: 1.9, scale: 0.92 },
  { x: 5.2, z: -4.6, rot: 2.2, scale: 0.85 },
  { x: 2.4, z: -6.1, rot: 0.6, scale: 0.9 },
  { x: -0.9, z: -5.8, rot: 1.5, scale: 0.82 },
  { x: -5.4, z: -5.2, rot: 2.7, scale: 0.95 },
  { x: -6.9, z: -1.6, rot: 1.1, scale: 0.88 },
  { x: -3.2, z: -4.4, rot: 0.2, scale: 0.78 },
  { x: 3.1, z: 0.8, rot: 2.1, scale: 0.86 },
  { x: 0.8, z: 2.9, rot: 0.7, scale: 0.84 },
];

/** Builds a flat-topped beveled hexagonal pebble matching moopy33's faceted halftone rocks. */
function buildFlatPebbleGeometry(): THREE.BufferGeometry {
  const geo = new THREE.CylinderGeometry(0.56, 0.74, 0.56, 7, 1);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const ang = Math.atan2(z, x);
    const wobble = 1.0 + Math.sin(ang * 3.0 + 0.5) * 0.08 + Math.cos(ang * 2.0) * 0.06;
    pos.setXYZ(i, x * wobble, y, z * wobble);
  }
  geo.computeVertexNormals();
  return geo;
}

export function CarouselMonochromeRocksAndSpikes() {
  const era = useCarouselStore().era;
  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);

  const { rockGeo, rockMat, spikeGeo, spikeMat } = useMemo(() => {
    const rGeo = buildFlatPebbleGeometry();
    const rMat = createCarouselHalftoneMaterial({
      color: '#dfe1df',
      shadeFactor: 0.78,
      halftoneStrength: 0.72,
      dotScale: 4.0,
    });
    const sGeo = new THREE.ConeGeometry(0.06, 0.34, 4);
    sGeo.translate(0, 0.17, 0);
    const sMat = createCarouselHalftoneMaterial({
      color: '#d8dada',
      shadeFactor: 0.72,
      halftoneStrength: 0.65,
      dotScale: 3.8,
    });
    return { rockGeo: rGeo, rockMat: rMat, spikeGeo: sGeo, spikeMat: sMat };
  }, []);

  useEffect(() => {
    return () => {
      rockGeo.dispose();
      rockMat.dispose();
      spikeGeo.dispose();
      spikeMat.dispose();
    };
  }, [rockGeo, rockMat, spikeGeo, spikeMat]);

  if (era === 'white_void') return null;

  return (
    <group name="carousel_rocks_and_spikes">
      {/* Sparse flat-topped halftone rocks */}
      {CANONICAL_ROCKS.map((r, idx) => (
        <group
          key={`crock_${idx}`}
          position={r.pos}
          rotation={[0, r.rot, 0]}
          scale={r.scale}
          onClick={(e) => {
            if (worldEditStore.isEditMode() || worldStore.getState().drawMode || e.delta > 6) return;
            e.stopPropagation();
            soundEngine.unlock();
            worldStore.boopToadstool(r.pos[0], r.pos[2]);
          }}
        >
          <mesh geometry={rockGeo} material={rockMat} castShadow receiveShadow />
          <mesh geometry={rockGeo} material={outlineMat} scale={[1.05, 1.12, 1.05]} />
          <mesh position={[0, -0.34, 0]} rotation={[-Math.PI / 2, 0, 0]} raycast={NOOP_RAYCAST} renderOrder={2}>
            <circleGeometry args={[0.92, 16]} />
            <meshBasicMaterial
              map={shadowTex}
              transparent
              opacity={0.34}
              depthWrite={false}
              polygonOffset
              polygonOffsetFactor={-3}
              polygonOffsetUnits={-3}
            />
          </mesh>
        </group>
      ))}

      {/* Tiny monochrome 2–3 blade ink-outlined spike grass tufts */}
      {CANONICAL_SPIKE_CLUSTERS.map((sp, idx) => (
        <group
          key={`cspike_${idx}`}
          position={[sp.x, 0, sp.z]}
          rotation={[0, sp.rot, 0]}
          scale={sp.scale}
          raycast={NOOP_RAYCAST}
        >
          <group position={[-0.06, 0, 0.02]} rotation={[0.08, 0.3, 0.14]} scale={[0.92, 0.85, 0.92]}>
            <mesh geometry={spikeGeo} material={spikeMat} raycast={NOOP_RAYCAST} />
            <mesh geometry={spikeGeo} material={outlineMat} scale={[1.28, 1.06, 1.28]} raycast={NOOP_RAYCAST} />
          </group>
          <group position={[0.05, 0, -0.02]} rotation={[-0.05, -0.4, -0.1]} scale={[1.0, 1.08, 1.0]}>
            <mesh geometry={spikeGeo} material={spikeMat} raycast={NOOP_RAYCAST} />
            <mesh geometry={spikeGeo} material={outlineMat} scale={[1.26, 1.05, 1.26]} raycast={NOOP_RAYCAST} />
          </group>
          {idx % 2 === 0 && (
            <group position={[0.01, 0, 0.07]} rotation={[0.14, 0.9, -0.06]} scale={[0.78, 0.68, 0.78]}>
              <mesh geometry={spikeGeo} material={spikeMat} raycast={NOOP_RAYCAST} />
              <mesh geometry={spikeGeo} material={outlineMat} scale={[1.3, 1.08, 1.3]} raycast={NOOP_RAYCAST} />
            </group>
          )}
        </group>
      ))}
    </group>
  );
}

const SNOWFLAKE_COUNT = 68;
const FOOTPRINT_POOL = 76;
const LANTERN_MOTE_COUNT = 14;
const BREATH_WISP_COUNT = 3;

interface BreathWispSlot {
  active: boolean;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  age: number;
  maxAge: number;
}

interface FootprintSlot {
  active: boolean;
  x: number;
  z: number;
  rotY: number;
  age: number;
  maxAge: number;
}

/**
 * Ep 11–12 Winter Snowfall (2D crisp black-outlined hollow-circle snowflakes)
 * + Persistent tiny oval snow footprints trailing behind Yumi as she walks.
 * 2 draw calls total, zero per-frame allocations!
 */
export function CarouselSnowAndFootprints() {
  const era = useCarouselStore().era;
  const snowRef = useRef<THREE.InstancedMesh>(null);
  const footRef = useRef<THREE.InstancedMesh>(null);
  const moteRef = useRef<THREE.InstancedMesh>(null);
  const breathRef = useRef<THREE.InstancedMesh>(null);

  const snowSeeds = useMemo(
    () =>
      Array.from({ length: SNOWFLAKE_COUNT }, (_, i) => {
        const h = (i * 2654435761) >>> 0;
        const angle = ((h % 3600) / 3600) * Math.PI * 2;
        const r = Math.sqrt(((h >>> 8) % 1000) / 1000) * 11.2;
        return {
          x: Math.cos(angle) * r,
          z: Math.sin(angle) * r,
          yOff: ((h >>> 14) % 1000) / 1000,
          speed: 0.42 + (((h >>> 4) % 100) / 100) * 0.42,
          swayPhase: (((h >>> 18) % 1000) / 1000) * Math.PI * 2,
          size: 0.11 + (((h >>> 22) % 100) / 100) * 0.1,
        };
      }),
    [],
  );

  const moteSeeds = useMemo(
    () =>
      Array.from({ length: LANTERN_MOTE_COUNT }, (_, i) => {
        const h = ((i + 17) * 2246822519) >>> 0;
        return {
          angle: ((h % 3600) / 3600) * Math.PI * 2,
          radius: 0.18 + (((h >>> 6) % 100) / 100) * 0.72,
          phase: (((h >>> 12) % 1000) / 1000) * Math.PI * 2,
          speed: 0.45 + (((h >>> 18) % 100) / 100) * 0.55,
          size: 0.032 + (((h >>> 24) % 100) / 100) * 0.026,
        };
      }),
    [],
  );

  const breathSlotsRef = useRef<BreathWispSlot[]>(
    Array.from({ length: BREATH_WISP_COUNT }, () => ({
      active: false,
      x: 0,
      y: -10,
      z: 0,
      vx: 0,
      vy: 0,
      vz: 0,
      age: 0,
      maxAge: 1.5,
    })),
  );
  const breathTimerRef = useRef(2.4);
  const breathCursorRef = useRef(0);

  // Pre-seed a few quiet footprints behind Yumi's starting spot so Ep 12 immediately looks lived-in
  const footSlotsRef = useRef<FootprintSlot[]>(
    Array.from({ length: FOOTPRINT_POOL }, (_, i) => {
      if (i < 6) {
        const side = i % 2 === 0 ? -0.14 : 0.14;
        return {
          active: true,
          x: side + i * 0.04,
          z: -0.6 - (i + 1) * 0.34,
          rotY: 0.08,
          age: i * 1.4,
          maxAge: 28,
        };
      }
      return { active: false, x: 0, z: 0, rotY: 0, age: 0, maxAge: 28 };
    }),
  );
  const footCursorRef = useRef(6);
  const lastFootPosRef = useRef({ x: 0, z: -0.6, side: 1 });
  const lastAvatarFootPosRef = useRef({ x: 0, z: 0, side: 1, initialized: false });

  const { snowGeo, snowMat, footGeo, footMat, moteGeo, moteMat, breathGeo, breathMat } = useMemo(() => {
    const sGeo = new THREE.PlaneGeometry(1, 1);
    const sMat = new THREE.MeshBasicMaterial({
      map: getHollowSnowflakeTexture(),
      transparent: true,
      opacity: 0.92,
      depthWrite: false,
      side: THREE.DoubleSide,
      toneMapped: false,
    });
    const fGeo = new THREE.PlaneGeometry(0.18, 0.24);
    fGeo.rotateX(-Math.PI / 2);
    const fMat = new THREE.MeshBasicMaterial({
      map: getFootprintDecalTexture(),
      transparent: true,
      opacity: 0.78,
      depthWrite: false,
      toneMapped: false,
    });
    const mCanvas = document.createElement('canvas');
    mCanvas.width = 64;
    mCanvas.height = 64;
    const mCtx = mCanvas.getContext('2d');
    if (mCtx) {
      const grad = mCtx.createRadialGradient(32, 32, 2, 32, 32, 30);
      grad.addColorStop(0, 'rgba(255, 240, 196, 1)');
      grad.addColorStop(0.45, 'rgba(246, 184, 92, 0.72)');
      grad.addColorStop(1, 'rgba(246, 184, 92, 0)');
      mCtx.fillStyle = grad;
      mCtx.fillRect(0, 0, 64, 64);
    }
    const mTex = new THREE.CanvasTexture(mCanvas);
    mTex.colorSpace = THREE.SRGBColorSpace;
    const mGeo = new THREE.PlaneGeometry(1, 1);
    const mMat = new THREE.MeshBasicMaterial({
      map: mTex,
      transparent: true,
      opacity: 0.85,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    });

    const bCanvas = document.createElement('canvas');
    bCanvas.width = 64;
    bCanvas.height = 64;
    const bCtx = bCanvas.getContext('2d');
    if (bCtx) {
      const grad = bCtx.createRadialGradient(32, 32, 4, 32, 32, 28);
      grad.addColorStop(0, 'rgba(250, 252, 255, 0.55)');
      grad.addColorStop(0.6, 'rgba(232, 238, 248, 0.24)');
      grad.addColorStop(1, 'rgba(232, 238, 248, 0)');
      bCtx.fillStyle = grad;
      bCtx.fillRect(0, 0, 64, 64);
    }
    const bTex = new THREE.CanvasTexture(bCanvas);
    bTex.colorSpace = THREE.SRGBColorSpace;
    const bGeo = new THREE.PlaneGeometry(1, 1);
    const bMat = new THREE.MeshBasicMaterial({
      map: bTex,
      transparent: true,
      opacity: 0.52,
      depthWrite: false,
      toneMapped: false,
    });

    return {
      snowGeo: sGeo,
      snowMat: sMat,
      footGeo: fGeo,
      footMat: fMat,
      moteGeo: mGeo,
      moteMat: mMat,
      breathGeo: bGeo,
      breathMat: bMat,
    };
  }, []);

  useEffect(() => {
    return () => {
      snowGeo.dispose();
      snowMat.dispose();
      footGeo.dispose();
      footMat.dispose();
      moteGeo.dispose();
      moteMat.map?.dispose();
      moteMat.dispose();
      breathGeo.dispose();
      breathMat.map?.dispose();
      breathMat.dispose();
    };
  }, [snowGeo, snowMat, footGeo, footMat, moteGeo, moteMat, breathGeo, breathMat]);

  const seasonParticleTexRef = useRef<{
    winter: THREE.CanvasTexture;
    spring: THREE.CanvasTexture;
    summer: THREE.CanvasTexture;
    autumn: THREE.CanvasTexture;
  } | null>(null);
  const lastSeasonMapRef = useRef<string>('');
  const gustSwirlRef = useRef(0);

  useFrame(({ clock, camera }, rawDelta) => {
    if (!seasonParticleTexRef.current) {
      seasonParticleTexRef.current = {
        winter: getHollowSnowflakeTexture(),
        spring: getSakuraPetalTexture(),
        summer: getSummerFireflyTexture(),
        autumn: getAutumnLeafTexture(),
      };
    }
    const liveEra = carouselLiveRef.era;
    const liveSeason = carouselLiveRef.season;
    const isWhiteVoid = liveEra === 'white_void';
    const isWinter = liveSeason === 'winter';
    const isSpring = liveSeason === 'spring';
    const isSummer = liveSeason === 'summer';
    const isAutumn = liveSeason === 'autumn';
    const isTwilight = !isWhiteVoid && (carouselLiveRef.twilightMode || liveEra === 'twilight');
    const dt = Math.min(rawDelta, 0.08);
    const t = clock.getElapsedTime();
    const nowPerf = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const gustTarget = nowPerf < carouselLiveRef.windGustUntil ? carouselLiveRef.windGustStrength : 0;
    gustSwirlRef.current += (gustTarget - gustSwirlRef.current) * (1 - Math.exp(-5.0 * dt));
    const gust = gustSwirlRef.current;

    if (snowRef.current) {
      snowRef.current.visible = !isWhiteVoid;
      if (!isWhiteVoid) {
        if (lastSeasonMapRef.current !== liveSeason) {
          lastSeasonMapRef.current = liveSeason;
          snowMat.map = seasonParticleTexRef.current[liveSeason];
          snowMat.blending = isSummer ? THREE.AdditiveBlending : THREE.NormalBlending;
          snowMat.needsUpdate = true;
        }
        snowMat.opacity = isSummer
          ? isTwilight
            ? 0.95
            : 0.65
          : isTwilight
            ? 0.72
            : 0.94;

        for (let i = 0; i < SNOWFLAKE_COUNT; i++) {
          const s = snowSeeds[i];
          if (isSummer) {
            // Radiant summer pollen motes by day & pulsing glowing fireflies at twilight!
            const rise = (t * s.speed * 0.055 + s.yOff) % 1;
            const y = 0.28 + rise * 4.4 + Math.sin(t * 1.4 + s.swayPhase) * 0.35;
            const gustX = gust * Math.cos(t * 2.4 + s.swayPhase) * 1.1;
            const gustZ = gust * Math.sin(t * 2.1 + s.swayPhase) * 1.1;
            const x = s.x * 0.85 + Math.sin(t * 0.65 + s.swayPhase) * 0.65 + gustX;
            const z = s.z * 0.85 + Math.cos(t * 0.55 + s.swayPhase) * 0.65 + gustZ;
            const pulse = isTwilight
              ? 0.45 + 0.85 * Math.pow(0.5 + 0.5 * Math.sin(t * 2.8 + s.swayPhase * 3), 2)
              : 0.6 + 0.4 * Math.sin(t * 1.6 + s.swayPhase);
            _dummy.position.set(x, y, z);
            _dummy.quaternion.copy(camera.quaternion);
            _dummy.scale.setScalar(s.size * (isTwilight ? 1.15 : 0.82) * pulse);
          } else {
            // Winter snowflakes, Spring fluttering sakura petals, Autumn spinning leaves
            const baseSpeed = isAutumn ? 0.125 : isSpring ? 0.115 : isTwilight ? 0.105 : 0.14;
            const fall = (t * s.speed * (baseSpeed + gust * 0.06) + s.yOff) % 1;
            const y = 7.4 - fall * 7.35;
            const swayMul = (isSpring ? 0.88 : isAutumn ? 0.96 : 0.42) + gust * 1.35;
            const x = s.x + Math.sin(t * (0.7 + gust * 0.9) + s.swayPhase) * swayMul + gust * 0.85;
            const z = s.z + Math.cos(t * (0.55 + gust * 0.7) + s.swayPhase) * (swayMul * 0.68);
            _dummy.position.set(x, y, z);
            if (isSpring || isAutumn) {
              // Authentic 3D fluttering tumble for sakura petals & maple leaves!
              _dummy.rotation.set(
                t * (1.8 + s.speed) + s.swayPhase,
                t * (1.2 + s.speed * 0.8) + s.swayPhase * 1.7,
                Math.sin(t * 2.2 + s.swayPhase) * 0.9,
              );
            } else {
              _dummy.quaternion.copy(camera.quaternion);
            }
            const sizeMul = isAutumn ? 1.48 : isSpring ? 1.24 : 1.0;
            _dummy.scale.setScalar(s.size * sizeMul);
          }
          _dummy.updateMatrix();
          snowRef.current.setMatrixAt(i, _dummy.matrix);
        }
        snowRef.current.instanceMatrix.needsUpdate = true;
      }
    }

    if (footRef.current) {
      const showSnowFeet = !isWhiteVoid && isWinter;
      footRef.current.visible = showSnowFeet;
      if (showSnowFeet) {
        const anim = worldStore.anim;
        const [mx, , mz] = anim.position;
        const last = lastFootPosRef.current;
        const dx = mx - last.x;
        const dz = mz - last.z;
        const stepDist = Math.hypot(dx, dz);

        // Stamp footprints for BOTH autonomous walks AND WASD walking (skip only teleports > 2.2m)
        if (stepDist >= 0.36 && stepDist < 2.2) {
          const heading = Math.atan2(dx, dz);
          last.side = -last.side;
          const perpX = Math.cos(heading) * 0.12 * last.side;
          const perpZ = -Math.sin(heading) * 0.12 * last.side;
          const slot = footSlotsRef.current[footCursorRef.current % FOOTPRINT_POOL];
          footCursorRef.current = (footCursorRef.current + 1) % FOOTPRINT_POOL;
          slot.active = true;
          slot.x = mx + perpX;
          slot.z = mz + perpZ;
          slot.rotY = heading;
          slot.age = 0;
          slot.maxAge = 28;
          last.x = mx;
          last.z = mz;
        } else if (stepDist >= 2.2) {
          last.x = mx;
          last.z = mz;
        }

        // Also stamp snow footprints for your User Avatar when strolling alongside Mi!
        const avLast = lastAvatarFootPosRef.current;
        if (userAvatarState.active) {
          if (!avLast.initialized) {
            avLast.x = userAvatarState.x;
            avLast.z = userAvatarState.z;
            avLast.initialized = true;
          } else {
            const adx = userAvatarState.x - avLast.x;
            const adz = userAvatarState.z - avLast.z;
            const aDist = Math.hypot(adx, adz);
            if (aDist >= 0.44 && aDist < 2.4) {
              const aHeading = Math.atan2(adx, adz);
              avLast.side = -avLast.side;
              const perpX = Math.cos(aHeading) * 0.14 * avLast.side;
              const perpZ = -Math.sin(aHeading) * 0.14 * avLast.side;
              const slot = footSlotsRef.current[footCursorRef.current % FOOTPRINT_POOL];
              footCursorRef.current = (footCursorRef.current + 1) % FOOTPRINT_POOL;
              slot.active = true;
              slot.x = userAvatarState.x + perpX;
              slot.z = userAvatarState.z + perpZ;
              slot.rotY = aHeading;
              slot.age = 0;
              slot.maxAge = 28;
              avLast.x = userAvatarState.x;
              avLast.z = userAvatarState.z;
            } else if (aDist >= 2.4) {
              avLast.x = userAvatarState.x;
              avLast.z = userAvatarState.z;
            }
          }
        } else {
          avLast.initialized = false;
        }

        const slots = footSlotsRef.current;
        for (let i = 0; i < FOOTPRINT_POOL; i++) {
          const fp = slots[i];
          if (!fp.active) {
            _dummy.position.set(0, -10, 0);
            _dummy.scale.setScalar(0.0001);
            _dummy.updateMatrix();
            footRef.current.setMatrixAt(i, _dummy.matrix);
            continue;
          }
          fp.age += dt;
          if (fp.age >= fp.maxAge) {
            fp.active = false;
            _dummy.position.set(0, -10, 0);
            _dummy.scale.setScalar(0.0001);
            _dummy.updateMatrix();
            footRef.current.setMatrixAt(i, _dummy.matrix);
            continue;
          }
          const fade = fp.age > fp.maxAge * 0.75
            ? Math.max(0.05, 1 - (fp.age - fp.maxAge * 0.75) / (fp.maxAge * 0.25))
            : 1.0;
          _dummy.position.set(fp.x, 0.011, fp.z);
          _dummy.rotation.set(0, fp.rotY, 0);
          _dummy.scale.set(fade, 1, fade);
          _dummy.updateMatrix();
          footRef.current.setMatrixAt(i, _dummy.matrix);
        }
        footRef.current.instanceMatrix.needsUpdate = true;
      }
    }

    // Warm golden ember motes hovering gently around the lit amber lantern (luminous in Twilight, Winter & Autumn!)
    if (moteRef.current) {
      const showMotes =
        !isWhiteVoid &&
        (isTwilight || isWinter || isAutumn) &&
        worldStore.getState().portableLanternLit &&
        carouselLiveRef.lanternIntensity > 0.15;
      moteRef.current.visible = showMotes;
      if (showMotes) {
        const [lx, ly, lz] = carouselLiveRef.lanternPos;
        moteMat.opacity = isTwilight ? 0.92 : 0.52;
        for (let i = 0; i < LANTERN_MOTE_COUNT; i++) {
          const m = moteSeeds[i];
          const cycle = (t * m.speed * 0.26 + m.phase / (Math.PI * 2)) % 1;
          const rise = cycle * 0.88;
          const swirlAng = m.angle + t * m.speed * 0.55;
          const r = m.radius * (0.55 + Math.sin(cycle * Math.PI) * 0.65);
          const pulse = Math.sin(cycle * Math.PI);
          _dummy.position.set(
            lx + Math.cos(swirlAng) * r,
            Math.max(0.18, ly + 0.18 + rise),
            lz + Math.sin(swirlAng) * r,
          );
          _dummy.quaternion.copy(camera.quaternion);
          _dummy.scale.setScalar(m.size * (0.55 + pulse * 0.95));
          _dummy.updateMatrix();
          moteRef.current.setMatrixAt(i, _dummy.matrix);
        }
        moteRef.current.instanceMatrix.needsUpdate = true;
      }
    }

    // Delicate cold-air winter breath wisps rising gently on Mi's exhales in Winter
    if (breathRef.current) {
      const showBreath = !isWhiteVoid && isWinter;
      breathRef.current.visible = showBreath;
      if (showBreath) {
        breathTimerRef.current -= dt;
        if (breathTimerRef.current <= 0) {
          breathTimerRef.current = 3.2 + ((t * 1.7) % 1.4);
          const anim = worldStore.anim;
          const heading = anim.facingAngle;
          const fwdX = Math.sin(heading);
          const fwdZ = Math.cos(heading);
          const slot = breathSlotsRef.current[breathCursorRef.current % BREATH_WISP_COUNT];
          breathCursorRef.current = (breathCursorRef.current + 1) % BREATH_WISP_COUNT;
          slot.active = true;
          slot.x = anim.position[0] + fwdX * 0.22;
          slot.y = 0.92;
          slot.z = anim.position[2] + fwdZ * 0.22;
          slot.vx = fwdX * 0.14;
          slot.vy = 0.20;
          slot.vz = fwdZ * 0.14;
          slot.age = 0;
          slot.maxAge = 1.45;
        }
        const bSlots = breathSlotsRef.current;
        for (let i = 0; i < BREATH_WISP_COUNT; i++) {
          const bs = bSlots[i];
          if (!bs.active) {
            _dummy.position.set(0, -10, 0);
            _dummy.scale.setScalar(0.0001);
            _dummy.updateMatrix();
            breathRef.current.setMatrixAt(i, _dummy.matrix);
            continue;
          }
          bs.age += dt;
          if (bs.age >= bs.maxAge) {
            bs.active = false;
            _dummy.position.set(0, -10, 0);
            _dummy.scale.setScalar(0.0001);
            _dummy.updateMatrix();
            breathRef.current.setMatrixAt(i, _dummy.matrix);
            continue;
          }
          const u = bs.age / bs.maxAge;
          bs.x += bs.vx * dt;
          bs.y += bs.vy * dt;
          bs.z += bs.vz * dt;
          const puffScale = (0.075 + u * 0.14) * Math.sin(u * Math.PI);
          _dummy.position.set(bs.x, bs.y, bs.z);
          _dummy.quaternion.copy(camera.quaternion);
          _dummy.scale.setScalar(Math.max(0.0001, puffScale));
          _dummy.updateMatrix();
          breathRef.current.setMatrixAt(i, _dummy.matrix);
        }
        breathRef.current.instanceMatrix.needsUpdate = true;
      }
    }
  });

  if (era === 'white_void') return null;

  return (
    <group name="carousel_snow_and_footprints">
      <instancedMesh
        ref={snowRef}
        args={[snowGeo, snowMat, SNOWFLAKE_COUNT]}
        frustumCulled={false}
        raycast={NOOP_RAYCAST}
        renderOrder={5}
      />
      <instancedMesh
        ref={footRef}
        args={[footGeo, footMat, FOOTPRINT_POOL]}
        frustumCulled={false}
        raycast={NOOP_RAYCAST}
        renderOrder={2}
      />
      <instancedMesh
        ref={moteRef}
        args={[moteGeo, moteMat, LANTERN_MOTE_COUNT]}
        frustumCulled={false}
        raycast={NOOP_RAYCAST}
        renderOrder={6}
      />
      <instancedMesh
        ref={breathRef}
        args={[breathGeo, breathMat, BREATH_WISP_COUNT]}
        frustumCulled={false}
        raycast={NOOP_RAYCAST}
        renderOrder={6}
      />
    </group>
  );
}

const TWILIGHT_STAR_COUNT = 48;
const CUSTOM_STAR_MAX = 12;

/**
 * Interactive Living Sky:
 * - Hand-drawn boiling ink sun in Spring, Summer, and Autumn daytime
 * - 48 twinkling hand-drawn 4-point stars + up to 12 user-drawn twilight stars
 * - Wishable shooting star streaking across Twilight sky (Mi tracks it & makes a wish!)
 * - Tapping open daytime sky stirs a playful paper wind gust swirling snow/petals/leaves!
 */
export function CarouselSketchySun() {
  const { era, season, twilightMode } = useCarouselStore();
  const isWhiteVoid = era === 'white_void';
  const isTwilight = !isWhiteVoid && (twilightMode || era === 'twilight');
  const spec = resolveSeasonAtmosphereSpec(season, isTwilight, isWhiteVoid);

  const sunFrames = useMemo(() => getCarouselSketchSunBoilFrames(), []);
  const starTex = useMemo(() => getSketchStarTexture(), []);
  const spriteRef = useRef<THREE.Sprite>(null);
  const starsRef = useRef<THREE.InstancedMesh>(null);
  const shootHeadRef = useRef<THREE.Sprite>(null);
  const shootTailRef = useRef<THREE.Mesh>(null);
  const lastBoilRef = useRef(0);

  // Shooting star state (zero-GC mutable ref)
  const shootRef = useRef({
    active: false,
    elapsed: 0,
    duration: 1.65,
    cooldown: 14,
    startX: -12,
    startY: 8.5,
    startZ: -14,
    endX: 11,
    endY: 4.8,
    endZ: -12,
    spokeWish: false,
  });

  // 48 fixed dome stars + 12 custom user-tapped star slots
  const starSeeds = useMemo(
    () =>
      Array.from({ length: TWILIGHT_STAR_COUNT }, (_, i) => {
        const h = ((i + 31) * 2654435761) >>> 0;
        const theta = ((h % 3600) / 3600) * Math.PI * 2;
        const phi = 0.22 + (((h >>> 8) % 1000) / 1000) * 0.92; // upper dome
        const r = 18.5 + (((h >>> 16) % 100) / 100) * 3.5;
        return {
          x: Math.cos(theta) * Math.sin(phi) * r,
          y: 2.2 + Math.cos(phi) * r * 0.62,
          z: Math.sin(theta) * Math.sin(phi) * r,
          phase: (((h >>> 12) % 1000) / 1000) * Math.PI * 2,
          speed: 1.3 + (((h >>> 20) % 100) / 100) * 1.8,
          size: 0.24 + (((h >>> 24) % 100) / 100) * 0.34,
        };
      }),
    [],
  );
  const customStarsRef = useRef<Array<{ active: boolean; x: number; y: number; z: number; phase: number }>>(
    Array.from({ length: CUSTOM_STAR_MAX }, () => ({ active: false, x: 0, y: -20, z: 0, phase: 0 })),
  );
  const customStarCursorRef = useRef(0);

  const { starGeo, starMat, tailGeo, tailMat } = useMemo(() => {
    const sGeo = new THREE.PlaneGeometry(1, 1);
    const sMat = new THREE.MeshBasicMaterial({
      map: starTex,
      transparent: true,
      opacity: 0.94,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      toneMapped: false,
    });
    const tGeo = new THREE.PlaneGeometry(2.6, 0.11);
    const tMat = new THREE.MeshBasicMaterial({
      color: '#fff6cc',
      transparent: true,
      opacity: 0.72,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      toneMapped: false,
    });
    return { starGeo: sGeo, starMat: sMat, tailGeo: tGeo, tailMat: tMat };
  }, [starTex]);

  useEffect(() => {
    return () => {
      starGeo.dispose();
      starMat.dispose();
      tailGeo.dispose();
      tailMat.dispose();
    };
  }, [starGeo, starMat, tailGeo, tailMat]);

  useFrame(({ clock, camera }, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    const t = clock.getElapsedTime();

    if (spriteRef.current && spec.showSketchSun) {
      spriteRef.current.position.y = 4.55 + Math.sin(t * 0.45) * 0.08;
      spriteRef.current.material.rotation = Math.sin(t * 0.32) * 0.05;
      const boilIdx = Math.floor(t * 5) % sunFrames.length;
      if (boilIdx !== lastBoilRef.current) {
        lastBoilRef.current = boilIdx;
        spriteRef.current.material.map = sunFrames[boilIdx];
        spriteRef.current.material.needsUpdate = true;
      }
    }

    const liveTw =
      carouselLiveRef.era !== 'white_void' &&
      (carouselLiveRef.twilightMode || carouselLiveRef.era === 'twilight');

    if (starsRef.current) {
      starsRef.current.visible = liveTw;
      if (liveTw) {
        for (let i = 0; i < TWILIGHT_STAR_COUNT; i++) {
          const st = starSeeds[i];
          const tw = 0.55 + 0.55 * Math.sin(t * st.speed + st.phase);
          _dummy.position.set(st.x, st.y, st.z);
          _dummy.quaternion.copy(camera.quaternion);
          _dummy.scale.setScalar(st.size * tw);
          _dummy.updateMatrix();
          starsRef.current.setMatrixAt(i, _dummy.matrix);
        }
        const customs = customStarsRef.current;
        for (let j = 0; j < CUSTOM_STAR_MAX; j++) {
          const cs = customs[j];
          const idx = TWILIGHT_STAR_COUNT + j;
          if (!cs.active) {
            _dummy.position.set(0, -30, 0);
            _dummy.scale.setScalar(0.0001);
          } else {
            const tw = 0.75 + 0.45 * Math.sin(t * 2.6 + cs.phase);
            _dummy.position.set(cs.x, cs.y, cs.z);
            _dummy.quaternion.copy(camera.quaternion);
            _dummy.scale.setScalar(0.62 * tw);
          }
          _dummy.updateMatrix();
          starsRef.current.setMatrixAt(idx, _dummy.matrix);
        }
        starsRef.current.instanceMatrix.needsUpdate = true;
      }
    }

    // Rare wishable shooting star across Twilight sky
    const sh = shootRef.current;
    if (!liveTw) {
      sh.active = false;
      carouselLiveRef.shootingStarActive = false;
      if (shootHeadRef.current) shootHeadRef.current.visible = false;
      if (shootTailRef.current) shootTailRef.current.visible = false;
      return;
    }

    if (!sh.active) {
      sh.cooldown -= dt;
      if (sh.cooldown <= 0) {
        sh.active = true;
        sh.elapsed = 0;
        sh.duration = 1.65;
        sh.spokeWish = false;
        const leftToRight = Math.random() < 0.5;
        sh.startX = leftToRight ? -13.5 : 13.5;
        sh.endX = leftToRight ? 12.5 : -12.5;
        sh.startY = 8.4 + Math.random() * 2.2;
        sh.endY = 4.2 + Math.random() * 1.4;
        sh.startZ = -13.5 - Math.random() * 2.5;
        sh.endZ = -11.5 - Math.random() * 2.5;
      }
      if (shootHeadRef.current) shootHeadRef.current.visible = false;
      if (shootTailRef.current) shootTailRef.current.visible = false;
      carouselLiveRef.shootingStarActive = false;
    } else {
      sh.elapsed += dt;
      const u = sh.elapsed / sh.duration;
      if (u >= 1) {
        sh.active = false;
        sh.cooldown = 26 + Math.random() * 16;
        carouselLiveRef.shootingStarActive = false;
        if (shootHeadRef.current) shootHeadRef.current.visible = false;
        if (shootTailRef.current) shootTailRef.current.visible = false;
      } else {
        const px = sh.startX + (sh.endX - sh.startX) * u;
        const py = sh.startY + (sh.endY - sh.startY) * u;
        const pz = sh.startZ + (sh.endZ - sh.startZ) * u;
        const fade = Math.sin(u * Math.PI);
        carouselLiveRef.shootingStarActive = true;
        carouselLiveRef.shootingStarPos[0] = px;
        carouselLiveRef.shootingStarPos[1] = py;
        carouselLiveRef.shootingStarPos[2] = pz;

        if (shootHeadRef.current) {
          shootHeadRef.current.visible = true;
          shootHeadRef.current.position.set(px, py, pz);
          shootHeadRef.current.scale.setScalar(0.82 * (0.6 + fade * 0.6));
          shootHeadRef.current.material.opacity = fade;
        }
        if (shootTailRef.current) {
          shootTailRef.current.visible = true;
          const dx = sh.endX - sh.startX;
          const dy = sh.endY - sh.startY;
          const tailLen = 2.6 * fade;
          const ang = Math.atan2(dy, dx);
          shootTailRef.current.position.set(
            px - Math.cos(ang) * (tailLen * 0.45),
            py - Math.sin(ang) * (tailLen * 0.45),
            pz,
          );
          shootTailRef.current.rotation.set(0, 0, ang);
          shootTailRef.current.scale.set(Math.max(0.05, fade), 1, 1);
          tailMat.opacity = fade * 0.68;
        }

        if (!sh.spokeWish && u > 0.28) {
          sh.spokeWish = true;
          worldStore.triggerTimedReaction('fascinated_sparkle', 3800, 'sparkle');
          if (worldStore.canAcceptSpeech('ambient')) {
            worldStore.typeSpeech("...a shooting star! don't tell, i just made a wish.", 'surprised', {
              autoHideMs: 4400,
              priority: 'ambient',
              expressionHint: 'fascinated_sparkle',
            });
          }
        }
      }
    }
  });

  const handleSkyClick = (e: ThreeEvent<MouseEvent>) => {
    if (worldEditStore.isEditMode() || worldStore.getState().drawMode || e.delta > 6) return;
    if (e.point.y < 1.6) return;
    e.stopPropagation();
    soundEngine.unlock();

    if (isTwilight) {
      // Sketch a personal glowing hand-drawn star right where the user tapped!
      const slot = customStarsRef.current[customStarCursorRef.current % CUSTOM_STAR_MAX];
      customStarCursorRef.current = (customStarCursorRef.current + 1) % CUSTOM_STAR_MAX;
      const dist = Math.hypot(e.point.x, e.point.y, e.point.z) || 1;
      const scale = 19.5 / dist;
      slot.active = true;
      slot.x = e.point.x * scale;
      slot.y = Math.max(2.6, e.point.y * scale);
      slot.z = e.point.z * scale;
      slot.phase = Math.random() * Math.PI * 2;
      soundEngine.playBellChime();
      worldStore.anim.lookTarget = [slot.x * 0.45, Math.min(5.0, slot.y * 0.45), slot.z * 0.45];
      worldStore.triggerTimedReaction('fascinated_sparkle', 3000, 'sparkle');
      if (worldStore.canAcceptSpeech('ambient')) {
        worldStore.typeSpeech('ooh... you sketched a brand-new star up there.', 'happy', {
          autoHideMs: 3600,
          priority: 'ambient',
          expressionHint: 'fascinated_sparkle',
        });
      }
    } else if (!isWhiteVoid) {
      // Stir a playful seasonal paper wind gust across snow / sakura / summer motes / autumn leaves!
      carouselStore.triggerWindGust(1.25, 2500);
      soundEngine.playWindWhoosh();
      worldStore.triggerTimedReaction('surprised', 2400, 'sparkle');
      const gustLine =
        season === 'spring'
          ? 'ooh, look at all the cherry petals swirling!'
          : season === 'autumn'
            ? 'whoa—a crisp autumn breeze!'
            : season === 'summer'
              ? 'nice warm summer breeze...'
              : 'whoa—snow flurry! cold on my nose.';
      if (worldStore.canAcceptSpeech('ambient')) {
        worldStore.typeSpeech(gustLine, 'curious', {
          autoHideMs: 3400,
          priority: 'ambient',
          expressionHint: 'curious_headtilt',
        });
      }
    }
  };

  if (isWhiteVoid) return null;

  return (
    <group name="carousel_interactive_sky">
      {/* Invisible background sky dome for interactive stars (twilight) & paper wind gusts (day) */}
      <mesh onClick={handleSkyClick} renderOrder={-10}>
        <sphereGeometry args={[26, 20, 14, 0, Math.PI * 2, 0, Math.PI * 0.48]} />
        <meshBasicMaterial transparent opacity={0} depthWrite={false} side={THREE.BackSide} />
      </mesh>

      {/* Hand-drawn boiling ink sun (Spring, Summer, Autumn daytime) */}
      {spec.showSketchSun && (
        <sprite
          ref={spriteRef}
          position={[4.8, 4.55, -13.5]}
          scale={[season === 'summer' ? 2.85 : 2.55, season === 'summer' ? 2.85 : 2.55, 1]}
          raycast={NOOP_RAYCAST}
        >
          <spriteMaterial
            map={sunFrames[0]}
            transparent
            opacity={season === 'autumn' ? 0.80 : 0.90}
            depthWrite={false}
            toneMapped={false}
          />
        </sprite>
      )}

      {/* 48 Twinkling Hand-Drawn Twilight Stars + 12 User-Sketched Custom Stars */}
      <instancedMesh
        ref={starsRef}
        args={[starGeo, starMat, TWILIGHT_STAR_COUNT + CUSTOM_STAR_MAX]}
        frustumCulled={false}
        raycast={NOOP_RAYCAST}
        renderOrder={-4}
      />

      {/* Wishable Hand-Drawn Shooting Star */}
      <sprite ref={shootHeadRef} visible={false} raycast={NOOP_RAYCAST} renderOrder={-3}>
        <spriteMaterial
          map={starTex}
          transparent
          opacity={0.95}
          depthWrite={false}
          blending={THREE.AdditiveBlending}
          toneMapped={false}
        />
      </sprite>
      <mesh
        ref={shootTailRef}
        visible={false}
        geometry={tailGeo}
        material={tailMat}
        raycast={NOOP_RAYCAST}
        renderOrder={-3}
      />
    </group>
  );
}

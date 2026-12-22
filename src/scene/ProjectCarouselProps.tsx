import { useEffect, useMemo, useRef } from 'react';
import { useFrame, type ThreeEvent } from '@react-three/fiber';
import * as THREE from 'three';
import {
  ESPRESSO_INK,
  getHalftonePaperTexture,
  getInkOutlineMaterial,
  getSoftContactShadowTexture,
  getToonGradientMap,
} from './StudioMaterials';
import { sampleCircadianVisuals } from '../utils/circadian';
import { LANDMARKS } from '../utils/navigation';
import { useWorldStore, worldStore } from '../store/worldStore';
import {
  CAROUSEL_ANCHORS,
  CAROUSEL_DISC_RADIUS,
  carouselLiveRef,
  carouselStore,
  useCarouselStore,
} from '../store/carouselStore';
import { createCarouselHalftoneMaterial } from './carouselMaterials';
import { worldEditStore } from '../store/worldEditStore';
import { miConfigRef, useMiTuneConfig } from '../config/miTuneConfig';
import { soundEngine } from '../audio/soundEngine';
import { stepPhysicsBlocks, type BlockStepEvents } from './yumiSpringRig';
import { registerPropObjectBounds, unregisterPropObjectBounds } from './propBoundsRegistry';
import { resolveEffectiveCircadianHour, resolveLanternGlowFactor } from './gazeAndFocusMath';
import {
  getEffectiveButterflyCount,
  isObjectActuallyVisible,
} from './raycastVisibility';

function setPropHover(active: boolean, label?: string) {
  if (typeof document === 'undefined') return;
  if (active && (worldStore.getState().drawMode || worldEditStore.isEditMode())) return;
  document.body.style.cursor = active ? 'pointer' : 'auto';
  worldStore.setHoveredLabel(active && label ? label : null);
}

/**
 * Ep 6 Namesake Feature: Wind-Up Red-and-White Striped Carousel Music Box.
 * Sits near the park bench. Tapping winds it up; Mi walks over, cranks the handle,
 * and it spins with bobbing pastel horses to a nostalgic 3/4 waltz that slows as it winds down.
 */
export function WindUpCarouselMusicBox() {
  const carouselSpinning = useWorldStore((s) => s.carouselSpinning);
  const carouselWinding = useWorldStore((s) => s.carouselWinding);
  const carouselEnergy = useWorldStore((s) => s.carouselEnergy);

  const groupRef = useRef<THREE.Group>(null);
  const rotorRef = useRef<THREE.Group>(null);
  const crankRef = useRef<THREE.Group>(null);
  const horseRefs = useRef<(THREE.Group | null)[]>([]);
  const spinAngleRef = useRef(0);
  const crankAngleRef = useRef(0);

  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  const mats = useMemo(() => {
    const woodBase = new THREE.MeshToonMaterial({ color: '#c4986d', gradientMap: toonGrad });
    const woodTrim = new THREE.MeshToonMaterial({ color: '#8f6642', gradientMap: toonGrad });
    const brass = new THREE.MeshToonMaterial({ color: '#e2bf63', gradientMap: toonGrad });
    const redStripe = new THREE.MeshToonMaterial({ color: '#c94a58', gradientMap: toonGrad });
    const whiteStripe = new THREE.MeshToonMaterial({ color: '#fbf7f0', gradientMap: toonGrad });
    const horseColors = ['#f6b3bd', '#a6c8e8', '#f5df93', '#c8b2e2'].map(
      (c) => new THREE.MeshToonMaterial({ color: c, gradientMap: toonGrad }),
    );
    return { woodBase, woodTrim, brass, redStripe, whiteStripe, horseColors };
  }, [toonGrad]);

  useEffect(() => {
    registerPropObjectBounds('carousel', groupRef.current, { minRadius: 0.62, maxRadius: 0.95 });
    return () => {
      unregisterPropObjectBounds('carousel');
      mats.woodBase.dispose();
      mats.woodTrim.dispose();
      mats.brass.dispose();
      mats.redStripe.dispose();
      mats.whiteStripe.dispose();
      mats.horseColors.forEach((m) => m.dispose());
    };
  }, [mats]);

  // 12 alternating red-and-white conical wedges around the carousel canopy
  const wedges = useMemo(() => Array.from({ length: 12 }, (_, i) => i), []);
  const horses = useMemo(() => [0, 1, 2, 3], []);

  useFrame(({ clock }, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    const t = clock.getElapsedTime();

    if (carouselWinding && crankRef.current) {
      crankAngleRef.current += dt * 7.5;
      crankRef.current.rotation.z = crankAngleRef.current;
    }

    if (rotorRef.current) {
      const spinMult = miConfigRef.current.world.carouselSpinSpeed;
      const speed = carouselSpinning
        ? (0.35 + carouselEnergy * 1.95) * spinMult
        : carouselWinding
          ? 0.28 * spinMult
          : 0;
      spinAngleRef.current += dt * speed;
      rotorRef.current.rotation.y = spinAngleRef.current;
    }

    for (let i = 0; i < horses.length; i++) {
      const hg = horseRefs.current[i];
      if (!hg) continue;
      const bobAmp = carouselSpinning ? 0.048 * (0.35 + carouselEnergy * 0.65) : 0.004;
      hg.position.y = 0.44 + Math.sin(t * 4.2 + i * Math.PI * 0.5) * bobAmp;
    }
  });

  const handleClick = (e: ThreeEvent<MouseEvent>) => {
    if (worldEditStore.isEditMode()) return;
    if (worldStore.getState().drawMode || e.delta > 6) return;
    e.stopPropagation();
    soundEngine.unlock();
    worldStore.toggleCarousel('user');
  };

  return (
    <group
      ref={groupRef}
      position={[LANDMARKS.carousel.x, 0, LANDMARKS.carousel.z]}
      onClick={handleClick}
      onPointerOver={(e) => {
        e.stopPropagation();
        setPropHover(
          true,
          carouselSpinning || carouselWinding
            ? 'carousel music box · tap to stop'
            : 'wind-up carousel · tap to wind',
        );
      }}
      onPointerOut={() => setPropHover(false)}
    >
      {/* Ground contact shadow */}
      <mesh position={[0, 0.011, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[0.72, 24]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.42} depthWrite={false} />
      </mesh>

      {/* Wooden Music Box Pedestal Base */}
      <mesh position={[0, 0.09, 0]} material={mats.woodBase} castShadow receiveShadow>
        <cylinderGeometry args={[0.48, 0.54, 0.18, 16]} />
      </mesh>
      <mesh position={[0, 0.09, 0]} scale={[1.05, 1.12, 1.05]} material={outlineMat}>
        <cylinderGeometry args={[0.48, 0.54, 0.18, 16]} />
      </mesh>
      {/* Decorative dark wood trim lip */}
      <mesh position={[0, 0.195, 0]} material={mats.woodTrim}>
        <cylinderGeometry args={[0.46, 0.49, 0.04, 16]} />
      </mesh>

      {/* Side Wind-Up Crank Handle */}
      <group position={[0.49, 0.1, 0.12]} rotation={[0, -0.25, 0]}>
        <mesh rotation={[0, 0, Math.PI / 2]} material={mats.brass}>
          <cylinderGeometry args={[0.022, 0.022, 0.14, 8]} />
        </mesh>
        <group ref={crankRef} position={[0.075, 0, 0]}>
          <mesh position={[0, 0.055, 0]} material={mats.brass}>
            <boxGeometry args={[0.022, 0.12, 0.022]} />
          </mesh>
          <mesh position={[0.045, 0.105, 0]} rotation={[0, 0, Math.PI / 2]} material={mats.redStripe}>
            <cylinderGeometry args={[0.024, 0.024, 0.075, 8]} />
          </mesh>
          <mesh
            position={[0.045, 0.105, 0]}
            rotation={[0, 0, Math.PI / 2]}
            scale={[1.25, 1.15, 1.25]}
            material={outlineMat}
          >
            <cylinderGeometry args={[0.024, 0.024, 0.075, 8]} />
          </mesh>
        </group>
      </group>

      {/* Rotating Carousel Platform, Center Brass Pole, Horses, & Red/White Striped Canopy */}
      <group ref={rotorRef}>
        {/* Rotating floor turntable */}
        <mesh position={[0, 0.225, 0]} material={mats.whiteStripe}>
          <cylinderGeometry args={[0.43, 0.43, 0.03, 16]} />
        </mesh>

        {/* Central brass pole */}
        <mesh position={[0, 0.62, 0]} material={mats.brass} castShadow>
          <cylinderGeometry args={[0.042, 0.052, 0.82, 10]} />
        </mesh>
        <mesh position={[0, 0.62, 0]} scale={[1.3, 1.02, 1.3]} material={outlineMat}>
          <cylinderGeometry args={[0.042, 0.052, 0.82, 10]} />
        </mesh>

        {/* 4 Tiny Hanging Pastel Horses / Seats on Brass Rods */}
        {horses.map((idx) => {
          const ang = (idx / 4) * Math.PI * 2;
          const r = 0.28;
          const hx = Math.cos(ang) * r;
          const hz = Math.sin(ang) * r;
          return (
            <group key={`horse_${idx}`} position={[hx, 0, hz]} rotation={[0, -ang, 0]}>
              {/* Vertical brass hanger rod */}
              <mesh position={[0, 0.56, 0]} material={mats.brass}>
                <cylinderGeometry args={[0.011, 0.011, 0.64, 6]} />
              </mesh>
              {/* Bobbing miniature horse */}
              <group
                ref={(el) => {
                  horseRefs.current[idx] = el;
                }}
                position={[0, 0.44, 0]}
              >
                {/* Horse body */}
                <mesh material={mats.horseColors[idx]} castShadow>
                  <boxGeometry args={[0.085, 0.085, 0.165]} />
                </mesh>
                <mesh scale={[1.18, 1.18, 1.12]} material={outlineMat}>
                  <boxGeometry args={[0.085, 0.085, 0.165]} />
                </mesh>
                {/* Horse neck + head */}
                <mesh
                  position={[0, 0.068, 0.062]}
                  rotation={[0.35, 0, 0]}
                  material={mats.horseColors[idx]}
                >
                  <boxGeometry args={[0.06, 0.085, 0.065]} />
                </mesh>
                <mesh position={[0, 0.095, 0.092]} material={mats.horseColors[idx]}>
                  <boxGeometry args={[0.055, 0.048, 0.072]} />
                </mesh>
                {/* Tiny saddle */}
                <mesh position={[0, 0.046, 0]} material={mats.redStripe}>
                  <boxGeometry args={[0.09, 0.022, 0.065]} />
                </mesh>
              </group>
            </group>
          );
        })}

        {/* Striped Conical Roof (12 alternating crimson-red & warm-white wedges) */}
        <group position={[0, 0.9, 0]}>
          {wedges.map((i) => {
            const thetaStart = (i / 12) * Math.PI * 2;
            const thetaLength = (Math.PI * 2) / 12 + 0.008;
            const isRed = i % 2 === 0;
            return (
              <mesh
                key={`wedge_${i}`}
                position={[0, 0.16, 0]}
                material={isRed ? mats.redStripe : mats.whiteStripe}
                castShadow
              >
                <coneGeometry args={[0.53, 0.34, 2, 1, false, thetaStart, thetaLength]} />
              </mesh>
            );
          })}
          {/* Crisp ink outline around conical roof */}
          <mesh position={[0, 0.16, 0]} scale={[1.045, 1.05, 1.045]} material={outlineMat}>
            <coneGeometry args={[0.53, 0.34, 12]} />
          </mesh>
          {/* Scalloped roof trim band */}
          <mesh position={[0, -0.02, 0]} material={mats.brass}>
            <cylinderGeometry args={[0.535, 0.535, 0.045, 16]} />
          </mesh>
          <mesh position={[0, -0.02, 0]} scale={[1.03, 1.35, 1.03]} material={outlineMat}>
            <cylinderGeometry args={[0.535, 0.535, 0.045, 16]} />
          </mesh>
          {/* Brass spire finial + ball on top */}
          <mesh position={[0, 0.36, 0]} material={mats.brass}>
            <sphereGeometry args={[0.055, 10, 8]} />
          </mesh>
          <mesh position={[0, 0.36, 0]} scale={1.25} material={outlineMat}>
            <sphereGeometry args={[0.055, 10, 8]} />
          </mesh>
        </group>
      </group>
    </group>
  );
}

/**
 * Ep 8 Feature: Octagonal Gazebo / Lantern Pavilion framing the park bench.
 * Slender white ink-outlined corner posts, faceted octagonal conical paper roof,
 * and 8 hanging round paper lanterns glowing warmly at dusk & night.
 */
export function OctagonalLanternGazebo() {
  const gazeboEnabled = useWorldStore((s) => s.settings.gazeboEnabled);
  const lanternBoosted = useWorldStore((s) => s.lanternBoosted);
  const lanternMatsRef = useRef<(THREE.MeshStandardMaterial | null)[]>([]);
  const lightRef = useRef<THREE.PointLight>(null);
  const swayGroupRef = useRef<THREE.Group>(null);

  const halftoneTex = useMemo(() => getHalftonePaperTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  const mats = useMemo(() => {
    const post = new THREE.MeshToonMaterial({
      color: '#f4f2ec',
      gradientMap: toonGrad,
    });
    const roof = new THREE.MeshToonMaterial({
      color: '#ece9e1',
      map: halftoneTex,
      gradientMap: toonGrad,
    });
    const trim = new THREE.MeshToonMaterial({
      color: '#d8d5cd',
      gradientMap: toonGrad,
    });
    const cord = new THREE.MeshBasicMaterial({ color: ESPRESSO_INK });
    return { post, roof, trim, cord };
  }, [halftoneTex, toonGrad]);

  useEffect(() => {
    return () => {
      mats.post.dispose();
      mats.roof.dispose();
      mats.trim.dispose();
      mats.cord.dispose();
    };
  }, [mats]);

  const corners = useMemo(
    () =>
      Array.from({ length: 8 }, (_, i) => {
        const ang = (i / 8) * Math.PI * 2 + Math.PI / 8;
        return {
          x: Math.cos(ang) * 1.88,
          z: Math.sin(ang) * 1.88,
          lx: Math.cos(ang) * 2.02,
          lz: Math.sin(ang) * 2.02,
          ang,
        };
      }),
    [],
  );

  useFrame(({ clock }) => {
    if (!gazeboEnabled) return;
    const t = clock.getElapsedTime();
    const stSettings = worldStore.getState().settings;
    const effectiveHour = resolveEffectiveCircadianHour(
      worldStore.anim.circadianHour,
      stSettings.sunHeight,
    );
    const v = sampleCircadianVisuals(effectiveHour);
    const baseGlow = resolveLanternGlowFactor(
      stSettings.stringLights,
      lanternBoosted,
      v.lanternAutoGlow,
    );
    const glow =
      stSettings.stringLights === 'off'
        ? 0
        : stSettings.stringLights === 'on'
          ? 1.0
          : Math.max(lanternBoosted ? 0.95 : 0.22, baseGlow * 1.15);

    const glowBoost = miConfigRef.current.world.streetlampGlowIntensity;
    for (let i = 0; i < lanternMatsRef.current.length; i++) {
      const m = lanternMatsRef.current[i];
      if (m) {
        m.emissiveIntensity = glow > 0.01 ? glow * glowBoost * (0.95 + Math.sin(t * 2.1 + i) * 0.08) : 0;
        m.color.set(glow > 0.2 ? '#fff4d8' : '#e6e4de');
      }
    }
    if (lightRef.current) {
      lightRef.current.intensity = glow * glowBoost * (v.isNight ? 3.0 : 1.35);
    }
    if (swayGroupRef.current) {
      swayGroupRef.current.rotation.z = Math.sin(t * 1.1) * 0.012;
    }
  });

  if (!gazeboEnabled) return null;

  return (
    <group position={[4.75, 0, -3.9]} rotation={[0, -0.65, 0]}>
      {/* Low octagonal stone plinth rim */}
      <mesh position={[0, 0.025, 0]} material={mats.trim} receiveShadow>
        <cylinderGeometry args={[2.04, 2.1, 0.05, 8]} />
      </mesh>
      <mesh position={[0, 0.025, 0]} scale={[1.015, 1.35, 1.015]} material={outlineMat}>
        <cylinderGeometry args={[2.04, 2.1, 0.05, 8]} />
      </mesh>

      {/* 8 Slender White Ink-Outlined Corner Posts */}
      {corners.map((c, idx) => (
        <group key={`post_${idx}`} position={[c.x, 0, c.z]}>
          <mesh position={[0, 1.32, 0]} material={mats.post} castShadow>
            <cylinderGeometry args={[0.044, 0.052, 2.62, 6]} />
          </mesh>
          <mesh position={[0, 1.32, 0]} scale={[1.32, 1.01, 1.32]} material={outlineMat}>
            <cylinderGeometry args={[0.044, 0.052, 2.62, 6]} />
          </mesh>
        </group>
      ))}

      {/* Upper Eaves Ring */}
      <mesh position={[0, 2.64, 0]} material={mats.trim}>
        <cylinderGeometry args={[2.08, 2.08, 0.1, 8]} />
      </mesh>
      <mesh position={[0, 2.64, 0]} scale={[1.02, 1.32, 1.02]} material={outlineMat}>
        <cylinderGeometry args={[2.08, 2.08, 0.1, 8]} />
      </mesh>

      {/* Faceted Octagonal Conical Paper Roof */}
      <mesh position={[0, 3.28, 0]} material={mats.roof} castShadow>
        <coneGeometry args={[2.38, 1.24, 8]} />
      </mesh>
      <mesh position={[0, 3.28, 0]} scale={[1.025, 1.03, 1.025]} material={outlineMat}>
        <coneGeometry args={[2.38, 1.24, 8]} />
      </mesh>
      {/* Roof finial */}
      <mesh position={[0, 3.96, 0]} material={mats.post}>
        <sphereGeometry args={[0.1, 10, 8]} />
      </mesh>
      <mesh position={[0, 3.96, 0]} scale={1.18} material={outlineMat}>
        <sphereGeometry args={[0.1, 10, 8]} />
      </mesh>

      {/* 8 Hanging Round Paper Lantern Balls Around the Eaves */}
      <group ref={swayGroupRef}>
        {corners.map((c, idx) => (
          <group key={`lantern_${idx}`} position={[c.lx, 2.58, c.lz]}>
            {/* Hanging cord */}
            <mesh position={[0, -0.1, 0]} material={mats.cord}>
              <cylinderGeometry args={[0.008, 0.008, 0.2, 4]} />
            </mesh>
            {/* Round glowing paper lantern */}
            <mesh position={[0, -0.28, 0]}>
              <sphereGeometry args={[0.13, 10, 8]} />
              <meshStandardMaterial
                ref={(el) => {
                  lanternMatsRef.current[idx] = el;
                }}
                color="#fff4d8"
                emissive="#ffca6d"
                emissiveIntensity={0.35}
                roughness={0.85}
              />
            </mesh>
            <mesh position={[0, -0.28, 0]} scale={1.12} material={outlineMat}>
              <sphereGeometry args={[0.13, 10, 8]} />
            </mesh>
            {/* Tiny bottom tassel */}
            <mesh position={[0, -0.44, 0]} material={mats.cord}>
              <cylinderGeometry args={[0.008, 0.016, 0.08, 4]} />
            </mesh>
          </group>
        ))}
      </group>

      {/* Warm gazebo glow pointLight at dusk/night */}
      <pointLight
        ref={lightRef}
        position={[0, 2.15, 0]}
        color="#ffd48a"
        intensity={0.45}
        distance={8.5}
        decay={1.8}
      />
    </group>
  );
}

interface ButterflyState {
  id: number;
  color: string;
  phase: number;
  pos: THREE.Vector3;
  from: THREE.Vector3;
  to: THREE.Vector3;
  progress: number;
  duration: number;
  perchTimer: number;
  perchKind: 'world' | 'hat' | 'hand';
}

const BUTTERFLY_PALETTE = ['#d94343', '#4a7fc1', '#ecc340', '#eb7a53', '#62b388'];
const STATIC_PERCHES: [number, number, number][] = [
  [4.75, 1.12, -3.9], // bench backrest
  [-3.85, 2.02, -2.55], // easel top
  [5.45, 1.38, -0.35], // mailbox top
  [2.95, 0.62, -2.15], // stacked blocks
  [2.35, 1.35, -3.25], // carousel finial
  [-2.4, 1.85, -4.6], // tree branch edge
  [0.6, 1.15, -2.4], // open air hover
];
const CAROUSEL_PERCHES: [number, number, number][] = [
  [CAROUSEL_ANCHORS.gazebo[0], 3.74, CAROUSEL_ANCHORS.gazebo[2]],
  [CAROUSEL_ANCHORS.pineTree[0] - 0.35, 2.15, CAROUSEL_ANCHORS.pineTree[2] + 0.35],
  [CAROUSEL_ANCHORS.garden[0], 1.12, CAROUSEL_ANCHORS.garden[2]],
  [CAROUSEL_ANCHORS.easel[0], 1.88, CAROUSEL_ANCHORS.easel[2]],
  [CAROUSEL_ANCHORS.mailbox[0], 1.32, CAROUSEL_ANCHORS.mailbox[2]],
  [CAROUSEL_ANCHORS.mirror[0], 2.12, CAROUSEL_ANCHORS.mirror[2]],
  [CAROUSEL_ANCHORS.carousel[0], 1.42, CAROUSEL_ANCHORS.carousel[2]],
  [CAROUSEL_ANCHORS.blocks[0], 0.82, CAROUSEL_ANCHORS.blocks[2]],
];

/**
 * Crisp Red, Blue, and Yellow Ink-Outlined Perching Origami Butterflies + Caught Grey Butterfly.
 * Smoothly flies between perch points including Mi's live head/hand anchors and feeds Mi's head-first look.
 */
export function PerchingOrigamiButterflies() {
  const carousel = useCarouselStore();
  const ambientLife = useWorldStore((s) => s.settings.ambientLife);
  const tuneButterflyCount = useMiTuneConfig().world.butterflyCount;
  const effectiveCount = carousel.enabled
    ? carousel.era === 'white_void'
      ? 0
      : 3
    : getEffectiveButterflyCount(tuneButterflyCount, ambientLife);
  const butterflyBurstSeq = useWorldStore((s) => s.butterflyBurstSeq);
  const caughtButterfly = useWorldStore((s) => s.caughtButterfly);

  const groupRefs = useRef<(THREE.Group | null)[]>([]);
  const leftWingRefs = useRef<(THREE.Group | null)[]>([]);
  const rightWingRefs = useRef<(THREE.Group | null)[]>([]);
  const caughtGroupRef = useRef<THREE.Group>(null);
  const caughtLeftRef = useRef<THREE.Mesh>(null);
  const caughtRightRef = useRef<THREE.Mesh>(null);
  const caughtMatRef = useRef<THREE.MeshBasicMaterial>(null);
  const prevBurstSeqRef = useRef(butterflyBurstSeq);
  const focusPosRef = useRef<[number, number, number]>([0, 1.2, 0]);

  const tmpColor = useMemo(() => new THREE.Color(), []);
  const greyColor = useMemo(() => new THREE.Color('#98969c'), []);

  // Crisp origami winged-triangle geometry + charcoal ink outline edges
  const wingGeo = useMemo(() => {
    const shape = new THREE.Shape();
    shape.moveTo(0, 0);
    shape.lineTo(0.115, 0.068);
    shape.lineTo(0.088, -0.01);
    shape.lineTo(0.098, -0.066);
    shape.lineTo(0, -0.036);
    shape.closePath();
    return new THREE.ShapeGeometry(shape);
  }, []);

  const wingEdgesGeo = useMemo(() => new THREE.EdgesGeometry(wingGeo), [wingGeo]);
  const wingEdgeMat = useMemo(
    () => new THREE.LineBasicMaterial({ color: ESPRESSO_INK, toneMapped: false }),
    [],
  );

  useEffect(
    () => () => {
      wingGeo.dispose();
      wingEdgesGeo.dispose();
      wingEdgeMat.dispose();
    },
    [wingGeo, wingEdgesGeo, wingEdgeMat],
  );

  const statesRef = useRef<ButterflyState[]>([]);
  // Ensure pool matches up to 12 butterflies without recreating existing ones
  if (statesRef.current.length < 12) {
    const initialPerches = carouselLiveRef.enabled ? CAROUSEL_PERCHES : STATIC_PERCHES;
    for (let i = statesRef.current.length; i < 12; i++) {
      const start = initialPerches[i % initialPerches.length];
      const next = initialPerches[(i + 3) % initialPerches.length];
      statesRef.current.push({
        id: i,
        color: BUTTERFLY_PALETTE[i % BUTTERFLY_PALETTE.length],
        phase: i * 1.47,
        pos: new THREE.Vector3(start[0], start[1] + 0.25, start[2]),
        from: new THREE.Vector3(start[0], start[1] + 0.25, start[2]),
        to: new THREE.Vector3(next[0], next[1], next[2]),
        progress: (i * 0.23) % 1,
        duration: 3.4 + (i % 4) * 0.9,
        perchTimer: 0,
        perchKind: 'world',
      });
    }
  }

  const pickNextPerch = (bf: ButterflyState) => {
    const st = worldStore.getState();
    const anim = worldStore.anim;
    const trustChance = 0.16 + st.butterflyTrust * 0.36;
    const canPerchOnMi = !anim.isMoving && !anim.isDrawing && !anim.isSwingingNet;

    bf.from.copy(bf.pos);
    bf.progress = 0;
    bf.duration = 2.8 + Math.random() * 2.2;

    if (canPerchOnMi && Math.random() < trustChance) {
      const onHat = st.settings.wearHat ? Math.random() < 0.65 : Math.random() < 0.45;
      bf.perchKind = onHat ? 'hat' : 'hand';
      const anchor = onHat ? anim.hatPerchWorldPos : anim.handPerchWorldPos;
      bf.to.set(anchor[0], anchor[1] + 0.03, anchor[2]);
    } else {
      bf.perchKind = 'world';
      if (carouselLiveRef.enabled) {
        if (Math.random() < 0.42) {
          const angle = Math.random() * Math.PI * 2;
          const dist = 1.4 + Math.random() * (CAROUSEL_DISC_RADIUS * 0.62 - 1.4);
          bf.to.set(
            Math.cos(angle) * dist,
            0.95 + Math.random() * 1.45,
            Math.sin(angle) * dist,
          );
        } else {
          const pick = CAROUSEL_PERCHES[Math.floor(Math.random() * CAROUSEL_PERCHES.length)];
          bf.to.set(
            pick[0] + (Math.random() - 0.5) * 0.35,
            pick[1] + Math.random() * 0.18,
            pick[2] + (Math.random() - 0.5) * 0.35,
          );
        }
      } else {
        const clearingR = Math.max(6.0, miConfigRef.current.world.clearingRadius);
        // 45% chance to drift freely through the wider meadow air, 55% chance to perch on a live landmark
        if (Math.random() < 0.45) {
          const angle = Math.random() * Math.PI * 2;
          const dist = 1.8 + Math.random() * Math.max(2.0, clearingR * 0.72 - 1.8);
          bf.to.set(
            Math.cos(angle) * dist,
            0.95 + Math.random() * 1.35,
            Math.sin(angle) * dist,
          );
        } else {
          const liveLandmarks: { id: 'bench' | 'easel' | 'mailbox' | 'blocks' | 'carousel' | 'tree'; y: number }[] = [
            { id: 'bench', y: 1.12 },
            { id: 'easel', y: 2.02 },
            { id: 'mailbox', y: 1.38 },
            { id: 'blocks', y: 0.62 },
            { id: 'carousel', y: 1.35 },
            { id: 'tree', y: 1.85 },
          ];
          const visibleLandmarks = liveLandmarks.filter(
            (lm) => !worldEditStore.getEffectiveLandmarkXZ(lm.id).hidden,
          );
          if (visibleLandmarks.length === 0) {
            const angle = Math.random() * Math.PI * 2;
            const dist = 1.8 + Math.random() * Math.max(2.0, clearingR * 0.65 - 1.8);
            bf.to.set(Math.cos(angle) * dist, 1.1 + Math.random() * 1.1, Math.sin(angle) * dist);
          } else {
            const pick = visibleLandmarks[Math.floor(Math.random() * visibleLandmarks.length)];
            const pos = worldEditStore.getEffectiveLandmarkXZ(pick.id);
            bf.to.set(
              pos.x + (Math.random() - 0.5) * 0.45,
              pick.y + Math.random() * 0.25,
              pos.z + (Math.random() - 0.5) * 0.45,
            );
          }
        }
      }
    }
  };

  useFrame(({ clock }, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    const t = clock.getElapsedTime();
    const anim = worldStore.anim;
    const tuneWorld = miConfigRef.current.world;
    const speedScale = tuneWorld.butterflySpeed;
    const activeCount = carouselLiveRef.enabled
      ? carouselLiveRef.era === 'white_void'
        ? 0
        : 3
      : getEffectiveButterflyCount(
          tuneWorld.butterflyCount,
          worldStore.getState().settings.ambientLife,
        );

    if (activeCount <= 0) {
      anim.butterflyFocusPos = null;
      if (anim.butterflyPerchOnMi !== 'none') {
        worldStore.clearButterflyPerch();
      }
    }

    if (butterflyBurstSeq !== prevBurstSeqRef.current) {
      prevBurstSeqRef.current = butterflyBurstSeq;
      for (let i = 0; i < activeCount; i++) {
        statesRef.current[i].perchTimer = 0;
        pickNextPerch(statesRef.current[i]);
      }
    }

    let perchedAnchorNow: 'none' | 'hat' | 'hand' = 'none';
    let nearestDistSq = 2.6 * 2.6;
    let foundFocus = false;
    const [miX, , miZ] = anim.position;

    for (let i = 0; i < 12; i++) {
      const grp = groupRefs.current[i];
      if (!grp) continue;
      if (i >= activeCount) {
        grp.visible = false;
        continue;
      }
      grp.visible = true;

      const bf = statesRef.current[i];

      // Keep tracking Mi's live head/hand anchor smoothly while approaching or perched on her
      if (bf.perchKind === 'hat') {
        bf.to.set(
          anim.hatPerchWorldPos[0],
          anim.hatPerchWorldPos[1] + 0.04,
          anim.hatPerchWorldPos[2],
        );
      } else if (bf.perchKind === 'hand') {
        bf.to.set(
          anim.handPerchWorldPos[0],
          anim.handPerchWorldPos[1] + 0.04,
          anim.handPerchWorldPos[2],
        );
      }

      let isPerched = false;
      if (bf.perchTimer > 0) {
        isPerched = true;
        bf.perchTimer -= dt;
        // If Mi starts walking fast, flutter gently off her head/hand
        if (bf.perchKind !== 'world' && anim.isMoving) {
          bf.perchTimer = 0;
        }
        bf.pos.lerp(bf.to, Math.min(1, dt * 10));
        if (bf.perchKind === 'hat' || bf.perchKind === 'hand') {
          perchedAnchorNow = bf.perchKind;
        }
        if (bf.perchTimer <= 0) {
          pickNextPerch(bf);
        }
      } else {
        bf.progress += (dt * speedScale) / bf.duration;
        if (bf.progress >= 1) {
          bf.pos.copy(bf.to);
          bf.perchTimer = bf.perchKind !== 'world' ? 3.8 + Math.random() * 2.8 : 1.6 + Math.random() * 2.6;
          if (bf.perchKind === 'hat' || bf.perchKind === 'hand') {
            perchedAnchorNow = bf.perchKind;
            worldStore.notifyButterflyPerched(bf.perchKind);
          }
        } else {
          const u = bf.progress;
          const ease = u * u * (3 - 2 * u);
          const arcY = Math.sin(u * Math.PI) * 0.85;
          const flutterX = Math.sin(t * 3.8 * speedScale + bf.phase) * 0.14 * Math.sin(u * Math.PI);
          const prevX = bf.pos.x;
          const prevZ = bf.pos.z;
          bf.pos.set(
            THREE.MathUtils.lerp(bf.from.x, bf.to.x, ease) + flutterX,
            THREE.MathUtils.lerp(bf.from.y, bf.to.y, ease) + arcY,
            THREE.MathUtils.lerp(bf.from.z, bf.to.z, ease),
          );
          const dx = bf.pos.x - prevX;
          const dz = bf.pos.z - prevZ;
          if (dx * dx + dz * dz > 1e-6) {
            grp.rotation.y = Math.atan2(dx, dz);
          }
        }
      }

      grp.position.copy(bf.pos);

      // Feed nearest fluttering/perched butterfly position to Mi's head-first look tracker
      const dxMi = bf.pos.x - miX;
      const dzMi = bf.pos.z - miZ;
      const dSq = dxMi * dxMi + dzMi * dzMi;
      if (dSq < nearestDistSq) {
        nearestDistSq = dSq;
        focusPosRef.current[0] = bf.pos.x;
        focusPosRef.current[1] = bf.pos.y;
        focusPosRef.current[2] = bf.pos.z;
        foundFocus = true;
      }

      const flapSpeed = (isPerched ? 3.2 : 16.5) * speedScale;
      const flapAmp = isPerched ? 0.35 : 0.88;
      const flap = Math.sin(t * flapSpeed + bf.phase) * flapAmp + (isPerched ? 0.45 : 0.12);
      const lw = leftWingRefs.current[i];
      const rw = rightWingRefs.current[i];
      if (lw) lw.rotation.y = flap;
      if (rw) rw.rotation.y = -flap;
    }

    anim.butterflyFocusPos = foundFocus ? focusPosRef.current : null;

    if (perchedAnchorNow === 'none' && anim.butterflyPerchOnMi !== 'none') {
      worldStore.clearButterflyPerch();
    }

    // Render caught butterfly fluttering inside/near Mi's net, slowly fading grey
    if (caughtGroupRef.current && caughtButterfly) {
      const [hx, hy, hz] = anim.handPerchWorldPos;
      caughtGroupRef.current.position.set(
        hx + Math.sin(t * 6.5) * 0.04,
        hy + 0.52 + Math.cos(t * 5.2) * 0.035,
        hz + 0.14,
      );
      caughtGroupRef.current.rotation.y = t * 1.4;
      const slowFactor = 1 - caughtButterfly.greyProgress * 0.68;
      const flap = Math.sin(t * (13 * slowFactor)) * (0.75 * slowFactor) + 0.25;
      if (caughtLeftRef.current) caughtLeftRef.current.rotation.y = flap;
      if (caughtRightRef.current) caughtRightRef.current.rotation.y = -flap;
      if (caughtMatRef.current) {
        tmpColor.set(caughtButterfly.color).lerp(greyColor, caughtButterfly.greyProgress);
        caughtMatRef.current.color.copy(tmpColor);
      }
    }
  });

  const handleButterflyClick = (colorHex: string, e: ThreeEvent<MouseEvent>) => {
    if (worldEditStore.isEditMode()) return;
    if (worldStore.getState().drawMode || e.delta > 6) return;
    const st = worldStore.getState();
    if (
      !carouselLiveRef.enabled &&
      getEffectiveButterflyCount(
        miConfigRef.current.world.butterflyCount,
        st.settings.ambientLife,
      ) <= 0
    ) {
      return;
    }
    if (!isObjectActuallyVisible(e.object)) return;
    e.stopPropagation();
    soundEngine.unlock();
    if (st.heldProp === 'net') {
      worldStore.catchButterfly(colorHex);
    } else {
      worldStore.scatterButterflies('user');
    }
  };

  return (
    <group>
      {statesRef.current.slice(0, effectiveCount).map((bf, idx) => (
        <group
          key={`bf_${bf.id}`}
          ref={(el) => {
            groupRefs.current[idx] = el;
          }}
          userData={{ isButterfly: true }}
          position={[bf.pos.x, bf.pos.y, bf.pos.z]}
          onClick={(e) => handleButterflyClick(bf.color, e)}
          onPointerOver={(e) => {
            if (
              getEffectiveButterflyCount(
                miConfigRef.current.world.butterflyCount,
                worldStore.getState().settings.ambientLife,
              ) <= 0 ||
              !isObjectActuallyVisible(e.object)
            ) {
              return;
            }
            e.stopPropagation();
            const hasNet = worldStore.getState().heldProp === 'net';
            setPropHover(
              true,
              hasNet ? 'origami butterfly · tap to catch!' : 'origami butterfly · tap',
            );
          }}
          onPointerOut={() => setPropHover(false)}
        >
          {/* Tiny ink thorax */}
          <mesh rotation={[Math.PI / 2, 0, 0]}>
            <cylinderGeometry args={[0.008, 0.008, 0.065, 4]} />
            <meshBasicMaterial color={ESPRESSO_INK} toneMapped={false} />
          </mesh>
          {/* Right origami wing + crisp ink edge outline */}
          <group
            ref={(el) => {
              rightWingRefs.current[idx] = el;
            }}
            rotation={[Math.PI / 2, 0, 0]}
          >
            <mesh geometry={wingGeo}>
              <meshBasicMaterial color={bf.color} side={THREE.DoubleSide} toneMapped={false} />
            </mesh>
            <lineSegments geometry={wingEdgesGeo} material={wingEdgeMat} />
          </group>
          {/* Left origami wing (mirrored) + crisp ink edge outline */}
          <group
            ref={(el) => {
              leftWingRefs.current[idx] = el;
            }}
            rotation={[Math.PI / 2, 0, 0]}
            scale={[-1, 1, 1]}
          >
            <mesh geometry={wingGeo}>
              <meshBasicMaterial color={bf.color} side={THREE.DoubleSide} toneMapped={false} />
            </mesh>
            <lineSegments geometry={wingEdgesGeo} material={wingEdgeMat} />
          </group>
        </group>
      ))}

      {/* Caught butterfly inside Mi's net that gradually fades to grey */}
      {caughtButterfly && (
        <group
          ref={caughtGroupRef}
          onClick={(e) => {
            if (worldStore.getState().drawMode || e.delta > 6) return;
            e.stopPropagation();
            worldStore.releaseCaughtButterfly();
          }}
          onPointerOver={(e) => {
            e.stopPropagation();
            setPropHover(true, 'caught butterfly · tap to let it go');
          }}
          onPointerOut={() => setPropHover(false)}
        >
          <mesh rotation={[Math.PI / 2, 0, 0]}>
            <cylinderGeometry args={[0.009, 0.009, 0.07, 4]} />
            <meshBasicMaterial color={ESPRESSO_INK} toneMapped={false} />
          </mesh>
          <mesh ref={caughtRightRef} geometry={wingGeo} rotation={[Math.PI / 2, 0, 0]}>
            <meshBasicMaterial
              ref={caughtMatRef}
              color={caughtButterfly.color}
              side={THREE.DoubleSide}
              toneMapped={false}
            />
          </mesh>
          <mesh
            ref={caughtLeftRef}
            geometry={wingGeo}
            rotation={[Math.PI / 2, 0, 0]}
            scale={[-1, 1, 1]}
          >
            <meshBasicMaterial
              color={caughtButterfly.color}
              side={THREE.DoubleSide}
              toneMapped={false}
            />
          </mesh>
        </group>
      )}
    </group>
  );
}

/**
 * Ep 8.5 Feature: Neat 2x2 Flower Garden Patch on the left paper edge.
 * Hand-drawn colorful flowers sprout and bloom when watered or via `/spawn garden`.
 */
export function FlowerGardenPatch() {
  const groupRef = useRef<THREE.Group>(null);
  const gardenFlowers = useWorldStore((s) => s.gardenFlowers);
  const flowerRefs = useRef<(THREE.Group | null)[]>([]);

  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  const mats = useMemo(() => {
    const border = new THREE.MeshToonMaterial({ color: '#d7c9b6', gradientMap: toonGrad });
    const soil = new THREE.MeshToonMaterial({ color: '#69584d', gradientMap: toonGrad });
    const stem = new THREE.MeshToonMaterial({ color: '#5b8a57', gradientMap: toonGrad });
    const center = new THREE.MeshBasicMaterial({ color: '#f6d55c', toneMapped: false });
    const petals = ['#e05263', '#f4c542', '#5b8ee0', '#e586a6'].map(
      (c) => new THREE.MeshToonMaterial({ color: c, gradientMap: toonGrad }),
    );
    return { border, soil, stem, center, petals };
  }, [toonGrad]);

  useEffect(() => {
    registerPropObjectBounds('garden', groupRef.current, { minRadius: 0.72, maxRadius: 1.05 });
    return () => {
      unregisterPropObjectBounds('garden');
      mats.border.dispose();
      mats.soil.dispose();
      mats.stem.dispose();
      mats.center.dispose();
      mats.petals.forEach((m) => m.dispose());
    };
  }, [mats]);

  const plots: [number, number][] = [
    [-0.24, -0.24],
    [0.24, -0.24],
    [-0.24, 0.24],
    [0.24, 0.24],
  ];

  useFrame(({ clock }, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    const t = clock.getElapsedTime();
    for (let i = 0; i < 4; i++) {
      const fg = flowerRefs.current[i];
      if (!fg) continue;
      const targetScale = i < gardenFlowers ? 1 : 0.24;
      const next = THREE.MathUtils.damp(fg.scale.y, targetScale, 5.5, dt);
      fg.scale.set(next, next, next);
      fg.rotation.z = Math.sin(t * 2.0 + i * 1.4) * 0.065;
    }
  });

  const handleClick = (e: ThreeEvent<MouseEvent>) => {
    if (worldEditStore.isEditMode()) return;
    if (worldStore.getState().drawMode || e.delta > 6) return;
    e.stopPropagation();
    soundEngine.unlock();
    worldStore.focusLandmark('garden', { inspected: true });
    worldStore.bloomFlowerGarden('user');
  };

  return (
    <group
      ref={groupRef}
      position={[LANDMARKS.garden.x, 0, LANDMARKS.garden.z]}
      rotation={[0, 0.14, 0]}
      onClick={handleClick}
      onPointerOver={(e) => {
        e.stopPropagation();
        setPropHover(true, `flower garden (${gardenFlowers}/4) · tap to water`);
      }}
      onPointerOut={() => setPropHover(false)}
    >
      {/* Contact shadow */}
      <mesh position={[0, 0.01, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <planeGeometry args={[1.45, 1.45]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.36} depthWrite={false} />
      </mesh>

      {/* 2x2 Wooden Garden Frame */}
      <mesh position={[0, 0.06, 0]} material={mats.border} castShadow receiveShadow>
        <boxGeometry args={[1.08, 0.12, 1.08]} />
      </mesh>
      <mesh position={[0, 0.06, 0]} scale={[1.03, 1.2, 1.03]} material={outlineMat}>
        <boxGeometry args={[1.08, 0.12, 1.08]} />
      </mesh>

      {/* Dark Soil Bed */}
      <mesh position={[0, 0.115, 0]} material={mats.soil} receiveShadow>
        <boxGeometry args={[0.94, 0.03, 0.94]} />
      </mesh>

      {/* Cross wooden grid dividers */}
      <mesh position={[0, 0.132, 0]} material={mats.border}>
        <boxGeometry args={[0.96, 0.025, 0.04]} />
      </mesh>
      <mesh position={[0, 0.132, 0]} material={mats.border}>
        <boxGeometry args={[0.04, 0.025, 0.96]} />
      </mesh>

      {/* 4 Colorful Blooming Hand-Drawn Flowers */}
      {plots.map(([px, pz], idx) => (
        <group
          key={`plot_${idx}`}
          ref={(el) => {
            flowerRefs.current[idx] = el;
          }}
          position={[px, 0.125, pz]}
          scale={idx < gardenFlowers ? 1 : 0.24}
        >
          {/* Green stem */}
          <mesh position={[0, 0.16, 0]} material={mats.stem}>
            <cylinderGeometry args={[0.016, 0.022, 0.32, 6]} />
          </mesh>
          {/* Two little leaves */}
          <mesh position={[-0.045, 0.12, 0]} rotation={[0, 0, 0.6]} material={mats.stem}>
            <boxGeometry args={[0.08, 0.022, 0.04]} />
          </mesh>
          <mesh position={[0.045, 0.16, 0]} rotation={[0, 0, -0.6]} material={mats.stem}>
            <boxGeometry args={[0.08, 0.022, 0.04]} />
          </mesh>
          {/* Blossom head (5 petals + bright center) */}
          <group position={[0, 0.33, 0]} rotation={[0.25, idx * 0.8, 0]}>
            {[0, 1, 2, 3, 4].map((pIdx) => {
              const pa = (pIdx / 5) * Math.PI * 2;
              return (
                <group key={`p_${pIdx}`} position={[Math.cos(pa) * 0.068, 0, Math.sin(pa) * 0.068]}>
                  <mesh material={mats.petals[idx]}>
                    <sphereGeometry args={[0.048, 8, 6]} />
                  </mesh>
                  <mesh scale={1.18} material={outlineMat}>
                    <sphereGeometry args={[0.048, 8, 6]} />
                  </mesh>
                </group>
              );
            })}
            <mesh position={[0, 0.02, 0]} material={mats.center}>
              <sphereGeometry args={[0.044, 8, 6]} />
            </mesh>
          </group>
        </group>
      ))}
    </group>
  );
}

/**
 * Stackable Physics Stone Blocks (max 4):
 * Grey ink-outlined sketchbook blocks dropped into the clearing with lightweight
 * vertical gravity/stacking + head-bonk (!! + orbiting stars) & near-Mi startle (!).
 */
export function StackablePhysicsBlocks() {
  const count = useWorldStore((s) => s.physicsBlockCount);
  const carouselEnabled = useCarouselStore().enabled;
  const meshRefs = useRef<(THREE.Group | null)[]>([]);
  const eventsRef = useRef<BlockStepEvents>({ bonkedMi: false, startledMi: false, landedCount: 0 });
  const blockGeo = useMemo(() => new THREE.BoxGeometry(0.4, 0.4, 0.4), []);
  const edgeGeo = useMemo(() => new THREE.EdgesGeometry(blockGeo), [blockGeo]);
  const legacyBlockMat = useMemo(
    () =>
      new THREE.MeshToonMaterial({
        color: '#c9c6be',
        gradientMap: getToonGradientMap(),
      }),
    [],
  );
  const carouselBlockMat = useMemo(
    () =>
      createCarouselHalftoneMaterial({
        color: '#dfe2df',
        shadeFactor: 0.76,
        halftoneStrength: 0.74,
        dotScale: 3.8,
      }),
    [],
  );
  const blockMat = carouselEnabled ? carouselBlockMat : legacyBlockMat;
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const edgeMat = useMemo(
    () => new THREE.LineBasicMaterial({ color: ESPRESSO_INK, toneMapped: false }),
    [],
  );

  useEffect(
    () => () => {
      blockGeo.dispose();
      edgeGeo.dispose();
      legacyBlockMat.dispose();
      carouselBlockMat.dispose();
      edgeMat.dispose();
    },
    [blockGeo, edgeGeo, legacyBlockMat, carouselBlockMat, edgeMat],
  );

  useFrame((_, rawDelta) => {
    const blocks = worldStore.physicsBlocks;
    if (blocks.length === 0) {
      for (let i = 0; i < 4; i++) {
        const g = meshRefs.current[i];
        if (g) g.visible = false;
      }
      return;
    }

    const dt = Math.min(rawDelta, 0.05);
    const [miX, , miZ] = worldStore.anim.position;
    const miHeadY = worldStore.anim.isSitting && !worldStore.anim.isSittingOnGround ? 1.65 : 1.18;
    const ev = stepPhysicsBlocks(blocks, miX, miZ, miHeadY, dt, eventsRef.current);

    if (ev.bonkedMi) {
      if (carouselLiveRef.enabled) {
        carouselStore.triggerYumiDizzy(3600);
        worldStore.speakReaction({
          text: 'the blocks are mean.',
          mood: 'annoyed',
          gesture: 'hop',
          durationMs: 4200,
        });
      }
      worldStore.triggerMiBonk();
    } else if (ev.startledMi) {
      const b0 = blocks[blocks.length - 1];
      worldStore.triggerMiStartle([b0.x, b0.y, b0.z]);
    }
    if (ev.landedCount > 0) {
      soundEngine.playBlockThud();
    }

    for (let i = 0; i < 4; i++) {
      const g = meshRefs.current[i];
      if (!g) continue;
      const b = blocks[i];
      if (!b || b.carriedByMi) {
        g.visible = false;
        continue;
      }
      g.visible = true;
      g.position.set(b.x, b.y, b.z);
      g.rotation.y = b.rotY;
      // Subtle airborne tumble rotation settling smoothly to upright on landing
      const airTilt = b.grounded ? 0 : Math.sin(b.y * 2.8 + i) * 0.24;
      g.rotation.x += (airTilt - g.rotation.x) * Math.min(1, dt * 12);
      g.rotation.z += (airTilt * 0.7 - g.rotation.z) * Math.min(1, dt * 12);
    }
  });

  if (count === 0) return null;

  return (
    <group name="stackable_physics_blocks">
      {[0, 1, 2, 3].map((idx) => (
        <group
          key={`pblk_${idx}`}
          ref={(el) => {
            meshRefs.current[idx] = el;
          }}
          visible={false}
          onClick={(e) => {
            if (worldEditStore.isEditMode()) return;
            if (worldStore.getState().drawMode || e.delta > 6) return;
            e.stopPropagation();
            const b = worldStore.physicsBlocks[idx];
            if (!b) return;
            b.vy = 2.6;
            b.vx = (Math.random() - 0.5) * 1.4;
            b.vz = (Math.random() - 0.5) * 1.4;
            b.grounded = false;
            b.hasTriggeredStartle = false;
            soundEngine.playBlockThud();
            worldStore.setFocusTarget(
              {
                id: 'point_block',
                label: 'stone block',
                position: [b.x, 0, b.z],
                lookHeight: Math.max(0.25, b.y + 0.25),
                footprintRadius: 0.28,
                inspected: true,
              },
              { gaze: true },
            );
          }}
          onPointerOver={(e) => {
            e.stopPropagation();
            setPropHover(true, 'stone block · tap to nudge');
          }}
          onPointerOut={() => setPropHover(false)}
        >
          <mesh geometry={blockGeo} material={blockMat} castShadow receiveShadow />
          <mesh geometry={blockGeo} material={outlineMat} />
          <lineSegments geometry={edgeGeo} material={edgeMat} />
        </group>
      ))}
    </group>
  );
}

/**
 * Warm Glowing Portable Lantern near the bench/gazebo.
 * Tapping lets Mi pick it up in her orb hand and carry its soft amber glow around the clearing!
 */
export function PortableWarmLantern() {
  const groupRef = useRef<THREE.Group>(null);
  const lit = useWorldStore((s) => s.portableLanternLit);
  const carried = useWorldStore((s) => s.portableLanternCarried);
  const lightRef = useRef<THREE.PointLight>(null);
  const glowRef = useRef<THREE.MeshBasicMaterial>(null);
  const autoCarryCheckedRef = useRef(false);

  const mats = useMemo(() => {
    const gradientMap = getToonGradientMap();
    return {
      frame: new THREE.MeshToonMaterial({ color: '#3b3744', gradientMap }),
      outline: getInkOutlineMaterial(),
    };
  }, []);

  useEffect(() => {
    if (!carried) {
      registerPropObjectBounds('portable_lantern', groupRef.current, { minRadius: 0.36, maxRadius: 0.6 });
    } else {
      unregisterPropObjectBounds('portable_lantern');
    }
    return () => {
      unregisterPropObjectBounds('portable_lantern');
      mats.frame.dispose();
    };
  }, [mats, carried]);

  useFrame(({ clock }) => {
    const t = clock.getElapsedTime();
    const anim = worldStore.anim;
    const dimFactor = THREE.MathUtils.clamp(1.1 - anim.ambientLightLevel, 0.18, 1.0);

    // Gently auto-pick up the lantern when dusk/night settles and Mi is standing idle
    if (
      !carried &&
      !autoCarryCheckedRef.current &&
      anim.ambientLightLevel < 0.36 &&
      !anim.isMoving &&
      !anim.isDrawing &&
      anim.heldProp === 'none'
    ) {
      autoCarryCheckedRef.current = true;
      worldStore.togglePortableLantern('toggle_carry');
    } else if (anim.ambientLightLevel > 0.65) {
      autoCarryCheckedRef.current = false;
    }

    if (lightRef.current) {
      const flicker = 1.0 + Math.sin(t * 4.2) * 0.06 + Math.cos(t * 7.1) * 0.03;
      lightRef.current.intensity = lit && !carried ? (0.85 + dimFactor * 1.45) * flicker : 0;
    }
    if (glowRef.current) {
      glowRef.current.color.set(lit ? '#ffe099' : '#c9c4ba');
    }
  });

  if (carried) return null;

  return (
    <group
      ref={groupRef}
      name="portable_warm_lantern"
      position={[2.98, 0, -2.95]}
      onClick={(e) => {
        if (worldEditStore.isEditMode()) return;
        if (worldStore.getState().drawMode || e.delta > 6) return;
        e.stopPropagation();
        worldStore.togglePortableLantern('toggle_carry');
      }}
      onPointerOver={(e) => {
        e.stopPropagation();
        setPropHover(true, 'warm lantern · tap for Mi to carry');
      }}
      onPointerOut={() => setPropHover(false)}
    >
      {/* Base */}
      <mesh position={[0, 0.03, 0]} material={mats.frame} castShadow>
        <cylinderGeometry args={[0.105, 0.12, 0.06, 6]} />
      </mesh>
      <mesh position={[0, 0.03, 0]} material={mats.outline}>
        <cylinderGeometry args={[0.105, 0.12, 0.06, 6]} />
      </mesh>
      {/* Glowing amber glass core */}
      <mesh position={[0, 0.16, 0]}>
        <cylinderGeometry args={[0.078, 0.078, 0.21, 6]} />
        <meshBasicMaterial ref={glowRef} color={lit ? '#ffe099' : '#c9c4ba'} toneMapped={false} />
      </mesh>
      <mesh position={[0, 0.16, 0]} material={mats.outline}>
        <cylinderGeometry args={[0.078, 0.078, 0.21, 6]} />
      </mesh>
      {/* Peaked ink lantern roof */}
      <mesh position={[0, 0.31, 0]} material={mats.frame} castShadow>
        <coneGeometry args={[0.13, 0.1, 6]} />
      </mesh>
      <mesh position={[0, 0.31, 0]} material={mats.outline}>
        <coneGeometry args={[0.13, 0.1, 6]} />
      </mesh>
      {/* Carry wire ring */}
      <mesh position={[0, 0.365, 0]} material={mats.frame}>
        <torusGeometry args={[0.062, 0.01, 6, 14, Math.PI]} />
      </mesh>
      {/* Warm amber glow */}
      <pointLight
        ref={lightRef}
        position={[0, 0.22, 0]}
        color="#ffbe64"
        intensity={1.35}
        distance={5.5}
        decay={1.8}
      />
    </group>
  );
}


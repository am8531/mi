import { useEffect, useMemo, useRef, useState } from 'react';
import { useFrame, useThree, type ThreeEvent } from '@react-three/fiber';
import * as THREE from 'three';
import type { DrawOperation } from '../types';
import {
  CAROUSEL_INK,
  CAROUSEL_LANTERN_AMBER,
  UNIFIED_HALFTONE_DOT_SCALE,
  computeDynamicContactShadow,
  createCarouselHalftoneMaterial,
  getCarouselOutlineMaterial,
  getCrayonFlowerTexture,
  getCupMotionArcTexture,
  getMailboxEnvelopeIconTexture,
  resolveSeasonAtmosphereSpec,
} from './carouselMaterials';
import {
  ESPRESSO_INK,
  getCharmHeartBoilFrames,
  getMusicNoteTexture,
  getSoftContactShadowTexture,
} from './StudioMaterials';
import {
  CAROUSEL_ANCHORS,
  CAROUSEL_STATIC_COLLIDERS,
  CAROUSEL_WALKABLE_RADIUS,
  carouselLiveRef,
  carouselStore,
  useCarouselStore,
  type CarouselViewerFlower,
} from '../store/carouselStore';
import { useWorldStore, worldStore, type CanvasBridge } from '../store/worldStore';
import { worldEditStore } from '../store/worldEditStore';
import { soundEngine } from '../audio/soundEngine';
import { miWorldContinuity } from '../brain/miWorldContinuity';
import { userAvatarState } from '../character/userAvatarState';
import {
  buildOperationPaths,
  drawInkStroke,
  drawInkText,
  drawStampGrid,
  drawStampHangman,
  drawStampStar,
  eraseInkRegion,
  exportCanvasWithCoordGrid,
} from '../utils/inkEngine';
import { miBrainRuntime } from '../brain/miBrainRuntime';
import { miCortexRuntime } from '../brain/miCortexRuntime';
import { miEmotionState } from '../brain/miEmotionState';
import {
  pickCarouselActivityBundle,
  type CarouselDialogueActivity,
  type CarouselDialogueMood,
} from '../brain/carouselDialogueBank';
import {
  computeInkStrokeCentroidNormalized,
  computeRasterInkCentroidNormalized,
  hasActiveCanvasInk,
} from './gazeAndFocusMath';
import { registerPropObjectBounds, unregisterPropObjectBounds } from './propBoundsRegistry';

const CAROUSEL_EASEL_CANVAS_SIZE = 512;
const _propShadowOut = { scale: 1, opacity: 0.34, visible: true };

function mapCarouselEaselNormToWorld(nx: number, ny: number): [number, number, number] {
  const [ex, ey, ez] = CAROUSEL_ANCHORS.easel;
  const rotY = 0.62;
  const lx = (nx - 0.5) * 0.9;
  const ly = (0.5 - ny) * 0.9;
  const lz = 0.135;
  const cosR = Math.cos(rotY);
  const sinR = Math.sin(rotY);
  return [
    ex + lx * cosR + lz * sinR,
    ey + 1.28 + ly,
    ez - lx * sinR + lz * cosR,
  ];
}

function speakCarouselPropReaction(
  activity: CarouselDialogueActivity,
  mood: CarouselDialogueMood,
  options?: { durationMs?: number; overrideText?: string; forceHearts?: boolean },
) {
  const cs = carouselStore.getSnapshot();
  const bundle = pickCarouselActivityBundle(activity, mood, {
    grudgeScore: miEmotionState.getGrudgeScore(),
    era: cs.era,
    flowerCount: cs.viewerFlowers.length,
    noteCount: cs.treeNotes.length,
    mailCount: cs.mailArchive.length,
    wearingHat: cs.yumiWearHat,
  });
  const dur = options?.durationMs ?? 3800;
  worldStore.triggerTimedReaction(bundle.expression, dur, bundle.emoteCue, bundle.posture);
  if (bundle.dizzyMs) carouselStore.triggerYumiDizzy(bundle.dizzyMs);
  if (bundle.cheeringMs) carouselStore.triggerYumiCheering(bundle.cheeringMs);
  if (bundle.peekingMs) carouselStore.triggerYumiPeeking(bundle.peekingMs);
  worldStore.speakReaction({
    text: options?.overrideText ?? bundle.text,
    mood: bundle.mood,
    gesture: bundle.gesture,
    hearts: options?.forceHearts ?? (bundle.heartsAllowed && bundle.mood === 'happy'),
    durationMs: dur,
  });
}

const NOOP_RAYCAST: THREE.Object3D['raycast'] = () => {};

// Pre-allocated scratch math objects for zero-GC 60 FPS mirror reflection & rigid-body ball physics
const _mirrorWorldPos = new THREE.Vector3();
const _camWorldPos = new THREE.Vector3();
const _mirrorRotMat = new THREE.Matrix4();
const _camRotMat = new THREE.Matrix4();
const _mirrorNormal = new THREE.Vector3();
const _mirrorView = new THREE.Vector3();
const _mirrorLookAt = new THREE.Vector3();
const _mirrorTarget = new THREE.Vector3();
const _mirrorPlane = new THREE.Plane();
const _clipPlane = new THREE.Vector4();
const _clipQ = new THREE.Vector4();
const _upAxis = new THREE.Vector3(0, 1, 0);
const _rollAxis = new THREE.Vector3();
const _rollQuat = new THREE.Quaternion();

function setHover(active: boolean, label?: string) {
  if (typeof document === 'undefined') return;
  if (active && (worldStore.getState().drawMode || worldEditStore.isEditMode())) return;
  document.body.style.cursor = active ? 'pointer' : 'auto';
  worldStore.setHoveredLabel(active && label ? label : null);
}

// ============================================================================
// 1. Ep 8 Octagonal Pom-Pom Gazebo + Ep 4 Slatted Bench + Ep 6 Mini Carousel
// ============================================================================

function CarouselGazeboBenchAndMusicBox() {
  const carouselSpinning = useWorldStore((s) => s.carouselSpinning);
  const carouselWinding = useWorldStore((s) => s.carouselWinding);
  const carouselEnergy = useWorldStore((s) => s.carouselEnergy);

  const rotorRef = useRef<THREE.Group>(null);
  const crankRef = useRef<THREE.Group>(null);
  const horseRefs = useRef<(THREE.Group | null)[]>([]);
  const carouselNotesGroupRef = useRef<THREE.Group>(null);
  const carouselHeartMatRefs = useRef<(THREE.SpriteMaterial | null)[]>([]);
  const lastCarouselBoilRef = useRef(-1);
  const spinAngleRef = useRef(0);
  const spinVelRef = useRef(0);

  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const heartBoilFrames = useMemo(() => getCharmHeartBoilFrames(), []);
  const musicNoteTex = useMemo(() => getMusicNoteTexture(), []);

  const mats = useMemo(() => {
    const whiteHalf = createCarouselHalftoneMaterial({
      color: '#eceee9',
      shadeFactor: 0.78,
      halftoneStrength: 0.72,
      dotScale: UNIFIED_HALFTONE_DOT_SCALE,
    });
    const benchHalf = createCarouselHalftoneMaterial({
      color: '#dfe2df',
      shadeFactor: 0.76,
      halftoneStrength: 0.74,
      dotScale: UNIFIED_HALFTONE_DOT_SCALE,
    });
    const redStripe = createCarouselHalftoneMaterial({
      color: '#cc3b34',
      shadeFactor: 0.80,
      halftoneStrength: 0.42,
      dotScale: UNIFIED_HALFTONE_DOT_SCALE,
    });
    const creamStripe = createCarouselHalftoneMaterial({
      color: '#f5f3ec',
      shadeFactor: 0.82,
      halftoneStrength: 0.48,
      dotScale: UNIFIED_HALFTONE_DOT_SCALE,
    });
    const woodBase = createCarouselHalftoneMaterial({
      color: '#9e7048',
      shadeFactor: 0.78,
      halftoneStrength: 0.44,
      dotScale: UNIFIED_HALFTONE_DOT_SCALE,
    });
    const brass = createCarouselHalftoneMaterial({
      color: '#deb854',
      shadeFactor: 0.82,
      halftoneStrength: 0.36,
      dotScale: UNIFIED_HALFTONE_DOT_SCALE,
    });
    return { whiteHalf, benchHalf, redStripe, creamStripe, woodBase, brass };
  }, []);

  useEffect(() => {
    return () => {
      Object.values(mats).forEach((m) => m.dispose());
    };
  }, [mats]);

  const gazeboPosts = useMemo(
    () =>
      Array.from({ length: 8 }, (_, i) => {
        const ang = (i / 8) * Math.PI * 2 + Math.PI / 8;
        return { x: Math.cos(ang) * 1.78, z: Math.sin(ang) * 1.78 };
      }),
    [],
  );

  // Scalloped pom-pom spheres tucked neatly under the octagonal eaves (Ep 8–12)
  const pomPoms = useMemo(
    () =>
      Array.from({ length: 16 }, (_, i) => {
        const ang = (i / 16) * Math.PI * 2;
        return { x: Math.cos(ang) * 1.94, z: Math.sin(ang) * 1.94 };
      }),
    [],
  );

  const wedges = useMemo(() => Array.from({ length: 12 }, (_, i) => i), []);

  useFrame(({ clock }, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    const t = clock.getElapsedTime();

    // Realistic rotational inertia: speeds up smoothly when wound, coasts down naturally "until it stops"
    const targetVel = carouselSpinning
      ? 0.45 + carouselEnergy * 2.15
      : carouselWinding
        ? 0.55
        : 0;
    spinVelRef.current += (targetVel - spinVelRef.current) * (1 - Math.exp(-3.4 * dt));
    if (spinVelRef.current > 0.002) {
      spinAngleRef.current += dt * spinVelRef.current;
      if (rotorRef.current) {
        rotorRef.current.rotation.y = spinAngleRef.current;
      }
    }
    if (crankRef.current && carouselWinding) {
      crankRef.current.rotation.z -= dt * 7.8;
    }

    const activeBob = Math.min(1, spinVelRef.current / 1.4);
    for (let i = 0; i < 4; i++) {
      const hg = horseRefs.current[i];
      if (!hg) continue;
      hg.position.y = 0.36 + Math.sin(t * 4.2 + i * Math.PI * 0.5) * (0.044 * activeBob);
    }

    // Ep 6 floating 6-FPS boiling pink crayon hearts & crisp ink music notes rising while spinning
    if (carouselNotesGroupRef.current) {
      const showFloaters = carouselSpinning || spinVelRef.current > 0.22;
      carouselNotesGroupRef.current.visible = showFloaters;
      if (showFloaters) {
        const boilIdx = Math.floor(t * 6) % heartBoilFrames.length;
        if (boilIdx !== lastCarouselBoilRef.current) {
          lastCarouselBoilRef.current = boilIdx;
          const tex = heartBoilFrames[boilIdx];
          for (let i = 0; i < carouselHeartMatRefs.current.length; i++) {
            const m = carouselHeartMatRefs.current[i];
            if (m) {
              m.map = tex;
              m.needsUpdate = true;
            }
          }
        }
        const children = carouselNotesGroupRef.current.children;
        for (let i = 0; i < children.length; i++) {
          const phase = (t * 0.42 + i * 0.25) % 1;
          const ang = t * 1.15 + i * Math.PI * 0.5;
          const rad = 0.22 + phase * 0.28;
          children[i].position.set(
            Math.cos(ang) * rad,
            1.02 + phase * 0.88,
            Math.sin(ang) * rad,
          );
          const sc = Math.sin(phase * Math.PI) * (i % 2 === 0 ? 0.24 : 0.21);
          children[i].scale.setScalar(Math.max(0.001, sc));
        }
      }
    }
  });

  return (
    <group name="carousel_gazebo_bench_musicbox">
      {/* Ep 8 White Halftone Octagonal Gazebo Pavilion */}
      <group position={CAROUSEL_ANCHORS.gazebo} rotation={[0, 0.36, 0]}>
        {/* Signature soft circular gazebo ground shadow disc (polygonOffset prevents Android Z-fighting) */}
        <mesh position={[0, 0.015, 0]} rotation={[-Math.PI / 2, 0, 0]} raycast={NOOP_RAYCAST} renderOrder={2}>
          <circleGeometry args={[2.16, 40]} />
          <meshBasicMaterial
            color="#9aa4b4"
            transparent
            opacity={0.22}
            depthWrite={false}
            toneMapped={false}
            polygonOffset
            polygonOffsetFactor={-3}
            polygonOffsetUnits={-3}
          />
        </mesh>

        {/* 8 Slender Octagonal Halftone Posts */}
        {gazeboPosts.map((p, idx) => (
          <group key={`gpost_${idx}`} position={[p.x, 0, p.z]}>
            <mesh position={[0, 1.32, 0]} material={mats.whiteHalf} castShadow receiveShadow>
              <cylinderGeometry args={[0.052, 0.058, 2.64, 6]} />
            </mesh>
            <mesh position={[0, 1.32, 0]} scale={[1.34, 1.008, 1.34]} material={outlineMat}>
              <cylinderGeometry args={[0.052, 0.058, 2.64, 6]} />
            </mesh>
          </group>
        ))}

        {/* Faceted Octagonal Conical Roof */}
        <mesh position={[0, 3.06, 0]} material={mats.whiteHalf} castShadow receiveShadow>
          <coneGeometry args={[2.16, 0.92, 8]} />
        </mesh>
        <mesh position={[0, 3.06, 0]} scale={[1.028, 1.036, 1.028]} material={outlineMat}>
          <coneGeometry args={[2.16, 0.92, 8]} />
        </mesh>

        {/* Top Finial Sphere */}
        <mesh position={[0, 3.58, 0]} material={mats.whiteHalf} castShadow>
          <sphereGeometry args={[0.11, 10, 8]} />
        </mesh>
        <mesh position={[0, 3.58, 0]} scale={1.18} material={outlineMat}>
          <sphereGeometry args={[0.11, 10, 8]} />
        </mesh>

        {/* 16 Scalloped Round Halftone Pom-Pom Balls tucked under eaves */}
        {pomPoms.map((pp, idx) => (
          <group key={`pom_${idx}`} position={[pp.x, 2.54, pp.z]}>
            <mesh material={mats.whiteHalf} castShadow>
              <sphereGeometry args={[0.155, 10, 8]} />
            </mesh>
            <mesh scale={1.14} material={outlineMat}>
              <sphereGeometry args={[0.155, 10, 8]} />
            </mesh>
          </group>
        ))}

        {/* Ep 4 Slatted Halftone Park Bench inside Gazebo */}
        <group
          position={[0.04, 0, -0.1]}
          rotation={[0, -0.08, 0]}
          onPointerOver={(e) => {
            e.stopPropagation();
            setHover(true, 'bench · tap for mi to sit');
          }}
          onPointerOut={() => setHover(false)}
          onClick={(e) => {
            if (worldStore.getState().drawMode || e.delta > 6) return;
            e.stopPropagation();
            soundEngine.unlock();
            worldStore.commandWalkTo(
              CAROUSEL_ANCHORS.benchSeat[0] + 0.35,
              CAROUSEL_ANCHORS.benchSeat[2] + 0.55,
              true,
            );
            worldStore.recordPhysicalEvent('[user invited Mi to sit on the gazebo bench]');
            speakCarouselPropReaction('gazebo_bench', 'happy', { durationMs: 3600 });
          }}
        >
          {/* 3 Horizontal Seat Slats */}
          {[-0.17, 0, 0.17].map((zOff, i) => (
            <group key={`bs_${i}`} position={[0, 0.47, zOff]}>
              <mesh material={mats.benchHalf} castShadow receiveShadow>
                <boxGeometry args={[1.64, 0.055, 0.12]} />
              </mesh>
              <mesh material={outlineMat} scale={[1.024, 1.38, 1.18]}>
                <boxGeometry args={[1.64, 0.055, 0.12]} />
              </mesh>
            </group>
          ))}
          {/* 2 Backrest Slats */}
          {[0.74, 0.96].map((yOff, i) => (
            <group key={`bb_${i}`} position={[0, yOff, -0.25]} rotation={[-0.14, 0, 0]}>
              <mesh material={mats.benchHalf} castShadow receiveShadow>
                <boxGeometry args={[1.64, 0.12, 0.05]} />
              </mesh>
              <mesh material={outlineMat} scale={[1.024, 1.18, 1.44]}>
                <boxGeometry args={[1.64, 0.12, 0.05]} />
              </mesh>
            </group>
          ))}
          {/* Bench Legs & Uprights */}
          {[-0.68, 0.68].map((xOff, i) => (
            <group key={`bl_${i}`} position={[xOff, 0, 0]}>
              <mesh position={[0, 0.24, 0.16]} material={mats.benchHalf} castShadow>
                <boxGeometry args={[0.08, 0.48, 0.08]} />
              </mesh>
              <mesh position={[0, 0.24, 0.16]} material={outlineMat} scale={[1.25, 1.04, 1.25]}>
                <boxGeometry args={[0.08, 0.48, 0.08]} />
              </mesh>
              <mesh position={[0, 0.51, -0.22]} material={mats.benchHalf} castShadow>
                <boxGeometry args={[0.08, 1.02, 0.08]} />
              </mesh>
              <mesh position={[0, 0.51, -0.22]} material={outlineMat} scale={[1.25, 1.03, 1.25]}>
                <boxGeometry args={[0.08, 1.02, 0.08]} />
              </mesh>
            </group>
          ))}
        </group>
      </group>

      {/* Ep 6 Mini Red-and-White Wind-Up Carousel Music Box right outside Gazebo */}
      <group
        position={CAROUSEL_ANCHORS.carousel}
        onPointerOver={(e) => {
          e.stopPropagation();
          setHover(
            true,
            carouselSpinning || carouselWinding
              ? 'mini carousel · tap to stop'
              : 'mini carousel · tap to wind',
          );
        }}
        onPointerOut={() => setHover(false)}
        onClick={(e) => {
          if (worldStore.getState().drawMode || e.delta > 6) return;
          e.stopPropagation();
          soundEngine.unlock();
          worldStore.toggleCarousel('user');
        }}
      >
        <mesh position={[0, 0.016, 0]} rotation={[-Math.PI / 2, 0, 0]} raycast={NOOP_RAYCAST} renderOrder={2}>
          <circleGeometry args={[0.56, 24]} />
          <meshBasicMaterial map={shadowTex} transparent opacity={0.38} depthWrite={false} polygonOffset polygonOffsetFactor={-3} polygonOffsetUnits={-3} />
        </mesh>

        {/* Wooden Pedestal Base */}
        <mesh position={[0, 0.075, 0]} material={mats.woodBase} castShadow>
          <cylinderGeometry args={[0.38, 0.43, 0.15, 14]} />
        </mesh>
        <mesh position={[0, 0.075, 0]} scale={[1.06, 1.15, 1.06]} material={outlineMat}>
          <cylinderGeometry args={[0.38, 0.43, 0.15, 14]} />
        </mesh>

        {/* Side Wind-Up Crank Handle */}
        <group position={[0.4, 0.085, 0.08]}>
          <mesh rotation={[0, 0, Math.PI / 2]} material={mats.brass}>
            <cylinderGeometry args={[0.016, 0.016, 0.12, 8]} />
          </mesh>
          <group ref={crankRef} position={[0.065, 0, 0]}>
            <mesh position={[0, 0.045, 0]} material={mats.brass}>
              <boxGeometry args={[0.018, 0.1, 0.018]} />
            </mesh>
            <mesh position={[0.036, 0.088, 0]} rotation={[0, 0, Math.PI / 2]} material={mats.redStripe}>
              <cylinderGeometry args={[0.02, 0.02, 0.065, 8]} />
            </mesh>
          </group>
        </group>

        <group ref={rotorRef}>
          <mesh position={[0, 0.165, 0]} material={mats.creamStripe}>
            <cylinderGeometry args={[0.35, 0.35, 0.025, 14]} />
          </mesh>
          <mesh position={[0, 0.49, 0]} material={mats.brass} castShadow>
            <cylinderGeometry args={[0.035, 0.042, 0.68, 8]} />
          </mesh>
          <mesh position={[0, 0.49, 0]} scale={[1.35, 1.03, 1.35]} material={outlineMat}>
            <cylinderGeometry args={[0.035, 0.042, 0.68, 8]} />
          </mesh>

          {[0, 1, 2, 3].map((i) => {
            const ang = (i / 4) * Math.PI * 2;
            return (
              <group
                key={`mh_${i}`}
                position={[Math.cos(ang) * 0.22, 0, Math.sin(ang) * 0.22]}
                rotation={[0, -ang, 0]}
              >
                <mesh position={[0, 0.46, 0]} material={mats.brass}>
                  <cylinderGeometry args={[0.009, 0.009, 0.56, 6]} />
                </mesh>
                <group
                  ref={(el) => {
                    horseRefs.current[i] = el;
                  }}
                  position={[0, 0.36, 0]}
                >
                  <mesh material={mats.creamStripe} castShadow>
                    <boxGeometry args={[0.068, 0.072, 0.135]} />
                  </mesh>
                  <mesh scale={[1.22, 1.22, 1.15]} material={outlineMat}>
                    <boxGeometry args={[0.068, 0.072, 0.135]} />
                  </mesh>
                  <mesh position={[0, 0.038, 0]} material={mats.redStripe}>
                    <boxGeometry args={[0.074, 0.02, 0.056]} />
                  </mesh>
                </group>
              </group>
            );
          })}

          {/* 12 Alternating Red & Cream Roof Wedges */}
          <group position={[0, 0.72, 0]}>
            {wedges.map((w) => (
              <mesh
                key={`mw_${w}`}
                position={[0, 0.13, 0]}
                material={w % 2 === 0 ? mats.redStripe : mats.creamStripe}
                castShadow
              >
                <coneGeometry
                  args={[0.42, 0.28, 2, 1, false, (w / 12) * Math.PI * 2, (Math.PI * 2) / 12 + 0.01]}
                />
              </mesh>
            ))}
            <mesh position={[0, 0.13, 0]} scale={[1.05, 1.06, 1.05]} material={outlineMat}>
              <coneGeometry args={[0.42, 0.28, 12]} />
            </mesh>
            <mesh position={[0, 0.295, 0]} material={mats.brass}>
              <sphereGeometry args={[0.048, 8, 8]} />
            </mesh>
            <mesh position={[0, 0.295, 0]} scale={1.25} material={outlineMat}>
              <sphereGeometry args={[0.048, 8, 8]} />
            </mesh>
          </group>
        </group>

        {/* Ep 6 Floating 6-FPS Boiling Crayon Hearts & Black Ink Music Notes while Carousel Plays */}
        <group ref={carouselNotesGroupRef} visible={false} raycast={NOOP_RAYCAST}>
          {[0, 1, 2, 3].map((idx) => (
            <sprite key={`cfloat_${idx}`} position={[0, 1.1, 0]} raycast={NOOP_RAYCAST}>
              {idx % 2 === 0 ? (
                <spriteMaterial
                  ref={(m) => {
                    carouselHeartMatRefs.current[idx >> 1] = m;
                  }}
                  map={heartBoilFrames[0]}
                  transparent
                  depthWrite={false}
                  toneMapped={false}
                />
              ) : (
                <spriteMaterial
                  map={musicNoteTex}
                  transparent
                  depthWrite={false}
                  toneMapped={false}
                />
              )}
            </sprite>
          ))}
        </group>
      </group>
    </group>
  );
}

// ============================================================================
// 2. Ep 9 Mixed-Media 2D Crayon-Scribble Flower Cluster (ZERO Name Labels!)
//    + Interactive Halftone Watering Can (`ep09_clean_06_t4_39.png`)
// ============================================================================

function CrayonFlowerBillboard({ flower, index }: { flower: CarouselViewerFlower; index: number }) {
  const tex = useMemo(
    () => getCrayonFlowerTexture(flower.style, flower.colorHex),
    [flower.style, flower.colorHex],
  );
  const groupRef = useRef<THREE.Group>(null);
  const phase = useMemo(() => index * 1.37, [index]);
  // Newly planted flowers (beyond initial 12) pop-grow with an elastic spring overshoot!
  const growAgeRef = useRef(index >= 12 ? 0 : 10);

  useFrame(({ clock }, rawDelta) => {
    if (!groupRef.current) return;
    const t = clock.getElapsedTime();
    const dt = Math.min(rawDelta, 0.08);
    if (growAgeRef.current < 0.7) {
      growAgeRef.current += dt;
      const u = Math.min(1, growAgeRef.current / 0.55);
      // Elastic spring overshoot: 0 -> 1.16 -> 1.0
      const sc =
        u >= 1
          ? 1
          : 1 - Math.pow(1 - u, 3) * Math.cos(u * Math.PI * 2.2) + Math.sin(u * Math.PI) * 0.16;
      groupRef.current.scale.setScalar(Math.max(0.01, sc));
    } else if (groupRef.current.scale.x !== 1) {
      groupRef.current.scale.setScalar(1);
    }
    // Gentle breeze + subtle 5-FPS hand-drawn stepped boil wobble
    const boilStep = Math.floor(t * 5);
    const boilWobble = Math.sin(boilStep * 1.73 + phase) * 0.016;
    groupRef.current.rotation.z = Math.sin(t * 1.35 + phase) * 0.042 + boilWobble;
  });

  const planeW = 0.62 * flower.scale;
  const planeH = flower.height;

  return (
    <group
      ref={groupRef}
      position={[flower.offsetX, 0, flower.offsetZ]}
      rotation={[0, flower.rotY, 0]}
    >
      <mesh position={[0, planeH * 0.48, 0]}>
        <planeGeometry args={[planeW, planeH]} />
        <meshBasicMaterial
          map={tex}
          transparent
          alphaTest={0.14}
          side={THREE.DoubleSide}
          toneMapped={false}
        />
      </mesh>
    </group>
  );
}

const WATER_DROP_COUNT = 10;

function CarouselCrayonGarden() {
  const viewerFlowers = useCarouselStore().viewerFlowers;
  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const wateringCanRef = useRef<THREE.Group>(null);
  const waterDropsRef = useRef<THREE.Group>(null);
  const waterTimerRef = useRef(0);
  const waterPlantedRef = useRef(false);

  const { canMat, dropMat } = useMemo(
    () => ({
      canMat: createCarouselHalftoneMaterial({
        color: '#e2e4e1',
        shadeFactor: 0.78,
        halftoneStrength: 0.68,
        dotScale: UNIFIED_HALFTONE_DOT_SCALE,
      }),
      dropMat: new THREE.MeshBasicMaterial({
        color: '#5b8cc4',
        toneMapped: false,
      }),
    }),
    [],
  );

  useEffect(() => {
    return () => {
      canMat.dispose();
      dropMat.dispose();
    };
  }, [canMat, dropMat]);

  const lastWaterSeqRef = useRef(carouselLiveRef.waterFlowersSeq);

  useFrame(({ clock }, rawDelta) => {
    const dt = Math.min(rawDelta, 0.06);
    const t = clock.getElapsedTime();
    if (carouselLiveRef.waterFlowersSeq !== lastWaterSeqRef.current) {
      lastWaterSeqRef.current = carouselLiveRef.waterFlowersSeq;
      waterTimerRef.current = 2.45;
      waterPlantedRef.current = false;
      soundEngine.playWaterPour();
      carouselStore.pickUpWorldObject('watering_can');
    }
    if (waterTimerRef.current > 0) {
      waterTimerRef.current = Math.max(0, waterTimerRef.current - dt);
      const progress = 1 - waterTimerRef.current / 2.45;
      // Bloom a new anonymous crayon flower partway through pouring
      if (!waterPlantedRef.current && progress > 0.48) {
        waterPlantedRef.current = true;
        soundEngine.playPaperPop();
        carouselStore.plantViewerFlower();
      }
      const pourCurve = Math.sin(Math.min(1, progress) * Math.PI);
      if (wateringCanRef.current) {
        // Physically lift the actual 3D watering can into Yumi's hands if she is near, else lift cleanly in place!
        const [gx, , gz] = CAROUSEL_ANCHORS.garden;
        const canWorldX = gx + 0.92;
        const canWorldZ = gz + 0.42;
        const distMi = Math.hypot(
          worldStore.anim.position[0] - canWorldX,
          worldStore.anim.position[2] - canWorldZ,
        );
        if (distMi < 2.2) {
          const [cx, cy, cz] = carouselLiveRef.carryAnchorWorldPos;
          const dx = cx - canWorldX;
          const dz = cz - canWorldZ;
          // Transform into parent group rotated by -2.55 rad around Y
          const cosR = Math.cos(2.55);
          const sinR = Math.sin(2.55);
          const lx = dx * cosR - dz * sinR;
          const lz = dx * sinR + dz * cosR;
          const ease = 1 - Math.exp(-10 * dt);
          wateringCanRef.current.position.x += (lx * pourCurve - wateringCanRef.current.position.x) * ease;
          wateringCanRef.current.position.y += (Math.max(0.18, cy - 0.1) * pourCurve - wateringCanRef.current.position.y) * ease;
          wateringCanRef.current.position.z += (lz * pourCurve - wateringCanRef.current.position.z) * ease;
        } else {
          wateringCanRef.current.position.y = pourCurve * 0.34;
        }
        wateringCanRef.current.rotation.z = -pourCurve * 0.78;
      }
      if (waterDropsRef.current) {
        waterDropsRef.current.visible = pourCurve > 0.25;
        const children = waterDropsRef.current.children;
        for (let i = 0; i < children.length; i++) {
          const u = (t * 2.4 + i / WATER_DROP_COUNT) % 1;
          // Parabolic stream arching out of the watering can spout onto the flowers
          const sx = 0.28 + u * 0.42 + Math.sin(i * 2.1) * 0.04;
          const sy = 0.24 + u * 0.06 - u * u * 0.56;
          const sz = Math.cos(i * 1.9) * 0.06 * u;
          children[i].position.set(sx, sy, sz);
          const sc = Math.sin(u * Math.PI) * 1.15;
          children[i].scale.setScalar(Math.max(0.01, sc));
        }
      }
      if (waterTimerRef.current <= 0 && carouselLiveRef.carriedObject === 'watering_can') {
        carouselStore.dropOrThrowCarriedObject('drop');
      }
    } else {
      if (wateringCanRef.current) {
        const settle = Math.min(1, dt * 9);
        wateringCanRef.current.position.x += (0 - wateringCanRef.current.position.x) * settle;
        wateringCanRef.current.position.y += (0 - wateringCanRef.current.position.y) * settle;
        wateringCanRef.current.position.z += (0 - wateringCanRef.current.position.z) * settle;
        wateringCanRef.current.rotation.z += (0 - wateringCanRef.current.rotation.z) * settle;
      }
      if (waterDropsRef.current && waterDropsRef.current.visible) {
        waterDropsRef.current.visible = false;
      }
    }
  });

  return (
    <group
      name="carousel_crayon_garden"
      position={CAROUSEL_ANCHORS.garden}
      onPointerOver={(e) => {
        e.stopPropagation();
        setHover(true, 'crayon flower garden · tap to bloom');
      }}
      onPointerOut={() => setHover(false)}
      onClick={(e) => {
        if (worldStore.getState().drawMode || e.delta > 6) return;
        e.stopPropagation();
        soundEngine.unlock();
        soundEngine.playPaperPop();
        carouselStore.plantViewerFlower();
        worldStore.recordPhysicalEvent('[user planted a new crayon flower in the garden]');
        worldStore.commandWalkTo(
          CAROUSEL_ANCHORS.garden[0] + 1.45,
          CAROUSEL_ANCHORS.garden[2] - 0.15,
          false,
        );
        speakCarouselPropReaction('garden', 'happy', { durationMs: 3600, forceHearts: true });
      }}
    >
      {/* Organic mixed-media crayon-scribble flowers growing directly out of the disc (zero boxes, zero names!) */}
      {viewerFlowers.map((fl, idx) => (
        <CrayonFlowerBillboard key={fl.id} flower={fl} index={idx} />
      ))}

      {/* Interactive Halftone Watering Can sitting beside the flower patch (`ep09_clean_06_t4_39.png`) */}
      <group
        position={[0.92, 0, 0.42]}
        rotation={[0, -2.55, 0]}
        onPointerOver={(e) => {
          e.stopPropagation();
          setHover(true, 'watering can · tap to water flowers');
        }}
        onPointerOut={() => setHover(false)}
        onClick={(e) => {
          if (worldStore.getState().drawMode || e.delta > 6) return;
          e.stopPropagation();
          soundEngine.unlock();
          soundEngine.playWaterPour();
          carouselStore.triggerWaterFlowers('user');
          carouselStore.pickUpWorldObject('watering_can');
          waterTimerRef.current = 2.45;
          waterPlantedRef.current = false;
          worldStore.commandWalkTo(
            CAROUSEL_ANCHORS.garden[0] + 1.38,
            CAROUSEL_ANCHORS.garden[2] + 0.55,
            false,
          );
          worldStore.anim.lookTarget = [
            CAROUSEL_ANCHORS.garden[0],
            0.45,
            CAROUSEL_ANCHORS.garden[2],
          ];
          worldStore.recordPhysicalEvent('[user watered the crayon flowers with the watering can]');
          speakCarouselPropReaction('garden', 'happy', { durationMs: 3600, forceHearts: true });
        }}
      >
        <mesh position={[0, 0.016, 0]} rotation={[-Math.PI / 2, 0, 0]} raycast={NOOP_RAYCAST} renderOrder={2}>
          <circleGeometry args={[0.26, 16]} />
          <meshBasicMaterial map={shadowTex} transparent opacity={0.36} depthWrite={false} polygonOffset polygonOffsetFactor={-3} polygonOffsetUnits={-3} />
        </mesh>
        <group ref={wateringCanRef}>
          {/* Can body */}
          <mesh position={[0, 0.15, 0]} material={canMat} castShadow>
            <cylinderGeometry args={[0.125, 0.145, 0.28, 12]} />
          </mesh>
          <mesh position={[0, 0.15, 0]} scale={[1.1, 1.06, 1.1]} material={outlineMat}>
            <cylinderGeometry args={[0.125, 0.145, 0.28, 12]} />
          </mesh>
          {/* Spout */}
          <mesh position={[0.19, 0.19, 0]} rotation={[0, 0, -0.78]} material={canMat} castShadow>
            <cylinderGeometry args={[0.022, 0.036, 0.26, 8]} />
          </mesh>
          <mesh position={[0.19, 0.19, 0]} rotation={[0, 0, -0.78]} scale={[1.35, 1.04, 1.35]} material={outlineMat}>
            <cylinderGeometry args={[0.022, 0.036, 0.26, 8]} />
          </mesh>
          {/* Handle loop */}
          <mesh position={[-0.14, 0.17, 0]} rotation={[0, Math.PI / 2, 0]} material={canMat}>
            <torusGeometry args={[0.095, 0.018, 6, 14, Math.PI * 1.4]} />
          </mesh>
          {/* Animated ink raindrops pouring out of the spout while tilting */}
          <group ref={waterDropsRef} visible={false} raycast={NOOP_RAYCAST}>
            {Array.from({ length: WATER_DROP_COUNT }, (_, i) => (
              <mesh key={`wdrop_${i}`} material={dropMat} raycast={NOOP_RAYCAST}>
                <sphereGeometry args={[0.019, 6, 6]} />
              </mesh>
            ))}
          </group>
        </group>
      </group>
    </group>
  );
}

// ============================================================================
// 3. Ep 6 Animated Hand-Drawn Boiling Ink 3x3 Tic-Tac-Toe
//    (6 FPS line boil, progressive ink draw-in, outside-grid O & scribble-out!)
//    + Ep 5 Persistent White-Paper Easel
// ============================================================================

const TTT_WIN_LINES: ReadonlyArray<[number, number, number]> = [
  [0, 1, 2],
  [3, 4, 5],
  [6, 7, 8],
  [0, 3, 6],
  [1, 4, 7],
  [2, 5, 8],
  [0, 4, 8],
  [2, 4, 6],
];

function findWinningLineIndices(board: ReadonlyArray<'' | 'X' | 'O'>): [number, number] | null {
  for (let i = 0; i < TTT_WIN_LINES.length; i++) {
    const [a, b, c] = TTT_WIN_LINES[i];
    if (board[a] && board[a] === board[b] && board[a] === board[c]) {
      return [a, c];
    }
  }
  return null;
}

function boilJitter(seed: number, boilFrame: number, amp: number): number {
  const s = Math.sin(seed * 12.9898 + boilFrame * 78.233) * 43758.5453;
  return ((s - Math.floor(s)) - 0.5) * 2 * amp;
}

function CarouselEaselAndTicTacToe() {
  const ticTacToe = useCarouselStore().ticTacToe;
  const customEaselDataUrl = useCarouselStore().customEaselDataUrl;
  const drawMode = useWorldStore((s) => s.drawMode);
  const activeCanvas = useWorldStore((s) => s.activeCanvas);

  const easelGroupRef = useRef<THREE.Group>(null);
  const isDrawingRef = useRef(false);
  const strokePointsRef = useRef<[number, number][]>([]);
  const recentUserStrokesRef = useRef<[number, number][][]>([]);
  const lastStampRef = useRef<'grid' | 'hangman' | 'star' | 'blank' | null>(null);
  const undoStackRef = useRef<ImageData[]>([]);
  const hasInkPixelsRef = useRef(false);
  const inkCentroidWorldRef = useRef<[number, number, number] | null>(null);
  const lastUserDrawAtRef = useRef<number>(0);
  const [hasLiveEaselInk, setHasLiveEaselInk] = useState(false);

  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);

  const { easelCanvas, easelCtx, easelLiveTex } = useMemo(() => {
    const c = document.createElement('canvas');
    c.width = CAROUSEL_EASEL_CANVAS_SIZE;
    c.height = CAROUSEL_EASEL_CANVAS_SIZE;
    const context = c.getContext('2d', { willReadFrequently: true })!;
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 4;
    tex.needsUpdate = true;
    return { easelCanvas: c, easelCtx: context, easelLiveTex: tex };
  }, []);

  const customEaselTex = useMemo(() => {
    if (!customEaselDataUrl) return null;
    const img = new Image();
    const tex = new THREE.Texture(img);
    tex.colorSpace = THREE.SRGBColorSpace;
    img.onload = () => {
      tex.needsUpdate = true;
    };
    img.src = customEaselDataUrl;
    return tex;
  }, [customEaselDataUrl]);

  useEffect(() => () => customEaselTex?.dispose(), [customEaselTex]);

  const woodMat = useMemo(
    () =>
      createCarouselHalftoneMaterial({
        color: '#dfe1dd',
        shadeFactor: 0.76,
        halftoneStrength: 0.72,
        dotScale: UNIFIED_HALFTONE_DOT_SCALE,
      }),
    [],
  );

  useEffect(() => {
    registerPropObjectBounds('easel', easelGroupRef.current, { minRadius: 0.65, maxRadius: 1.05 });
    return () => {
      unregisterPropObjectBounds('easel');
      woodMat.dispose();
    };
  }, [woodMat]);

  const pushEaselUndo = () => {
    try {
      const snap = easelCtx.getImageData(
        0,
        0,
        CAROUSEL_EASEL_CANVAS_SIZE,
        CAROUSEL_EASEL_CANVAS_SIZE,
      );
      undoStackRef.current.push(snap);
      if (undoStackRef.current.length > 15) undoStackRef.current.shift();
    } catch {
      /* ignore */
    }
  };

  const recomputeEaselInkMetrics = () => {
    const strokeCentroid = computeInkStrokeCentroidNormalized(recentUserStrokesRef.current);
    let rasterInfo: { centroid: [number, number]; inkSamples: number } | null = null;
    try {
      const img = easelCtx.getImageData(
        0,
        0,
        CAROUSEL_EASEL_CANVAS_SIZE,
        CAROUSEL_EASEL_CANVAS_SIZE,
      );
      rasterInfo = computeRasterInkCentroidNormalized(
        img.data,
        CAROUSEL_EASEL_CANVAS_SIZE,
        CAROUSEL_EASEL_CANVAS_SIZE,
        8,
      );
    } catch {
      rasterInfo = null;
    }
    hasInkPixelsRef.current = rasterInfo !== null && rasterInfo.inkSamples > 0;
    const hasStamp = lastStampRef.current !== null && lastStampRef.current !== 'blank';
    const active = hasActiveCanvasInk(
      recentUserStrokesRef.current.length,
      hasStamp,
      hasInkPixelsRef.current,
    );
    setHasLiveEaselInk(active);
    if (!active) {
      inkCentroidWorldRef.current = null;
      return;
    }
    const norm = strokeCentroid ?? rasterInfo?.centroid ?? [0.5, 0.5];
    inkCentroidWorldRef.current = mapCarouselEaselNormToWorld(norm[0], norm[1]);
  };

  useEffect(() => {
    const bridge: CanvasBridge = {
      getSnapshotWithGrid: () => {
        const { visionResolution, visionCoordGrid } = worldStore.getState().settings;
        return exportCanvasWithCoordGrid(easelCanvas, visionResolution, visionCoordGrid);
      },
      getRawDataUrl: () => easelCanvas.toDataURL('image/png'),
      loadDataUrl: (dataUrl) => {
        easelCtx.clearRect(0, 0, CAROUSEL_EASEL_CANVAS_SIZE, CAROUSEL_EASEL_CANVAS_SIZE);
        recentUserStrokesRef.current = [];
        lastStampRef.current = null;
        if (!dataUrl) {
          hasInkPixelsRef.current = false;
          inkCentroidWorldRef.current = null;
          setHasLiveEaselInk(false);
          easelLiveTex.needsUpdate = true;
          return;
        }
        const img = new Image();
        img.onload = () => {
          easelCtx.clearRect(0, 0, CAROUSEL_EASEL_CANVAS_SIZE, CAROUSEL_EASEL_CANVAS_SIZE);
          easelCtx.drawImage(img, 0, 0, CAROUSEL_EASEL_CANVAS_SIZE, CAROUSEL_EASEL_CANVAS_SIZE);
          easelLiveTex.needsUpdate = true;
          recomputeEaselInkMetrics();
        };
        img.src = dataUrl;
      },
      clear: () => {
        pushEaselUndo();
        easelCtx.clearRect(0, 0, CAROUSEL_EASEL_CANVAS_SIZE, CAROUSEL_EASEL_CANVAS_SIZE);
        recentUserStrokesRef.current = [];
        lastStampRef.current = null;
        hasInkPixelsRef.current = false;
        inkCentroidWorldRef.current = null;
        setHasLiveEaselInk(false);
        easelLiveTex.needsUpdate = true;
        carouselStore.setCustomEaselDataUrl(null);
        worldStore.markCanvasDirty('easel');
        miCortexRuntime.onCanvasClearedOrStamped('easel', null);
      },
      undo: () => {
        const prev = undoStackRef.current.pop();
        if (prev) {
          easelCtx.putImageData(prev, 0, 0);
          recentUserStrokesRef.current.pop();
          easelLiveTex.needsUpdate = true;
          recomputeEaselInkMetrics();
          worldStore.markCanvasDirty('easel');
        }
      },
      applyStamp: (stamp) => {
        pushEaselUndo();
        easelCtx.clearRect(0, 0, CAROUSEL_EASEL_CANVAS_SIZE, CAROUSEL_EASEL_CANVAS_SIZE);
        recentUserStrokesRef.current = [];
        lastStampRef.current = stamp === 'blank' ? null : stamp;
        if (stamp === 'grid') {
          drawStampGrid(easelCtx);
          worldStore.recordPhysicalEvent('[user stamped 3x3 grid on easel]');
        } else if (stamp === 'hangman') {
          drawStampHangman(easelCtx);
          worldStore.recordPhysicalEvent('[user stamped hangman gallows on easel]');
        } else if (stamp === 'star') {
          drawStampStar(easelCtx);
          worldStore.recordPhysicalEvent('[user stamped dot-to-dot star on easel]');
        } else {
          carouselStore.setCustomEaselDataUrl(null);
          worldStore.recordPhysicalEvent('[user cleared easel canvas]');
        }
        soundEngine.playPaperPop();
        easelLiveTex.needsUpdate = true;
        recomputeEaselInkMetrics();
        worldStore.markCanvasDirty('easel');
        miCortexRuntime.onCanvasClearedOrStamped('easel', lastStampRef.current);
      },
      getCanvasElement: () => easelCanvas,
      getRecentUserStrokes: () => recentUserStrokesRef.current.map((s) => [...s]),
      getLastStamp: () => lastStampRef.current,
      getInkStrokeCount: () => recentUserStrokesRef.current.length,
      hasInk: () =>
        hasActiveCanvasInk(
          recentUserStrokesRef.current.length,
          lastStampRef.current !== null && lastStampRef.current !== 'blank',
          hasInkPixelsRef.current,
        ),
      getInkCentroidWorld: () =>
        inkCentroidWorldRef.current
          ? [
              inkCentroidWorldRef.current[0],
              inkCentroidWorldRef.current[1],
              inkCentroidWorldRef.current[2],
            ]
          : null,
      animateOperation: async (
        op: DrawOperation,
        onHandMove: (nx: number, ny: number) => void,
        signal: AbortSignal,
      ) => {
        pushEaselUndo();
        if (op.op === 'clear') {
          easelCtx.clearRect(0, 0, CAROUSEL_EASEL_CANVAS_SIZE, CAROUSEL_EASEL_CANVAS_SIZE);
          recentUserStrokesRef.current = [];
          lastStampRef.current = null;
          hasInkPixelsRef.current = false;
          inkCentroidWorldRef.current = null;
          setHasLiveEaselInk(false);
          easelLiveTex.needsUpdate = true;
          carouselStore.setCustomEaselDataUrl(null);
          return;
        }
        if (op.op === 'erase_region') {
          const nx = op.x ?? 0.5;
          const ny = op.y ?? 0.5;
          onHandMove(nx, ny);
          eraseInkRegion(easelCtx, nx, ny, op.r ?? 0.08);
          soundEngine.playPenScratch();
          easelLiveTex.needsUpdate = true;
          recomputeEaselInkMetrics();
          await new Promise((r) => setTimeout(r, 140));
          return;
        }
        if (op.op === 'text' && op.value) {
          const nx = op.x ?? 0.5;
          const ny = op.y ?? 0.5;
          onHandMove(nx, ny);
          drawInkText(easelCtx, op.value, nx, ny, op.size ?? 0.08, op.color ?? ESPRESSO_INK);
          soundEngine.playPenScratch();
          easelLiveTex.needsUpdate = true;
          recomputeEaselInkMetrics();
          await new Promise((r) => setTimeout(r, 200));
          return;
        }

        const paths = buildOperationPaths(
          op,
          CAROUSEL_EASEL_CANVAS_SIZE,
          CAROUSEL_EASEL_CANVAS_SIZE,
        );
        for (const pts of paths) {
          if (signal.aborted || pts.length < 2) break;
          const chunkSize = Math.max(1, Math.ceil(pts.length / 10));
          for (let i = 0; i < pts.length - 1; i += chunkSize) {
            if (signal.aborted) break;
            const end = Math.min(pts.length, i + chunkSize + 1);
            const slice = pts.slice(i, end);
            drawInkStroke(easelCtx, slice, {
              color: op.color ?? ESPRESSO_INK,
              baseWidth: 5.2,
              jitter: 1.15,
              seed: 1400 + i * 23,
            });
            const tip = slice[slice.length - 1];
            onHandMove(
              tip[0] / CAROUSEL_EASEL_CANVAS_SIZE,
              tip[1] / CAROUSEL_EASEL_CANVAS_SIZE,
            );
            soundEngine.playPenScratch();
            setHasLiveEaselInk(true);
            easelLiveTex.needsUpdate = true;
            await new Promise((r) => setTimeout(r, 34));
          }
        }
        recomputeEaselInkMetrics();
      },
      beginAutoSketch: (clearFirst = false) => {
        pushEaselUndo();
        if (clearFirst) {
          easelCtx.clearRect(0, 0, CAROUSEL_EASEL_CANVAS_SIZE, CAROUSEL_EASEL_CANVAS_SIZE);
          recentUserStrokesRef.current = [];
          lastStampRef.current = null;
          hasInkPixelsRef.current = false;
          inkCentroidWorldRef.current = null;
          easelLiveTex.needsUpdate = true;
        }
        setHasLiveEaselInk(true);
      },
      drawAutoStrokeSegment: (from, to, color, width) => {
        const p0: [number, number] = [
          from[0] * CAROUSEL_EASEL_CANVAS_SIZE,
          from[1] * CAROUSEL_EASEL_CANVAS_SIZE,
        ];
        const p1: [number, number] = [
          to[0] * CAROUSEL_EASEL_CANVAS_SIZE,
          to[1] * CAROUSEL_EASEL_CANVAS_SIZE,
        ];
        drawInkStroke(easelCtx, [p0, p1], {
          color: color || ESPRESSO_INK,
          baseWidth: Math.max(2.6, Math.min(8.5, 4.6 * (width || 1))),
          jitter: 0.9,
          seed: Math.round((from[0] + to[1]) * 10000),
        });
        hasInkPixelsRef.current = true;
        setHasLiveEaselInk(true);
        easelLiveTex.needsUpdate = true;
      },
      finishAutoSketch: () => {
        recomputeEaselInkMetrics();
        easelLiveTex.needsUpdate = true;
      },
      getLastUserDrawAt: () => lastUserDrawAtRef.current,
    };

    worldStore.registerCanvas('easel', bridge);
    return () => {
      worldStore.registerCanvas('easel', null);
      easelLiveTex.dispose();
    };
  }, [easelCanvas, easelCtx, easelLiveTex]);

  const uvToEaselPixel = (uv: THREE.Vector2): [number, number] => [
    uv.x * CAROUSEL_EASEL_CANVAS_SIZE,
    (1 - uv.y) * CAROUSEL_EASEL_CANVAS_SIZE,
  ];

  const handleEaselPointerDown = (e: ThreeEvent<PointerEvent>) => {
    if (worldEditStore.isEditMode()) return;
    if (!drawMode || activeCanvas !== 'easel' || !e.uv) return;
    e.stopPropagation();
    soundEngine.unlock();
    worldStore.onUserInterrupt?.('draw');
    lastUserDrawAtRef.current = Date.now();
    pushEaselUndo();
    isDrawingRef.current = true;
    const pt = uvToEaselPixel(e.uv);
    strokePointsRef.current = [pt];
    const st = worldStore.getState();
    const penWidth = st.brushSize === 'fine' ? 3.2 : st.brushSize === 'bold' ? 10 : 5.5;
    drawInkStroke(easelCtx, [pt], {
      color: st.inkColor,
      baseWidth: st.eraserMode ? 18 : penWidth,
      jitter: 0.9,
      eraser: st.eraserMode,
    });
    soundEngine.playPenScratch();
    setHasLiveEaselInk(true);
    easelLiveTex.needsUpdate = true;
    miCortexRuntime.onUserStrokeStarted('easel');
    miBrainRuntime.recordUserDrawing(true, [e.point.x, e.point.y, e.point.z]);
  };

  const handleEaselPointerMove = (e: ThreeEvent<PointerEvent>) => {
    if (!isDrawingRef.current || !drawMode || activeCanvas !== 'easel' || !e.uv) return;
    e.stopPropagation();
    const pt = uvToEaselPixel(e.uv);
    const prev = strokePointsRef.current[strokePointsRef.current.length - 1];
    if (prev && Math.hypot(pt[0] - prev[0], pt[1] - prev[1]) < 3) return;
    strokePointsRef.current.push(pt);
    const st = worldStore.getState();
    const penWidth = st.brushSize === 'fine' ? 3.2 : st.brushSize === 'bold' ? 10 : 5.5;
    drawInkStroke(easelCtx, prev ? [prev, pt] : [pt], {
      color: st.inkColor,
      baseWidth: st.eraserMode ? 18 : penWidth,
      jitter: 1.0,
      eraser: st.eraserMode,
    });
    soundEngine.playPenScratch();
    easelLiveTex.needsUpdate = true;
    miBrainRuntime.recordUserDrawing(true, [e.point.x, e.point.y, e.point.z]);
  };

  const finishEaselStroke = () => {
    if (!isDrawingRef.current) return;
    isDrawingRef.current = false;
    const pts = strokePointsRef.current;
    strokePointsRef.current = [];
    if (pts.length >= 2 && !worldStore.getState().eraserMode) {
      recentUserStrokesRef.current.push(
        pts.map(([x, y]) => [x / CAROUSEL_EASEL_CANVAS_SIZE, y / CAROUSEL_EASEL_CANVAS_SIZE]),
      );
      if (recentUserStrokesRef.current.length > 28) {
        recentUserStrokesRef.current.shift();
      }
    }
    recomputeEaselInkMetrics();
    worldStore.markCanvasDirty('easel');
    worldStore.recordPhysicalEvent('[user drew on easel]');
    if (inkCentroidWorldRef.current) {
      worldStore.anim.lookTarget = [
        inkCentroidWorldRef.current[0],
        inkCentroidWorldRef.current[1],
        inkCentroidWorldRef.current[2],
      ];
    }
    miBrainRuntime.recordUserDrawing(false, null);
    miCortexRuntime.onUserStrokeFinished('easel');
  };

  // Persistent reusable 640x512 canvas & texture (left 512px = 3x3 grid, right 128px = Ep 6 outside O!)
  const { tttCtx, tttTex } = useMemo(() => {
    const c = document.createElement('canvas');
    c.width = 640;
    c.height = 512;
    const ctx = c.getContext('2d');
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    return { tttCtx: ctx, tttTex: tex };
  }, []);

  useEffect(() => () => tttTex.dispose(), [tttTex]);

  const tttStateRef = useRef(ticTacToe);
  tttStateRef.current = ticTacToe;
  const tttAnimRef = useRef({ lastSeq: -1, moveAge: 99, lastBoil: -1 });

  useFrame(({ clock }, rawDelta) => {
    if (!tttCtx) return;
    const dt = Math.min(rawDelta, 0.08);
    const t = clock.getElapsedTime();
    const st = tttStateRef.current;
    const anim = tttAnimRef.current;

    let seqChanged = false;
    if (st.lastMoveSeq !== anim.lastSeq) {
      anim.lastSeq = st.lastMoveSeq;
      anim.moveAge = st.lastMoveSeq === 0 ? 99 : 0;
      seqChanged = true;
    } else if (anim.moveAge < 5) {
      anim.moveAge += dt;
    }

    // Authentic 6 FPS hand-drawn boiling animation across grid & marks (`step_642_shot_1..4`)
    const boilFrame = Math.floor(t * 6) % 4;
    const isDrawingStroke = anim.moveAge < 1.35;
    if (!seqChanged && !isDrawingStroke && boilFrame === anim.lastBoil) return;
    anim.lastBoil = boilFrame;

    const ctx = tttCtx;
    ctx.clearRect(0, 0, 640, 512);
    ctx.strokeStyle = CAROUSEL_INK;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    const drawBoilingLine = (
      x1: number,
      y1: number,
      x2: number,
      y2: number,
      seed: number,
      prog = 1,
      amp = 2.8,
    ) => {
      if (prog <= 0.005) return;
      const p = Math.min(1, prog);
      const jx1 = x1 + boilJitter(seed + 1, boilFrame, amp);
      const jy1 = y1 + boilJitter(seed + 2, boilFrame, amp);
      const jx2 = x2 + boilJitter(seed + 3, boilFrame, amp);
      const jy2 = y2 + boilJitter(seed + 4, boilFrame, amp);
      const cx = (jx1 + jx2) * 0.5 + 3.5 + boilJitter(seed + 5, boilFrame, amp * 1.15);
      const cy = (jy1 + jy2) * 0.5 - 2.8 + boilJitter(seed + 6, boilFrame, amp * 1.15);

      ctx.beginPath();
      ctx.moveTo(jx1, jy1);
      if (p >= 0.995) {
        ctx.quadraticCurveTo(cx, cy, jx2, jy2);
      } else {
        // Progressive ink stroke draw-in along quadratic Bezier
        const subX = (1 - p) * jx1 + p * cx;
        const subY = (1 - p) * jy1 + p * cy;
        const endX = (1 - p) * (1 - p) * jx1 + 2 * (1 - p) * p * cx + p * p * jx2;
        const endY = (1 - p) * (1 - p) * jy1 + 2 * (1 - p) * p * cy + p * p * jy2;
        ctx.quadraticCurveTo(subX, subY, endX, endY);
      }
      ctx.stroke();
    };

    const drawBoilingOval = (
      cx: number,
      cy: number,
      rx: number,
      ry: number,
      seed: number,
      prog = 1,
    ) => {
      if (prog <= 0.005) return;
      const p = Math.min(1, prog);
      const segs = 22;
      const maxSeg = Math.max(2, Math.floor(segs * p));
      ctx.beginPath();
      for (let s = 0; s <= maxSeg; s++) {
        const u = (s / segs) * Math.PI * 2.08 - 0.55;
        const wob = boilJitter(seed + s * 3, boilFrame, 2.9);
        const px = cx + Math.cos(u) * (rx + wob);
        const py = cy + Math.sin(u) * (ry + wob * 0.9);
        if (s === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    };

    // 1. Hand-drawn boiling `#` 3x3 grid bars (left 512x512 area)
    ctx.lineWidth = 9.5;
    drawBoilingLine(174, 34, 168, 476, 11, 1, 2.6);
    drawBoilingLine(338, 38, 344, 472, 23, 1, 2.6);
    drawBoilingLine(38, 174, 474, 170, 37, 1, 2.6);
    drawBoilingLine(42, 338, 470, 344, 51, 1, 2.6);

    // 2. X and O marks with progressive draw-in on the latest move
    ctx.lineWidth = 10.5;
    for (let i = 0; i < 9; i++) {
      const mark = st.board[i];
      if (!mark) continue;
      const col = i % 3;
      const row = Math.floor(i / 3);
      const cx = 92 + col * 164;
      const cy = 92 + row * 164;

      if (mark === 'X') {
        const isLatestPlayer = i === st.lastPlayerCell && anim.moveAge < 0.36;
        const p1 = isLatestPlayer ? Math.min(1, anim.moveAge / 0.16) : 1;
        const p2 = isLatestPlayer ? Math.max(0, Math.min(1, (anim.moveAge - 0.16) / 0.16)) : 1;
        drawBoilingLine(cx - 40, cy - 42, cx + 40, cy + 40, 100 + i * 17, p1, 2.7);
        drawBoilingLine(cx + 38, cy - 40, cx - 42, cy + 38, 108 + i * 17, p2, 2.7);
      } else {
        const isLatestYumi = i === st.lastYumiCell && anim.moveAge < 0.85;
        const pO = isLatestYumi ? Math.max(0, Math.min(1, (anim.moveAge - 0.36) / 0.42)) : 1;
        drawBoilingOval(cx, cy, 42, 38, 300 + i * 19, pO);
      }
    }

    // 3. Iconic Ep 6 cheeky extra O drawn OUTSIDE the right edge of the 3x3 grid! (`step_576_shot_2`)
    if (st.extraOutsideO) {
      const pExtra =
        st.lastCheatKind === 'outside_o' && anim.moveAge < 1.15
          ? Math.max(0, Math.min(1, (anim.moveAge - 0.56) / 0.48))
          : 1;
      ctx.lineWidth = 10.5;
      drawBoilingOval(576, 256, 39, 36, 777, pExtra);
    }

    // 4. Iconic Ep 6 sore-loser spiral ink scribble-out over one X cell!
    if (st.scribbledCell !== null && st.scribbledCell >= 0 && st.scribbledCell < 9) {
      const col = st.scribbledCell % 3;
      const row = Math.floor(st.scribbledCell / 3);
      const cx = 92 + col * 164;
      const cy = 92 + row * 164;
      const pScr =
        st.lastCheatKind === 'scribble_x' && anim.moveAge < 1.05
          ? Math.max(0, Math.min(1, (anim.moveAge - 0.4) / 0.54))
          : 1;
      if (pScr > 0.02) {
        ctx.lineWidth = 8.5;
        const steps = 46;
        const maxS = Math.floor(steps * pScr);
        ctx.beginPath();
        for (let s = 0; s <= maxS; s++) {
          const a = s * 0.62;
          const r = 6 + s * 1.12;
          const px = cx + Math.cos(a) * r + boilJitter(900 + s, boilFrame, 3.2);
          const py = cy + Math.sin(a) * r * 0.88 + boilJitter(950 + s, boilFrame, 3.2);
          if (s === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
    }

    // 5. Animated hand-drawn winning strike-through line across 3-in-a-row
    const winLine = findWinningLineIndices(st.board);
    if (winLine) {
      const [a, c] = winLine;
      const ax = 92 + (a % 3) * 164;
      const ay = 92 + Math.floor(a / 3) * 164;
      const cx = 92 + (c % 3) * 164;
      const cy = 92 + Math.floor(c / 3) * 164;
      const dx = cx - ax;
      const dy = cy - ay;
      const len = Math.hypot(dx, dy) || 1;
      const ext = 36;
      const pWin = anim.moveAge < 1.25 ? Math.max(0, Math.min(1, (anim.moveAge - 0.78) / 0.36)) : 1;
      ctx.lineWidth = 11;
      drawBoilingLine(
        ax - (dx / len) * ext,
        ay - (dy / len) * ext,
        cx + (dx / len) * ext,
        cy + (dy / len) * ext,
        612,
        pWin,
        3.0,
      );
    }

    tttTex.needsUpdate = true;
  });

  const handleBoardClick = (e: ThreeEvent<MouseEvent>) => {
    if (worldStore.getState().drawMode || e.delta > 6 || !e.uv) return;
    e.stopPropagation();
    soundEngine.unlock();
    // Left 80% (512/640) of the plane is the 3x3 grid; right 20% is reserved for Yumi's Ep 6 outside O
    const normX = Math.min(0.999, Math.max(0, e.uv.x / 0.8));
    const col = Math.min(2, Math.max(0, Math.floor(normX * 3)));
    const row = Math.min(2, Math.max(0, Math.floor((1 - e.uv.y) * 3)));
    const idx = row * 3 + col;
    const res = carouselStore.playTicTacToeCell(idx);
    if (!res.accepted) return;
    soundEngine.playChalkMark();

    // Yumi physically walks up to the edge of the tic-tac-toe board and leans in to play!
    worldStore.commandWalkTo(
      CAROUSEL_ANCHORS.ticTacToe[0] + 1.02,
      CAROUSEL_ANCHORS.ticTacToe[2] - 0.48,
      false,
    );
    worldStore.anim.lookTarget = [
      CAROUSEL_ANCHORS.ticTacToe[0],
      0.08,
      CAROUSEL_ANCHORS.ticTacToe[2],
    ];

    if (res.cheatKind === 'outside_o') {
      worldStore.recordPhysicalEvent('[Mi cheated at tic-tac-toe by drawing an O outside the grid]');
      speakCarouselPropReaction('tictactoe', 'smug', { durationMs: 4200 });
    } else if (res.cheatKind === 'scribble_x') {
      worldStore.recordPhysicalEvent('[Mi scribbled out an X on the tic-tac-toe grid]');
      speakCarouselPropReaction('tictactoe', 'annoyed', { durationMs: 4200 });
    } else if (res.winner === 'draw') {
      worldStore.recordPhysicalEvent('[tic-tac-toe ended in a draw]');
      carouselStore.triggerYumiCheering(2400);
      speakCarouselPropReaction('tictactoe', 'happy', { durationMs: 4200, forceHearts: true });
    } else if (res.winner === 'O') {
      worldStore.recordPhysicalEvent('[Mi won a round of ground tic-tac-toe]');
      carouselStore.triggerYumiCheering(2600);
      speakCarouselPropReaction('tictactoe', 'happy', { durationMs: 4000, forceHearts: true });
    } else if (res.winner === 'X') {
      worldStore.recordPhysicalEvent('[user won a round of ground tic-tac-toe]');
      speakCarouselPropReaction('tictactoe', 'annoyed', { durationMs: 4000 });
    } else {
      worldStore.recordPhysicalEvent('[user placed an X on the ground tic-tac-toe grid]');
      speakCarouselPropReaction('tictactoe', 'curious', { durationMs: 2800 });
    }
  };

  return (
    <group name="carousel_easel_and_ttt">
      {/* Ground 3x3 Animated Boiling Ink Tic-Tac-Toe Grid (Ep 6 + extra right space for outside O) */}
      <mesh
        position={[CAROUSEL_ANCHORS.ticTacToe[0] + 0.18, 0.015, CAROUSEL_ANCHORS.ticTacToe[2]]}
        rotation={[-Math.PI / 2, 0, 0.14]}
        onPointerOver={(e) => {
          e.stopPropagation();
          setHover(true, 'tic-tac-toe · tap a square to play');
        }}
        onPointerOut={() => setHover(false)}
        onClick={handleBoardClick}
      >
        <planeGeometry args={[2.06, 1.65]} />
        <meshBasicMaterial map={tttTex} transparent depthWrite={false} toneMapped={false} />
      </mesh>

      {/* Ep 5 Minimalist 3-Legged Halftone Easel holding Yumi's abstract black-ink painting + full live CanvasBridge */}
      <group
        ref={easelGroupRef}
        position={CAROUSEL_ANCHORS.easel}
        rotation={[0, 0.62, 0]}
        onPointerOver={(e) => {
          e.stopPropagation();
          setHover(true, 'easel · tap to sketch');
        }}
        onPointerOut={() => setHover(false)}
        onClick={(e) => {
          if (worldStore.getState().drawMode || e.delta > 6) return;
          e.stopPropagation();
          soundEngine.unlock();
          worldStore.setActiveCanvas('easel');
          worldStore.setDrawMode(true);
        }}
      >
        {[-0.32, 0.32].map((lx, i) => (
          <group key={`el_${i}`} position={[lx, 0.85, 0.06]} rotation={[-0.08, 0, i === 0 ? -0.1 : 0.1]}>
            <mesh material={woodMat} castShadow>
              <boxGeometry args={[0.055, 1.72, 0.055]} />
            </mesh>
            <mesh material={outlineMat} scale={[1.28, 1.02, 1.28]}>
              <boxGeometry args={[0.055, 1.72, 0.055]} />
            </mesh>
          </group>
        ))}
        <group position={[0, 0.78, -0.34]} rotation={[0.38, 0, 0]}>
          <mesh material={woodMat} castShadow>
            <boxGeometry args={[0.055, 1.66, 0.055]} />
          </mesh>
          <mesh material={outlineMat} scale={[1.28, 1.02, 1.28]}>
            <boxGeometry args={[0.055, 1.66, 0.055]} />
          </mesh>
        </group>
        <mesh position={[0, 0.78, 0.14]} material={woodMat} castShadow>
          <boxGeometry args={[1.08, 0.055, 0.1]} />
        </mesh>
        <mesh position={[0, 0.78, 0.14]} material={outlineMat} scale={[1.04, 1.32, 1.24]}>
          <boxGeometry args={[1.08, 0.055, 0.1]} />
        </mesh>
        <group position={[0, 1.28, 0.11]} rotation={[-0.1, 0, 0]}>
          <mesh material={woodMat} castShadow>
            <boxGeometry args={[0.96, 0.96, 0.042]} />
          </mesh>
          <mesh material={outlineMat} scale={[1.04, 1.04, 1.45]}>
            <boxGeometry args={[0.96, 0.96, 0.042]} />
          </mesh>
          <mesh
            position={[0, 0, 0.023]}
            onPointerDown={handleEaselPointerDown}
            onPointerMove={handleEaselPointerMove}
            onPointerUp={finishEaselStroke}
            onPointerLeave={finishEaselStroke}
          >
            <planeGeometry args={[0.9, 0.9]} />
            <meshBasicMaterial
              color="#faf9f5"
              toneMapped={false}
            />
          </mesh>
          {customEaselTex && !hasLiveEaselInk && (
            <mesh position={[0, 0, 0.026]} raycast={NOOP_RAYCAST}>
              <planeGeometry args={[0.9, 0.9]} />
              <meshBasicMaterial
                map={customEaselTex}
                transparent
                depthWrite={false}
                toneMapped={false}
              />
            </mesh>
          )}
          <mesh
            position={[0, 0, 0.029]}
            onPointerDown={handleEaselPointerDown}
            onPointerMove={handleEaselPointerMove}
            onPointerUp={finishEaselStroke}
            onPointerLeave={finishEaselStroke}
          >
            <planeGeometry args={[0.9, 0.9]} />
            <meshBasicMaterial
              map={easelLiveTex}
              transparent
              depthWrite={false}
              toneMapped={false}
            />
          </mesh>
        </group>
      </group>
    </group>
  );
}

// ============================================================================
// 4. Ep 12 Tall Slender 5-Tier Halftone Winter Pine Tree + Pinned Viewer Notes
// ============================================================================

function buildJaggedPineConeGeo(radius: number, height: number): THREE.BufferGeometry {
  const geo = new THREE.ConeGeometry(radius, height, 14, 2);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    if (y < -height * 0.32) {
      const ang = Math.atan2(z, x);
      const flare = 1.0 + (Math.round((ang * 7) / Math.PI) % 2 === 0 ? 0.2 : -0.14);
      pos.setXYZ(i, x * flare, y, z * flare);
    }
  }
  geo.computeVertexNormals();
  return geo;
}

const treeNoteCache = new Map<string, THREE.CanvasTexture>();
function getPinnedNoteTexture(noteText: string): THREE.CanvasTexture {
  const cached = treeNoteCache.get(noteText);
  if (cached) return cached;
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 192;
  const ctx = c.getContext('2d');
  if (ctx) {
    ctx.fillStyle = '#faf8f1';
    ctx.fillRect(0, 0, 256, 192);
    ctx.strokeStyle = CAROUSEL_INK;
    ctx.lineWidth = 7;
    ctx.strokeRect(3.5, 3.5, 249, 185);
    ctx.strokeStyle = 'rgba(30, 29, 32, 0.14)';
    ctx.lineWidth = 2;
    for (let y = 52; y <= 148; y += 32) {
      ctx.beginPath();
      ctx.moveTo(22, y);
      ctx.lineTo(234, y);
      ctx.stroke();
    }
    ctx.fillStyle = '#2c2b34';
    ctx.font = 'italic 600 20px "IBM Plex Mono", ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const words = noteText.trim().split(/\s+/);
    let line1 = '';
    let line2 = '';
    for (const w of words) {
      if ((line1 ? `${line1} ${w}` : w).length <= 15) {
        line1 = line1 ? `${line1} ${w}` : w;
      } else if ((line2 ? `${line2} ${w}` : w).length <= 16) {
        line2 = line2 ? `${line2} ${w}` : w;
      }
    }
    if (line2) {
      ctx.fillText(line1, 128, 84);
      ctx.fillText(line2, 128, 118);
    } else {
      ctx.fillText(line1 || noteText.slice(0, 16), 128, 102);
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  treeNoteCache.set(noteText, tex);
  return tex;
}

function CarouselHalftonePineTree() {
  const { treeNotes, season, twilightMode, era } = useCarouselStore();
  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);

  const { pineMat, trunkMat, tierGeos } = useMemo(() => {
    const pMat = createCarouselHalftoneMaterial({
      color: '#ebedea',
      shadeFactor: 0.78,
      halftoneStrength: 0.76,
      dotScale: UNIFIED_HALFTONE_DOT_SCALE,
    });
    const tMat = createCarouselHalftoneMaterial({
      color: '#cfd2cf',
      shadeFactor: 0.74,
      halftoneStrength: 0.72,
      dotScale: UNIFIED_HALFTONE_DOT_SCALE,
    });
    const tiers = [
      buildJaggedPineConeGeo(1.14, 1.15),
      buildJaggedPineConeGeo(0.95, 1.08),
      buildJaggedPineConeGeo(0.76, 1.0),
      buildJaggedPineConeGeo(0.56, 0.92),
      buildJaggedPineConeGeo(0.36, 0.84),
    ];
    return { pineMat: pMat, trunkMat: tMat, tierGeos: tiers };
  }, []);

  useEffect(() => {
    const spec = resolveSeasonAtmosphereSpec(season, twilightMode || era === 'twilight', era === 'white_void');
    pineMat.uniforms.uBaseColor.value.set(spec.treeFoliageHex);
    trunkMat.uniforms.uBaseColor.value.set(spec.treeTrunkHex);
  }, [season, twilightMode, era, pineMat, trunkMat]);

  useEffect(() => {
    return () => {
      pineMat.dispose();
      trunkMat.dispose();
      tierGeos.forEach((g) => g.dispose());
    };
  }, [pineMat, trunkMat, tierGeos]);

  const notePlacements: ReadonlyArray<{ pos: [number, number, number]; rot: [number, number, number] }> = [
    { pos: [-0.62, 0.9, 0.72], rot: [-0.46, -0.56, 0.08] },
    { pos: [0.56, 0.98, 0.74], rot: [-0.46, 0.5, -0.07] },
    { pos: [-0.44, 1.66, 0.62], rot: [-0.48, -0.44, -0.05] },
    { pos: [0.46, 1.72, 0.58], rot: [-0.48, 0.48, 0.06] },
    { pos: [0.02, 2.38, 0.5], rot: [-0.48, 0.03, -0.04] },
    { pos: [-0.48, 1.02, -0.76], rot: [0.46, Math.PI + 0.44, 0.05] },
  ];

  return (
    <group
      name="carousel_halftone_pine_tree"
      position={CAROUSEL_ANCHORS.pineTree}
      rotation={[0, -0.35, 0]}
      onPointerOver={(e) => {
        e.stopPropagation();
        setHover(true, `${season} pine tree · tap to read or pin notes`);
      }}
      onPointerOut={() => setHover(false)}
      onClick={(e) => {
        if (worldStore.getState().drawMode || e.delta > 6) return;
        e.stopPropagation();
        soundEngine.unlock();
        soundEngine.playPaperPop();
        carouselStore.setPineNotesOpen(true);
        worldStore.anim.lookTarget = [CAROUSEL_ANCHORS.pineTree[0], 1.5, CAROUSEL_ANCHORS.pineTree[2]];
      }}
    >
      {/* Ground Contact Shadow */}
      <mesh position={[0, 0.016, 0]} rotation={[-Math.PI / 2, 0, 0]} raycast={NOOP_RAYCAST} renderOrder={2}>
        <circleGeometry args={[1.38, 28]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.34} depthWrite={false} polygonOffset polygonOffsetFactor={-3} polygonOffsetUnits={-3} />
      </mesh>

      {/* Trunk */}
      <mesh position={[0, 0.34, 0]} material={trunkMat} castShadow>
        <cylinderGeometry args={[0.14, 0.19, 0.68, 8]} />
      </mesh>
      <mesh position={[0, 0.34, 0]} scale={[1.2, 1.02, 1.2]} material={outlineMat}>
        <cylinderGeometry args={[0.14, 0.19, 0.68, 8]} />
      </mesh>

      {/* 5 Slender Jagged White Halftone Pine Tiers */}
      {[0.96, 1.54, 2.1, 2.64, 3.16].map((yPos, idx) => (
        <group key={`ptier_${idx}`} position={[0, yPos, 0]} rotation={[0, idx * 0.48, 0]}>
          <mesh geometry={tierGeos[idx]} material={pineMat} castShadow receiveShadow />
          <mesh geometry={tierGeos[idx]} material={outlineMat} scale={[1.036, 1.034, 1.036]} />
        </group>
      ))}

      {/* Clean Lined Pinned Notes */}
      {notePlacements.map((np, idx) => {
        const handle = treeNotes[idx % treeNotes.length];
        const tex = getPinnedNoteTexture(handle);
        return (
          <mesh key={`tnote_${idx}`} position={np.pos} rotation={np.rot} renderOrder={2}>
            <planeGeometry args={[0.34, 0.25]} />
            <meshBasicMaterial
              map={tex}
              side={THREE.DoubleSide}
              toneMapped={false}
              polygonOffset
              polygonOffsetFactor={-2}
              polygonOffsetUnits={-2}
            />
          </mesh>
        );
      })}
    </group>
  );
}

// ============================================================================
// 5. Ep 11 True Live-Reflection Standing Mirror (`ep11_mirror.png`)
//    Uses standard UnsignedByteType WebGLRenderTarget (works on 100% of GPUs & WebGL2!)
// ============================================================================

const MIRROR_TEST_LINES = [
  "that's not me.",
  "no it's not. it's copying.",
  'why does it move when i move?',
  '...it looks tired.',
] as const;

function CarouselStandingMirror() {
  const { gl, scene, camera } = useThree();
  const mirrorFallen = useCarouselStore().mirrorFallen;
  const mirrorPlaneRef = useRef<THREE.Mesh>(null);
  const mirrorRootRef = useRef<THREE.Group>(null);
  const mirrorPivotRef = useRef<THREE.Group>(null);
  const mirrorFallenRef = useRef(mirrorFallen);
  mirrorFallenRef.current = mirrorFallen;
  const fallAngleRef = useRef(mirrorFallen ? -Math.PI * 0.475 : 0);
  const fallVelRef = useRef(0);
  const lastTapAtRef = useRef(0);
  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);

  const frameMat = useMemo(
    () =>
      createCarouselHalftoneMaterial({
        color: '#e6e8e6',
        shadeFactor: 0.78,
        halftoneStrength: 0.68,
        dotScale: UNIFIED_HALFTONE_DOT_SCALE,
      }),
    [],
  );

  // HD UnsignedByteType render target + virtual reflection camera (razor-sharp on Desktop & S25 Ultra!)
  const { renderTarget, reflCam, textureMatrix, mirrorMat } = useMemo(() => {
    const rt = new THREE.WebGLRenderTarget(1024, 2048, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
      type: THREE.UnsignedByteType,
      depthBuffer: true,
      stencilBuffer: false,
      generateMipmaps: false,
      samples: 0,
    });
    const rCam = new THREE.PerspectiveCamera();
    const tMat = new THREE.Matrix4();
    const mat = new THREE.ShaderMaterial({
      toneMapped: false,
      uniforms: {
        tDiffuse: { value: rt.texture },
        uTextureMatrix: { value: tMat },
        uTint: { value: new THREE.Color('#ebf2f8') },
      },
      vertexShader: /* glsl */ `
        uniform mat4 uTextureMatrix;
        varying vec4 vReflUv;
        varying vec2 vUv;
        void main() {
          vUv = uv;
          vReflUv = uTextureMatrix * vec4(position, 1.0);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        uniform sampler2D tDiffuse;
        uniform vec3 uTint;
        varying vec4 vReflUv;
        varying vec2 vUv;
        void main() {
          vec2 projUv = vReflUv.xy / max(0.0001, vReflUv.w);
          vec4 refl = texture2D(tDiffuse, clamp(projUv, vec2(0.001), vec2(0.999)));
          // Crisp Ep 11 silvery mirror finish + delicate diagonal reflection sheen
          vec3 col = mix(refl.rgb, uTint, 0.11);
          float streak = smoothstep(0.045, 0.0, abs((vUv.x + vUv.y * 0.52) - 0.86));
          col += vec3(0.11) * streak;
          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });
    return { renderTarget: rt, reflCam: rCam, textureMatrix: tMat, mirrorMat: mat };
  }, []);

  useEffect(() => {
    return () => {
      frameMat.dispose();
      mirrorMat.dispose();
      renderTarget.dispose();
    };
  }, [frameMat, mirrorMat, renderTarget]);

  // Zero-GC real-time planar mirror pass + Ep 11 knocked-flat topple spring physics each frame
  useFrame((_, rawDelta) => {
    const dt = Math.min(rawDelta, 0.05);
    if (mirrorPivotRef.current) {
      const targetAngle = mirrorFallenRef.current ? -Math.PI * 0.475 : 0;
      const diff = targetAngle - fallAngleRef.current;
      if (mirrorFallenRef.current) {
        // Gravity-accelerated topple with crisp snow ground bounce (`step_710_shot_4`)
        fallVelRef.current += (diff * 28 - fallVelRef.current * 4.5) * dt;
        fallAngleRef.current += fallVelRef.current * dt;
        if (fallAngleRef.current < -Math.PI * 0.475) {
          fallAngleRef.current = -Math.PI * 0.475;
          if (Math.abs(fallVelRef.current) > 0.45) {
            fallVelRef.current = -fallVelRef.current * 0.32;
            soundEngine.playPaperPop();
          } else {
            fallVelRef.current = 0;
          }
        }
      } else {
        fallVelRef.current = 0;
        fallAngleRef.current += diff * Math.min(1, dt * 8.5);
      }
      mirrorPivotRef.current.rotation.x = fallAngleRef.current;
    }

    const mirrorMesh = mirrorPlaneRef.current;
    if (!mirrorMesh || !(camera instanceof THREE.PerspectiveCamera)) return;

    mirrorMesh.updateWorldMatrix(true, false);
    camera.updateWorldMatrix(true, false);

    _mirrorWorldPos.setFromMatrixPosition(mirrorMesh.matrixWorld);
    _camWorldPos.setFromMatrixPosition(camera.matrixWorld);

    _mirrorRotMat.extractRotation(mirrorMesh.matrixWorld);
    _mirrorNormal.set(0, 0, 1).applyMatrix4(_mirrorRotMat).normalize();

    _mirrorView.subVectors(_mirrorWorldPos, _camWorldPos);
    // Skip pass if viewer is behind mirror
    if (_mirrorView.dot(_mirrorNormal) > 0) return;

    _mirrorView.reflect(_mirrorNormal).negate().add(_mirrorWorldPos);

    _camRotMat.extractRotation(camera.matrixWorld);
    _mirrorLookAt.set(0, 0, -1).applyMatrix4(_camRotMat).add(_camWorldPos);
    _mirrorTarget.subVectors(_mirrorWorldPos, _mirrorLookAt).reflect(_mirrorNormal).negate().add(_mirrorWorldPos);

    reflCam.position.copy(_mirrorView);
    reflCam.up.set(0, 1, 0).applyMatrix4(_camRotMat).reflect(_mirrorNormal);
    reflCam.lookAt(_mirrorTarget);
    reflCam.far = camera.far;
    reflCam.near = camera.near;
    reflCam.updateMatrixWorld();
    reflCam.projectionMatrix.copy(camera.projectionMatrix);

    // Texture projection matrix mapping mirror vertices -> reflected renderTarget UVs
    textureMatrix.set(
      0.5, 0.0, 0.0, 0.5,
      0.0, 0.5, 0.0, 0.5,
      0.0, 0.0, 0.5, 0.5,
      0.0, 0.0, 0.0, 1.0,
    );
    textureMatrix.multiply(reflCam.projectionMatrix);
    textureMatrix.multiply(reflCam.matrixWorldInverse);
    textureMatrix.multiply(mirrorMesh.matrixWorld);

    // Oblique near-plane clipping right at the mirror surface so props behind the mirror never bleed through
    _mirrorPlane.setFromNormalAndCoplanarPoint(_mirrorNormal, _mirrorWorldPos);
    _mirrorPlane.applyMatrix4(reflCam.matrixWorldInverse);
    _clipPlane.set(_mirrorPlane.normal.x, _mirrorPlane.normal.y, _mirrorPlane.normal.z, _mirrorPlane.constant);

    const pm = reflCam.projectionMatrix;
    _clipQ.x = (Math.sign(_clipPlane.x) + pm.elements[8]) / pm.elements[0];
    _clipQ.y = (Math.sign(_clipPlane.y) + pm.elements[9]) / pm.elements[5];
    _clipQ.z = -1.0;
    _clipQ.w = (1.0 + pm.elements[10]) / pm.elements[14];
    const dotQ = _clipPlane.dot(_clipQ);
    if (Math.abs(dotQ) > 1e-5) {
      _clipPlane.multiplyScalar(2.0 / dotQ);
      pm.elements[2] = _clipPlane.x;
      pm.elements[6] = _clipPlane.y;
      pm.elements[10] = _clipPlane.z + 1.0 - 0.005;
      pm.elements[14] = _clipPlane.w;
    }

    // Hide entire mirror group briefly so its own frame & outline never block the reflection camera
    const rootGrp = mirrorRootRef.current;
    if (rootGrp) rootGrp.visible = false;

    const prevRT = gl.getRenderTarget();
    const prevXr = gl.xr.enabled;
    const prevShadowAuto = gl.shadowMap.autoUpdate;

    gl.xr.enabled = false;
    gl.shadowMap.autoUpdate = false;
    gl.setRenderTarget(renderTarget);
    gl.clear();
    gl.render(scene, reflCam);

    gl.xr.enabled = prevXr;
    gl.shadowMap.autoUpdate = prevShadowAuto;
    gl.setRenderTarget(prevRT);

    if (rootGrp) rootGrp.visible = true;
  });

  return (
    <group
      ref={mirrorRootRef}
      name="carousel_standing_mirror"
      position={CAROUSEL_ANCHORS.mirror}
      rotation={[0, -0.92, 0]}
      onPointerOver={(e) => {
        e.stopPropagation();
        setHover(
          true,
          mirrorFallen
            ? 'fallen mirror · tap to stand back up'
            : 'mirror · tap to look · double-tap to tip over',
        );
      }}
      onPointerOut={() => setHover(false)}
      onClick={(e) => {
        if (worldStore.getState().drawMode || e.delta > 6) return;
        e.stopPropagation();
        soundEngine.unlock();
        soundEngine.playMirrorTap();

        const now = performance.now();
        if (mirrorFallen) {
          carouselStore.toggleMirrorFallen(false);
          worldStore.recordPhysicalEvent('[user stood the fallen mirror back up]');
          speakCarouselPropReaction('mirror', 'happy', { durationMs: 3400 });
          lastTapAtRef.current = 0;
          return;
        }

        if (now - lastTapAtRef.current < 480) {
          lastTapAtRef.current = 0;
          carouselStore.toggleMirrorFallen(true);
          worldStore.recordPhysicalEvent('[user tipped the standing mirror flat onto the disc]');
          worldStore.anim.lookTarget = [
            CAROUSEL_ANCHORS.mirror[0],
            0.25,
            CAROUSEL_ANCHORS.mirror[2],
          ];
          speakCarouselPropReaction('mirror', 'surprised', { durationMs: 3800 });
          return;
        }
        lastTapAtRef.current = now;

        const seq = carouselStore.bumpMirrorInspect();
        worldStore.recordPhysicalEvent('[user tapped the standing mirror for Mi to look in]');
        worldStore.commandWalkTo(
          CAROUSEL_ANCHORS.mirror[0] - 1.25,
          CAROUSEL_ANCHORS.mirror[2] + 0.65,
          false,
        );
        worldStore.anim.lookTarget = [
          CAROUSEL_ANCHORS.mirror[0],
          1.05,
          CAROUSEL_ANCHORS.mirror[2],
        ];
        speakCarouselPropReaction(
          'mirror',
          seq >= 4 ? (seq % 2 === 0 ? 'smug' : 'happy') : seq % 2 === 1 ? 'curious' : 'annoyed',
          { durationMs: 4200 },
        );
      }}
    >
      {/* Contact Shadow */}
      <mesh position={[0, 0.016, 0]} rotation={[-Math.PI / 2, 0, 0]} raycast={NOOP_RAYCAST} renderOrder={2}>
        <circleGeometry args={[0.85, 22]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.32} depthWrite={false} polygonOffset polygonOffsetFactor={-3} polygonOffsetUnits={-3} />
      </mesh>

      {/* Hinged Ground Pivot (upright or tipped flat face-up onto snow matching `step_710_shot_4`!) */}
      <group ref={mirrorPivotRef} position={[0, 0.04, 0]}>
        {/* Live Planar Mirror Glass Surface */}
        <mesh ref={mirrorPlaneRef} position={[0, 1.1, 0.045]} material={mirrorMat}>
          <planeGeometry args={[1.04, 1.98]} />
        </mesh>

        {/* Thin Sleek White Halftone Frame matching ep11_mirror.png */}
        <mesh position={[0, 1.1, 0]} material={frameMat} castShadow receiveShadow>
          <boxGeometry args={[1.14, 2.08, 0.068]} />
        </mesh>
        <mesh position={[0, 1.1, 0]} scale={[1.04, 1.022, 1.14]} material={outlineMat}>
          <boxGeometry args={[1.14, 2.08, 0.068]} />
        </mesh>

        {/* Twin Bottom Stand Feet (exact match to ep11_mirror.png!) */}
        {[-0.44, 0.44].map((fx, i) => (
          <group key={`mf_${i}`} position={[fx, 0, 0.04]}>
            <mesh material={frameMat} castShadow>
              <boxGeometry args={[0.1, 0.08, 0.36]} />
            </mesh>
            <mesh material={outlineMat} scale={[1.22, 1.25, 1.08]}>
              <boxGeometry args={[0.1, 0.08, 0.36]} />
            </mesh>
          </group>
        ))}
      </group>
    </group>
  );
}

// ============================================================================
// 6. Ep 10–12 Portable Warm Glowing Amber Lantern
// ============================================================================

function CarouselAmberLantern() {
  const lit = useWorldStore((s) => s.portableLanternLit);
  const carried = useWorldStore((s) => s.portableLanternCarried);
  const groupRef = useRef<THREE.Group>(null);
  const shadowRef = useRef<THREE.Mesh>(null);
  const shadowMatRef = useRef<THREE.MeshBasicMaterial>(null);
  const lightRef = useRef<THREE.PointLight>(null);
  const glassMatRef = useRef<THREE.MeshBasicMaterial>(null);
  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);

  const metalMat = useMemo(
    () =>
      createCarouselHalftoneMaterial({
        color: '#4f443d',
        shadeFactor: 0.72,
        halftoneStrength: 0.35,
        dotScale: UNIFIED_HALFTONE_DOT_SCALE,
      }),
    [],
  );

  useEffect(() => () => metalMat.dispose(), [metalMat]);

  const pendStateRef = useRef({ ax: 0, vx: 0, az: 0, vz: 0, prevVx: 0, prevVz: 0 });
  const lanternShadowOutRef = useRef({ scale: 1, opacity: 0.34, visible: true });
  const lanternPosRef = useRef<[number, number, number]>([
    CAROUSEL_ANCHORS.lantern[0],
    0,
    CAROUSEL_ANCHORS.lantern[2],
  ]);

  useFrame(({ clock }, rawDelta) => {
    const dt = Math.min(rawDelta, 0.05);
    const t = clock.getElapsedTime();
    let targetX = CAROUSEL_ANCHORS.lantern[0];
    let targetY = 0.0;
    let targetZ = CAROUSEL_ANCHORS.lantern[2];

    const isLanternHeld = carried || carouselLiveRef.carriedObject === 'lantern';
    if (isLanternHeld) {
      const [hx, hy, hz] = worldStore.anim.handPerchWorldPos;
      targetX = hx;
      targetY = Math.max(0.18, hy - 0.24);
      targetZ = hz;
    }

    // Smoothly lift & lower the real 3D lantern with physical ease instead of teleporting!
    const liftEase = 1 - Math.exp(-13 * dt);
    lanternPosRef.current[0] += (targetX - lanternPosRef.current[0]) * liftEase;
    lanternPosRef.current[1] += (targetY - lanternPosRef.current[1]) * liftEase;
    lanternPosRef.current[2] += (targetZ - lanternPosRef.current[2]) * liftEase;
    const lx = lanternPosRef.current[0];
    const ly = lanternPosRef.current[1];
    const lz = lanternPosRef.current[2];

    // Real acceleration-driven pendulum swing while Yumi carries the warm lantern!
    const ps = pendStateRef.current;
    const mvx = worldStore.anim.velocity[0] || 0;
    const mvz = worldStore.anim.velocity[1] || 0;
    const accX = (mvx - ps.prevVx) / Math.max(dt, 0.008);
    const accZ = (mvz - ps.prevVz) / Math.max(dt, 0.008);
    ps.prevVx = mvx;
    ps.prevVz = mvz;

    if (isLanternHeld) {
      ps.vz += (-26.0 * ps.az - 3.6 * ps.vz + THREE.MathUtils.clamp(accX * 0.14 + mvx * 0.35, -3.2, 3.2)) * dt;
      ps.vx += (-26.0 * ps.ax - 3.6 * ps.vx - THREE.MathUtils.clamp(accZ * 0.14 + mvz * 0.35, -3.2, 3.2)) * dt;
      ps.az = THREE.MathUtils.clamp(ps.az + ps.vz * dt, -0.42, 0.42);
      ps.ax = THREE.MathUtils.clamp(ps.ax + ps.vx * dt, -0.42, 0.42);
    } else {
      ps.az += (0 - ps.az) * Math.min(1, dt * 10);
      ps.ax += (0 - ps.ax) * Math.min(1, dt * 10);
      ps.vx = 0;
      ps.vz = 0;
    }

    if (groupRef.current) {
      groupRef.current.position.set(lx, ly, lz);
      groupRef.current.rotation.x = ps.ax;
      groupRef.current.rotation.z = ps.az;
    }

    // Keep lantern ground contact shadow smoothly grounded on the disc & softly fading as Yumi lifts it
    if (shadowRef.current && shadowMatRef.current) {
      const shOut = computeDynamicContactShadow(ly, 0.34, lanternShadowOutRef.current);
      shadowRef.current.position.set(lx, 0.016, lz);
      shadowRef.current.scale.setScalar(shOut.scale);
      shadowRef.current.visible = shOut.visible;
      shadowMatRef.current.opacity = shOut.opacity;
    }

    const flicker = lit ? 0.94 + Math.sin(t * 5.2) * 0.06 + Math.cos(t * 8.4) * 0.03 : 0;
    carouselLiveRef.lanternPos[0] = lx;
    carouselLiveRef.lanternPos[1] = ly + 0.24;
    carouselLiveRef.lanternPos[2] = lz;
    carouselLiveRef.lanternIntensity = flicker;

    if (lightRef.current) {
      const eraBoost = carouselLiveRef.era === 'twilight' ? 3.2 : 1.75;
      lightRef.current.intensity = flicker * eraBoost;
    }
    if (glassMatRef.current) {
      glassMatRef.current.color.set(lit ? CAROUSEL_LANTERN_AMBER : '#b8b7b2');
    }
  });

  return (
    <group name="carousel_amber_lantern_wrap">
      <mesh
        ref={shadowRef}
        position={[CAROUSEL_ANCHORS.lantern[0], 0.016, CAROUSEL_ANCHORS.lantern[2]]}
        rotation={[-Math.PI / 2, 0, 0]}
        raycast={NOOP_RAYCAST}
        renderOrder={2}
      >
        <circleGeometry args={[0.36, 18]} />
        <meshBasicMaterial
          ref={shadowMatRef}
          map={shadowTex}
          transparent
          opacity={0.34}
          depthWrite={false}
          polygonOffset
          polygonOffsetFactor={-3}
          polygonOffsetUnits={-3}
        />
      </mesh>
      <group
        ref={groupRef}
        name="carousel_amber_lantern"
        position={CAROUSEL_ANCHORS.lantern}
        onPointerOver={(e) => {
          e.stopPropagation();
          setHover(true, carried ? 'warm lantern · tap to set down' : 'warm lantern · tap to carry');
        }}
        onPointerOut={() => setHover(false)}
        onClick={(e) => {
          if (worldStore.getState().drawMode || e.delta > 6) return;
          e.stopPropagation();
          soundEngine.unlock();
          soundEngine.playLanternWarmth();
          worldStore.togglePortableLantern('toggle_carry');
        }}
      >
      <mesh position={[0, 0.045, 0]} material={metalMat} castShadow>
        <boxGeometry args={[0.26, 0.07, 0.26]} />
      </mesh>
      <mesh position={[0, 0.045, 0]} scale={[1.14, 1.35, 1.14]} material={outlineMat}>
        <boxGeometry args={[0.26, 0.07, 0.26]} />
      </mesh>

      <mesh position={[0, 0.2, 0]}>
        <boxGeometry args={[0.22, 0.25, 0.22]} />
        <meshBasicMaterial ref={glassMatRef} color={CAROUSEL_LANTERN_AMBER} toneMapped={false} />
      </mesh>
      {[
        [-0.11, -0.11],
        [0.11, -0.11],
        [-0.11, 0.11],
        [0.11, 0.11],
      ].map(([cx, cz], i) => (
        <mesh key={`lc_${i}`} position={[cx, 0.2, cz]}>
          <boxGeometry args={[0.028, 0.27, 0.028]} />
          <meshBasicMaterial color={CAROUSEL_INK} toneMapped={false} />
        </mesh>
      ))}

      <mesh position={[0, 0.37, 0]} rotation={[0, Math.PI / 4, 0]} material={metalMat} castShadow>
        <coneGeometry args={[0.22, 0.13, 4]} />
      </mesh>
      <mesh position={[0, 0.37, 0]} rotation={[0, Math.PI / 4, 0]} scale={[1.12, 1.16, 1.12]} material={outlineMat}>
        <coneGeometry args={[0.22, 0.13, 4]} />
      </mesh>

      <mesh position={[0, 0.45, 0]} material={metalMat}>
        <torusGeometry args={[0.07, 0.015, 6, 14, Math.PI]} />
      </mesh>

      <pointLight
        ref={lightRef}
        position={[0, 0.24, 0]}
        color="#ffaa42"
        intensity={1.75}
        distance={6.8}
        decay={1.8}
      />
      </group>
    </group>
  );
}

// ============================================================================
// 7. Ep 4 Halftone Mailbox -> Triggers Tilted Handwritten `!mail` Postcard
// ============================================================================

function CarouselMailbox() {
  const activeMail = useCarouselStore().activeMailCard;
  const flagRef = useRef<THREE.Group>(null);
  const doorRef = useRef<THREE.Group>(null);
  const envSpriteRef = useRef<THREE.Sprite>(null);
  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const envelopeIconTex = useMemo(() => getMailboxEnvelopeIconTexture(), []);

  const bodyMat = useMemo(
    () =>
      createCarouselHalftoneMaterial({
        color: '#e6e8e5',
        shadeFactor: 0.78,
        halftoneStrength: 0.72,
        dotScale: UNIFIED_HALFTONE_DOT_SCALE,
      }),
    [],
  );
  const flagMat = useMemo(
    () =>
      createCarouselHalftoneMaterial({
        color: '#c94343',
        shadeFactor: 0.82,
        halftoneStrength: 0.32,
        dotScale: UNIFIED_HALFTONE_DOT_SCALE,
      }),
    [],
  );

  useEffect(() => {
    return () => {
      bodyMat.dispose();
      flagMat.dispose();
    };
  }, [bodyMat, flagMat]);

  useFrame(({ clock }, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    const t = clock.getElapsedTime();
    if (flagRef.current) {
      const targetRot = activeMail ? 0 : -1.1;
      flagRef.current.rotation.x += (targetRot - flagRef.current.rotation.x) * Math.min(1, dt * 8);
    }
    // Hinged rectangular front door swings open when reading mail (`step_662_shot_2`)
    if (doorRef.current) {
      const targetDoor = activeMail ? 1.42 : 0;
      doorRef.current.rotation.x += (targetDoor - doorRef.current.rotation.x) * Math.min(1, dt * 9);
    }
    // Floating bobbing pinkish-red hand-drawn envelope outline icon above mailbox (`step_753_shot_1`)
    if (envSpriteRef.current) {
      const wantIcon = !activeMail;
      const targetScale = wantIcon ? 0.36 : 0.001;
      const curS = envSpriteRef.current.scale.x;
      const nextS = curS + (targetScale - curS) * Math.min(1, dt * 7);
      envSpriteRef.current.visible = nextS > 0.01;
      envSpriteRef.current.scale.set(nextS, nextS, 1);
      envSpriteRef.current.position.y = 1.66 + Math.sin(t * 2.4) * 0.055;
      envSpriteRef.current.material.rotation = Math.sin(t * 1.6) * 0.07;
    }
  });

  return (
    <group
      name="carousel_mailbox"
      position={CAROUSEL_ANCHORS.mailbox}
      rotation={[0, -0.25, 0]}
      onPointerOver={(e) => {
        e.stopPropagation();
        setHover(true, 'mailbox · tap to read !mail');
      }}
      onPointerOut={() => setHover(false)}
      onClick={(e) => {
        if (worldStore.getState().drawMode || e.delta > 6) return;
        e.stopPropagation();
        soundEngine.unlock();
        soundEngine.playPaperPop();
        const card = carouselStore.openLatestMail();
        worldStore.recordPhysicalEvent(`[user opened a !mail letter from ${card.author}]`);
        worldStore.commandWalkTo(
          CAROUSEL_ANCHORS.mailbox[0] - 0.15,
          CAROUSEL_ANCHORS.mailbox[2] + 0.92,
          false,
        );
        worldStore.anim.lookTarget = [
          CAROUSEL_ANCHORS.mailbox[0],
          1.05,
          CAROUSEL_ANCHORS.mailbox[2],
        ];
        speakCarouselPropReaction('mailbox', 'happy', {
          durationMs: 4200,
          overrideText: Math.random() < 0.35 ? `...a letter from ${card.author.toLowerCase()}.` : undefined,
        });
      }}
    >
      <mesh position={[0, 0.016, 0]} rotation={[-Math.PI / 2, 0, 0]} raycast={NOOP_RAYCAST} renderOrder={2}>
        <circleGeometry args={[0.38, 18]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.34} depthWrite={false} polygonOffset polygonOffsetFactor={-3} polygonOffsetUnits={-3} />
      </mesh>
      <mesh position={[0, 0.56, 0]} material={bodyMat} castShadow>
        <boxGeometry args={[0.1, 1.12, 0.1]} />
      </mesh>
      <mesh position={[0, 0.56, 0]} scale={[1.28, 1.02, 1.28]} material={outlineMat}>
        <boxGeometry args={[0.1, 1.12, 0.1]} />
      </mesh>
      <mesh position={[0, 1.14, 0]} material={bodyMat} castShadow>
        <boxGeometry args={[0.34, 0.24, 0.54]} />
      </mesh>
      {/* Generous invisible tap target covering post, box, and floating !mail icon */}
      <mesh position={[0, 1.05, 0]}>
        <boxGeometry args={[0.78, 1.7, 0.85]} />
        <meshBasicMaterial transparent opacity={0} depthWrite={false} />
      </mesh>
      <mesh position={[0, 1.14, 0]} scale={[1.09, 1.12, 1.06]} material={outlineMat}>
        <boxGeometry args={[0.34, 0.24, 0.54]} />
      </mesh>
      <mesh position={[0, 1.26, 0]} rotation={[Math.PI / 2, 0, 0]} material={bodyMat} castShadow>
        <cylinderGeometry args={[0.17, 0.17, 0.54, 12, 1, false, 0, Math.PI]} />
      </mesh>
      {/* Dark interior recess revealed when front door flips open */}
      <mesh position={[0, 1.15, 0.273]}>
        <planeGeometry args={[0.28, 0.22]} />
        <meshBasicMaterial color={CAROUSEL_INK} toneMapped={false} />
      </mesh>
      {/* Hinged front rectangular door flipping open when reading mail (`step_662_shot_2`) */}
      <group ref={doorRef} position={[0, 1.03, 0.282]}>
        <mesh position={[0, 0.125, 0.01]} material={bodyMat} castShadow>
          <boxGeometry args={[0.33, 0.25, 0.026]} />
        </mesh>
        <mesh position={[0, 0.125, 0.01]} scale={[1.07, 1.09, 1.45]} material={outlineMat}>
          <boxGeometry args={[0.33, 0.25, 0.026]} />
        </mesh>
        {/* Small dark latch handle */}
        <mesh position={[0, 0.21, 0.028]}>
          <boxGeometry args={[0.075, 0.024, 0.018]} />
          <meshBasicMaterial color={CAROUSEL_INK} toneMapped={false} />
        </mesh>
      </group>
      <group ref={flagRef} position={[0.19, 1.16, 0.1]}>
        <mesh position={[0, 0.1, 0]} material={flagMat}>
          <boxGeometry args={[0.025, 0.22, 0.04]} />
        </mesh>
        <mesh position={[0, 0.2, 0.04]} material={flagMat}>
          <boxGeometry args={[0.025, 0.07, 0.11]} />
        </mesh>
      </group>
      {/* Floating Pinkish-Red Hand-Drawn Envelope Outline Icon (`step_753_shot_1`) */}
      <sprite ref={envSpriteRef} position={[0, 1.66, 0.04]} scale={[0.36, 0.36, 1]} raycast={NOOP_RAYCAST}>
        <spriteMaterial
          map={envelopeIconTex}
          transparent
          depthWrite={false}
          toneMapped={false}
        />
      </sprite>
    </group>
  );
}

// ============================================================================
// 8. REAL 3D PROP PHYSICS: 3-Cup Shell Game (Hollow Tilt-Open + Motion Arc + Levitation Cheat!)
//    + Rigid-Body Rolling/Bouncing Halftone Ball
//    + Live Topple/Tumble/Restack Halftone Cubes ("Blocks are mean.")
// ============================================================================

const CUP_OFFSETS: ReadonlyArray<number> = [-0.66, 0, 0.66];
const CUP_SWAPS: ReadonlyArray<[number, number]> = [
  [0, 1],
  [1, 2],
  [0, 2],
  [2, 1],
  [1, 0],
];

const BLOCK_REST_POS: ReadonlyArray<[number, number, number]> = [
  [0, 0.18, 0],
  [0.4, 0.18, 0.1],
  [0.02, 0.54, -0.02],
];
const BLOCK_REST_YAW: ReadonlyArray<number> = [0.14, -0.22, -0.08];

interface CarouselBlockBody {
  px: number;
  py: number;
  pz: number;
  vx: number;
  vy: number;
  vz: number;
  rx: number;
  ry: number;
  rz: number;
  avx: number;
  avy: number;
  avz: number;
}

function CarouselShellCupsBallAndBlocks() {
  const shellGame = useCarouselStore().shellGame;
  const cupRefs = useRef<(THREE.Group | null)[]>([null, null, null]);
  const cupShadowRefs = useRef<(THREE.Mesh | null)[]>([null, null, null]);
  const cupArcRefs = useRef<(THREE.Sprite | null)[]>([null, null, null]);
  const cupArcAgeRef = useRef<[number, number, number]>([9, 9, 9]);
  const prevLiftedCupRef = useRef<number | null>(null);
  const hiddenBallRef = useRef<THREE.Mesh>(null);
  const cupOrderRef = useRef<[number, number, number]>([0, 1, 2]);
  const shuffleTimerRef = useRef(0);
  const lastShuffleSeqRef = useRef(0);

  // Full 3D rigid-body rolling/bouncing physics for the iconic Ep 1 white halftone ball!
  const ballRootRef = useRef<THREE.Group>(null);
  const ballMeshRef = useRef<THREE.Group>(null);
  const ballShadowRef = useRef<THREE.Mesh>(null);
  const ballPosRef = useRef(new THREE.Vector3(CAROUSEL_ANCHORS.ball[0], 0.25, CAROUSEL_ANCHORS.ball[2]));
  const ballVelRef = useRef(new THREE.Vector3(0, 0, 0));
  const lastKickSeqRef = useRef(worldStore.anim.ballKickSeq);

  // Real 3D rigid-body tumble/topple/restack physics for the 3 halftone wooden blocks (`step_567_shot_3`)!
  const blockRefs = useRef<(THREE.Group | null)[]>([null, null, null]);
  const blockShadowRefs = useRef<(THREE.Mesh | null)[]>([null, null, null]);
  // Full world-space rigid-body cubes so Yumi OR the Creator can carry/throw any block ANYWHERE on the disc!
  const blockBodiesRef = useRef<CarouselBlockBody[]>(
    BLOCK_REST_POS.map((p, i) => ({
      px: CAROUSEL_ANCHORS.blocks[0] + p[0],
      py: p[1],
      pz: CAROUSEL_ANCHORS.blocks[2] + p[2],
      vx: 0,
      vy: 0,
      vz: 0,
      rx: 0,
      ry: BLOCK_REST_YAW[i],
      rz: 0,
      avx: 0,
      avy: 0,
      avz: 0,
    })),
  );
  const blocksScatteredRef = useRef(false);
  const blocksRestackingRef = useRef(false);
  const lastBlockCountRef = useRef(worldStore.physicsBlocks.length);
  const lastThrowSeqRef = useRef(carouselLiveRef.throwObjectSeq);
  const lastRestackSeqRef = useRef(carouselLiveRef.blocksRestackSeq);
  const lastBonkAtRef = useRef(0);

  // Zero-GC direct Creator grab & toss state (mouse / touch drag on ball or any halftone block!)
  const { camera, controls } = useThree((s) => ({
    camera: s.camera,
    controls: s.controls as { enabled: boolean } | null,
  }));
  const dragStateRef = useRef<{
    kind: 'none' | 'ball' | 'block';
    blockIdx: number;
    pointerId: number;
    downClientX: number;
    downClientY: number;
    moved: boolean;
    prevWorldX: number;
    prevWorldZ: number;
    velX: number;
    velZ: number;
    lastMoveMs: number;
  }>({
    kind: 'none',
    blockIdx: -1,
    pointerId: -1,
    downClientX: 0,
    downClientY: 0,
    moved: false,
    prevWorldX: 0,
    prevWorldZ: 0,
    velX: 0,
    velZ: 0,
    lastMoveMs: 0,
  });
  const dragRayRef = useRef(new THREE.Raycaster());
  const dragNdcRef = useRef(new THREE.Vector2());
  const dragPlaneRef = useRef(new THREE.Plane(new THREE.Vector3(0, 1, 0), -1.05));
  const dragHitRef = useRef(new THREE.Vector3());

  useEffect(() => {
    const projectClientToLiftPlane = (clientX: number, clientY: number): THREE.Vector3 | null => {
      const w = window.innerWidth || 1;
      const h = window.innerHeight || 1;
      dragNdcRef.current.set((clientX / w) * 2 - 1, -(clientY / h) * 2 + 1);
      dragRayRef.current.setFromCamera(dragNdcRef.current, camera);
      const hit = dragRayRef.current.ray.intersectPlane(dragPlaneRef.current, dragHitRef.current);
      if (!hit) return null;
      const r = Math.hypot(hit.x, hit.z);
      const maxR = CAROUSEL_WALKABLE_RADIUS - 0.25;
      if (r > maxR && r > 0.001) {
        hit.x = (hit.x / r) * maxR;
        hit.z = (hit.z / r) * maxR;
      }
      return hit;
    };

    const onWindowPointerMove = (ev: PointerEvent) => {
      const ds = dragStateRef.current;
      if (ds.kind === 'none' || ev.pointerId !== ds.pointerId) return;
      const distPx = Math.hypot(ev.clientX - ds.downClientX, ev.clientY - ds.downClientY);
      if (!ds.moved && distPx > 8) {
        ds.moved = true;
        carouselLiveRef.userDraggingProp = true;
        if (controls) controls.enabled = false;
        soundEngine.playLiftHeave(ds.kind === 'block' ? 0.72 : 0.45);
        // Release from Yumi's hands if user snatches the object she was carrying!
        if (
          (ds.kind === 'ball' && carouselLiveRef.carriedObject === 'ball') ||
          (ds.kind === 'block' && carouselLiveRef.carriedObject === 'block' && carouselLiveRef.carriedBlockIndex === ds.blockIdx)
        ) {
          carouselLiveRef.carriedObject = 'none';
          carouselLiveRef.carriedBlockIndex = -1;
          carouselLiveRef.carryWeight = 0;
          carouselLiveRef.carryEffortPhase = 'none';
        }
      }
      if (!ds.moved) return;

      const hit = projectClientToLiftPlane(ev.clientX, ev.clientY);
      if (!hit) return;
      const now = performance.now();
      const dtSec = Math.max(0.012, (now - ds.lastMoveMs) / 1000);
      ds.velX = THREE.MathUtils.clamp((hit.x - ds.prevWorldX) / dtSec, -10, 10);
      ds.velZ = THREE.MathUtils.clamp((hit.z - ds.prevWorldZ) / dtSec, -10, 10);
      ds.prevWorldX = hit.x;
      ds.prevWorldZ = hit.z;
      ds.lastMoveMs = now;

      if (ds.kind === 'ball') {
        ballPosRef.current.set(hit.x, 1.05, hit.z);
        ballVelRef.current.set(0, 0, 0);
        worldStore.anim.lookTarget = [hit.x, 1.05, hit.z];
      } else if (ds.kind === 'block' && ds.blockIdx >= 0) {
        const b = blockBodiesRef.current[ds.blockIdx];
        if (b) {
          blocksScatteredRef.current = true;
          blocksRestackingRef.current = false;
          b.px = hit.x;
          b.py = 1.15;
          b.pz = hit.z;
          b.vx = 0;
          b.vy = 0;
          b.vz = 0;
          worldStore.anim.lookTarget = [hit.x, 1.15, hit.z];
        }
      }
    };

    const finishDrag = (ev: PointerEvent) => {
      const ds = dragStateRef.current;
      if (ds.kind === 'none' || ev.pointerId !== ds.pointerId) return;
      const wasMoved = ds.moved;
      const kind = ds.kind;
      const bIdx = ds.blockIdx;
      const throwVx = ds.velX * 0.65;
      const throwVz = ds.velZ * 0.65;
      ds.kind = 'none';
      ds.blockIdx = -1;
      ds.pointerId = -1;
      ds.moved = false;
      carouselLiveRef.userDraggingProp = false;
      if (controls) controls.enabled = true;

      if (!wasMoved) return;
      if (kind === 'ball') {
        ballVelRef.current.set(throwVx, 2.2, throwVz);
        soundEngine.playBallKick();
        miWorldContinuity.recordBallMoved('user');
        carouselLiveRef.pendingBallCatchAt = performance.now() + 560;
        carouselLiveRef.pendingBallPasserPos[0] = userAvatarState.active ? userAvatarState.x : camera.position.x;
        carouselLiveRef.pendingBallPasserPos[1] = 0;
        carouselLiveRef.pendingBallPasserPos[2] = userAvatarState.active ? userAvatarState.z : camera.position.z;
        worldStore.recordPhysicalEvent('[user lifted and tossed the white halftone ball]');
        speakCarouselPropReaction('ball', 'surprised', { durationMs: 3200 });
      } else if (kind === 'block' && bIdx >= 0) {
        const b = blockBodiesRef.current[bIdx];
        if (b) {
          blocksScatteredRef.current = true;
          blocksRestackingRef.current = false;
          miWorldContinuity.setBlocksState('toppled');
          b.vx = throwVx;
          b.vy = 1.1;
          b.vz = throwVz;
          b.avx = (Math.random() - 0.5) * 8;
          b.avy = (Math.random() - 0.5) * 6;
          b.avz = (Math.random() - 0.5) * 8;
          soundEngine.playBlockThud();
          worldStore.recordPhysicalEvent('[user picked up and dropped a halftone block onto the disc]');
        }
      }
    };

    window.addEventListener('pointermove', onWindowPointerMove);
    window.addEventListener('pointerup', finishDrag);
    window.addEventListener('pointercancel', finishDrag);
    return () => {
      window.removeEventListener('pointermove', onWindowPointerMove);
      window.removeEventListener('pointerup', finishDrag);
      window.removeEventListener('pointercancel', finishDrag);
      if (carouselLiveRef.userDraggingProp) {
        carouselLiveRef.userDraggingProp = false;
        if (controls) controls.enabled = true;
      }
    };
  }, [camera, controls]);

  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const cupArcTex = useMemo(() => getCupMotionArcTexture(), []);

  const { cupMat, cupInnerMat, cupRimMat, ballMat, blockMat, blockGeo, blockEdgesGeo, edgeMat } = useMemo(() => {
    const cMat = createCarouselHalftoneMaterial({
      color: '#e8eae7',
      shadeFactor: 0.78,
      halftoneStrength: 0.72,
      dotScale: UNIFIED_HALFTONE_DOT_SCALE,
    });
    const ciMat = new THREE.MeshBasicMaterial({
      color: '#faf9f5',
      side: THREE.BackSide,
      toneMapped: false,
    });
    const crMat = new THREE.MeshBasicMaterial({
      color: CAROUSEL_INK,
      toneMapped: false,
    });
    const bMat = createCarouselHalftoneMaterial({
      color: '#eef0ed',
      shadeFactor: 0.80,
      halftoneStrength: 0.68,
      dotScale: UNIFIED_HALFTONE_DOT_SCALE,
    });
    const kMat = createCarouselHalftoneMaterial({
      color: '#dfe2df',
      shadeFactor: 0.76,
      halftoneStrength: 0.74,
      dotScale: UNIFIED_HALFTONE_DOT_SCALE,
    });
    const kGeo = new THREE.BoxGeometry(0.36, 0.36, 0.36);
    const kEdges = new THREE.EdgesGeometry(kGeo);
    const eMat = new THREE.LineBasicMaterial({ color: CAROUSEL_INK, toneMapped: false });
    return {
      cupMat: cMat,
      cupInnerMat: ciMat,
      cupRimMat: crMat,
      ballMat: bMat,
      blockMat: kMat,
      blockGeo: kGeo,
      blockEdgesGeo: kEdges,
      edgeMat: eMat,
    };
  }, []);

  useEffect(() => {
    return () => {
      cupMat.dispose();
      cupInnerMat.dispose();
      cupRimMat.dispose();
      ballMat.dispose();
      blockMat.dispose();
      blockGeo.dispose();
      blockEdgesGeo.dispose();
      edgeMat.dispose();
    };
  }, [cupMat, cupInnerMat, cupRimMat, ballMat, blockMat, blockGeo, blockEdgesGeo, edgeMat]);

  const lastToppleSeqRef = useRef(carouselLiveRef.blocksToppleSeq);
  const triggerToppleBlocks = () => {
    const bodies = blockBodiesRef.current;
    blocksScatteredRef.current = true;
    blocksRestackingRef.current = false;
    const kicks: ReadonlyArray<[number, number, number]> = [
      [-1.35, 2.6, 0.85],
      [1.45, 2.2, 0.95],
      [0.25, 3.6, -1.25],
    ];
    for (let i = 0; i < 3; i++) {
      const b = bodies[i];
      b.vx = kicks[i][0] + (Math.random() - 0.5) * 0.55;
      b.vy = kicks[i][1] + Math.random() * 0.55;
      b.vz = kicks[i][2] + (Math.random() - 0.5) * 0.55;
      b.avx = (Math.random() - 0.5) * 9.5;
      b.avy = (Math.random() - 0.5) * 7.5;
      b.avz = (Math.random() - 0.5) * 9.5;
    }
  };

  useFrame(({ clock }, rawDelta) => {
    const dt = Math.min(rawDelta, 0.05);
    const t = clock.getElapsedTime();

    // --- A. 3-Cup Shell Game Curved-Arc Swap Physics, Hollow Tilt-Open & Cheat Levitation ---
    if (shellGame.shuffleSeq !== lastShuffleSeqRef.current) {
      lastShuffleSeqRef.current = shellGame.shuffleSeq;
      shuffleTimerRef.current = 0;
      cupOrderRef.current = [0, 1, 2];
    }

    // Detect fresh cup reveal to fire curved white ink motion-arc slash (`step_764_shot_3`)
    if (shellGame.phase === 'revealed' && shellGame.liftedCupIndex !== prevLiftedCupRef.current) {
      prevLiftedCupRef.current = shellGame.liftedCupIndex;
      if (shellGame.liftedCupIndex !== null) {
        cupArcAgeRef.current[shellGame.liftedCupIndex] = 0;
      }
    } else if (shellGame.phase !== 'revealed') {
      prevLiftedCupRef.current = null;
    }

    const totalShuffleDur = 2.0; // 5 crisp 0.40s curved arc swaps
    if (shellGame.phase === 'shuffling') {
      shuffleTimerRef.current += dt;
      const swapDur = totalShuffleDur / CUP_SWAPS.length;
      const swapIdx = Math.min(CUP_SWAPS.length - 1, Math.floor(shuffleTimerRef.current / swapDur));
      const localU = Math.min(1, (shuffleTimerRef.current - swapIdx * swapDur) / swapDur);
      const easeU = localU * localU * (3 - 2 * localU);

      const baseOrder: [number, number, number] = [0, 1, 2];
      for (let s = 0; s < swapIdx; s++) {
        const [a, b] = CUP_SWAPS[s];
        const tmp = baseOrder[a];
        baseOrder[a] = baseOrder[b];
        baseOrder[b] = tmp;
      }
      const [sa, sb] = CUP_SWAPS[swapIdx];

      for (let i = 0; i < 3; i++) {
        const g = cupRefs.current[i];
        if (!g) continue;
        const slot = baseOrder[i];
        let x = CUP_OFFSETS[slot];
        let z = 0;
        if (slot === sa) {
          const x0 = CUP_OFFSETS[sa];
          const x1 = CUP_OFFSETS[sb];
          x = THREE.MathUtils.lerp(x0, x1, easeU);
          z = Math.sin(easeU * Math.PI) * 0.34;
        } else if (slot === sb) {
          const x0 = CUP_OFFSETS[sb];
          const x1 = CUP_OFFSETS[sa];
          x = THREE.MathUtils.lerp(x0, x1, easeU);
          z = -Math.sin(easeU * Math.PI) * 0.34;
        }
        g.position.set(x, 0, z);
        g.rotation.set(0, 0, 0);
        const sh = cupShadowRefs.current[i];
        if (sh) {
          sh.position.set(x, 0.011, z);
          sh.scale.setScalar(1);
        }
      }

      if (shuffleTimerRef.current >= totalShuffleDur) {
        const finalOrder: [number, number, number] = [0, 1, 2];
        for (let s = 0; s < CUP_SWAPS.length; s++) {
          const [a, b] = CUP_SWAPS[s];
          const tmp = finalOrder[a];
          finalOrder[a] = finalOrder[b];
          finalOrder[b] = tmp;
        }
        cupOrderRef.current = finalOrder;
        carouselStore.finishShellShuffle();
      }
    } else {
      for (let i = 0; i < 3; i++) {
        const g = cupRefs.current[i];
        if (!g) continue;
        const slot = cupOrderRef.current[i];
        const targetX = CUP_OFFSETS[slot];
        const isLifted = shellGame.phase === 'revealed' && shellGame.liftedCupIndex === i;
        const isCheatingLevitate =
          shellGame.phase === 'revealed' &&
          shellGame.lastResult === 'yumi_cheated' &&
          shellGame.liftedCupIndex === i;
        // Exact Short "Cheater" cup levitation (`0.88m` float) OR hollow flip-open tilt toward camera (`step_764_shot_2..3`)!
        const targetY = isCheatingLevitate
          ? 0.88 + Math.sin(t * 4.8) * 0.07
          : isLifted
            ? 0.42
            : 0;
        const targetRotX = isCheatingLevitate
          ? -0.25 + Math.cos(t * 3.4) * 0.14
          : isLifted
            ? -1.28
            : 0;
        const targetRotZ = isCheatingLevitate
          ? Math.sin(t * 3.8) * 0.18
          : isLifted
            ? 0.14
            : 0;
        const ease = 1 - Math.exp(-10.5 * dt);
        g.position.x += (targetX - g.position.x) * ease;
        g.position.y += (targetY - g.position.y) * ease;
        g.position.z += (0 - g.position.z) * ease;
        g.rotation.x += (targetRotX - g.rotation.x) * ease;
        g.rotation.z += (targetRotZ - g.rotation.z) * ease;

        const sh = cupShadowRefs.current[i];
        if (sh) {
          sh.position.set(g.position.x, 0.016, g.position.z);
          const shOut = computeDynamicContactShadow(g.position.y, 0.34, _propShadowOut);
          sh.scale.setScalar(shOut.scale);
          sh.visible = shOut.visible;
          (sh.material as THREE.MeshBasicMaterial).opacity = shOut.opacity;
        }
      }
    }

    // Animate curved white ink motion-arc slash trails when cups flip open (`step_764_shot_3`)
    for (let i = 0; i < 3; i++) {
      const arc = cupArcRefs.current[i];
      if (!arc) continue;
      if (cupArcAgeRef.current[i] < 0.52) {
        cupArcAgeRef.current[i] += dt;
        const u = Math.min(1, cupArcAgeRef.current[i] / 0.48);
        const g = cupRefs.current[i];
        arc.visible = u < 1;
        if (g) {
          arc.position.set(g.position.x, 0.38 + u * 0.24, g.position.z + 0.08);
        }
        const sc = 0.55 + u * 0.48;
        arc.scale.set(sc, sc, 1);
        (arc.material as THREE.SpriteMaterial).opacity = Math.max(0, (1 - u) * 0.95);
      } else if (arc.visible) {
        arc.visible = false;
      }
    }

    if (hiddenBallRef.current) {
      const ballCup = shellGame.ballCupIndex;
      const g = cupRefs.current[ballCup];
      hiddenBallRef.current.visible =
        shellGame.phase === 'revealed' && shellGame.lastResult !== 'yumi_cheated';
      if (g) {
        hiddenBallRef.current.position.set(g.position.x, 0.095, g.position.z);
      }
    }

    // --- B. Full 3D Rigid-Body Rolling, Lifting, Throwing & Bowling Physics for Ep 1 Halftone White Ball ---
    const bp = ballPosRef.current;
    const bv = ballVelRef.current;
    const anim = worldStore.anim;
    const ballR = 0.25;
    const isBallCarried = carouselLiveRef.carriedObject === 'ball';
    const isBallDragged = dragStateRef.current.kind === 'ball' && dragStateRef.current.moved;

    // Handle one-shot Yumi throw / drop impulse for ball OR halftone block!
    if (carouselLiveRef.throwObjectSeq !== lastThrowSeqRef.current) {
      lastThrowSeqRef.current = carouselLiveRef.throwObjectSeq;
      const [ax, ay, az] = carouselLiveRef.carryAnchorWorldPos;
      const [dx, isThrowFlag, dz] = carouselLiveRef.throwDir;
      const pwr = carouselLiveRef.throwPower || 4.8;
      if (carouselLiveRef.throwObjectKind === 'ball') {
        bp.set(ax, Math.max(ballR + 0.05, ay), az);
        bv.set(dx * pwr, isThrowFlag > 0.5 ? 3.5 + pwr * 0.22 : 0.45, dz * pwr);
        soundEngine.playBallKick();
      } else if (carouselLiveRef.throwObjectKind === 'block' && carouselLiveRef.throwBlockIndex >= 0) {
        const b = blockBodiesRef.current[carouselLiveRef.throwBlockIndex];
        if (b) {
          blocksScatteredRef.current = true;
          blocksRestackingRef.current = false;
          b.px = ax;
          b.py = Math.max(0.24, ay);
          b.pz = az;
          b.vx = dx * pwr * 0.82;
          b.vy = isThrowFlag > 0.5 ? 3.1 + pwr * 0.16 : 0.35;
          b.vz = dz * pwr * 0.82;
          b.avx = (Math.random() - 0.5) * 7.5;
          b.avy = (Math.random() - 0.5) * 6.0;
          b.avz = (Math.random() - 0.5) * 7.5;
          soundEngine.playBlockThud();
        }
      }
    }

    if (anim.ballKickSeq !== lastKickSeqRef.current) {
      lastKickSeqRef.current = anim.ballKickSeq;
      if (carouselLiveRef.carriedObject === 'ball') {
        carouselLiveRef.carriedObject = 'none';
        carouselLiveRef.carryWeight = 0;
        carouselLiveRef.carryEffortPhase = 'none';
      }
      bv.set(anim.ballKickVel[0], anim.ballKickVel[1], anim.ballKickVel[2]);
    }

    if (isBallCarried) {
      // Smoothly seat the actual 3D white halftone ball right between Yumi's two white sphere hands!
      const [cx, cy, cz] = carouselLiveRef.carryAnchorWorldPos;
      const ease = 1 - Math.exp(-18 * dt);
      bp.x += (cx - bp.x) * ease;
      bp.y += (Math.max(ballR, cy) - bp.y) * ease;
      bp.z += (cz - bp.z) * ease;
      bv.set(0, 0, 0);
    } else if (!isBallDragged) {
      // ALWAYS check solid physical bump between Yumi and the ball (even when stationary!)
      const mdx0 = bp.x - anim.position[0];
      const mdz0 = bp.z - anim.position[2];
      const md0 = Math.hypot(mdx0, mdz0);
      if (md0 < 0.64 && md0 > 0.001 && bp.y < 1.05) {
        const nx = mdx0 / md0;
        const nz = mdz0 / md0;
        bp.x = anim.position[0] + nx * 0.64;
        bp.z = anim.position[2] + nz * 0.64;
        const miSpd = Math.hypot(anim.velocity[0] || 0, anim.velocity[1] || 0);
        if (miSpd > 0.25) {
          // Yumi's solid footsteps physically push & roll the ball!
          bv.x = (anim.velocity[0] || 0) * 1.45 + nx * 1.65;
          bv.z = (anim.velocity[1] || 0) * 1.45 + nz * 1.65;
          bv.y = Math.max(bv.y, 0.75);
          soundEngine.playBallKick();
          carouselStore.triggerBodyRecoil(-0.04, 0.06);
        } else {
          const vn = bv.x * nx + bv.z * nz;
          if (vn < 0) {
            bv.x -= 1.55 * vn * nx;
            bv.z -= 1.55 * vn * nz;
          }
        }
      }

      if (bv.lengthSq() > 0.0008 || bp.y > ballR + 0.004) {
        bv.y -= 15.2 * dt;
        bp.x += bv.x * dt;
        bp.y += bv.y * dt;
        bp.z += bv.z * dt;

        // Ground bounce + rolling friction
        if (bp.y <= ballR) {
          bp.y = ballR;
          if (Math.abs(bv.y) > 0.72) {
            bv.y = -bv.y * 0.62;
            soundEngine.playBallKick();
          } else {
            bv.y = 0;
          }
          const damp = Math.exp(-1.55 * dt);
          bv.x *= damp;
          bv.z *= damp;
          if (Math.hypot(bv.x, bv.z) < 0.04) {
            bv.x = 0;
            bv.z = 0;
          }
        }

        // Disc edge bounce (`r = CAROUSEL_WALKABLE_RADIUS`)
        const distR = Math.hypot(bp.x, bp.z);
        const maxBallR = CAROUSEL_WALKABLE_RADIUS - 0.1;
        if (distR > maxBallR && distR > 0.001) {
          const nx = bp.x / distR;
          const nz = bp.z / distR;
          bp.x = nx * maxBallR;
          bp.z = nz * maxBallR;
          const vn = bv.x * nx + bv.z * nz;
          if (vn > 0) {
            bv.x -= 1.75 * vn * nx;
            bv.z -= 1.75 * vn * nz;
            soundEngine.playPaperPop();
          }
        }

        // Bounce cleanly off static props (excluding blocks since ball bowls blocks!)
        for (let c = 0; c < CAROUSEL_STATIC_COLLIDERS.length; c++) {
          const col = CAROUSEL_STATIC_COLLIDERS[c];
          if (col.id === 'blocks') continue;
          const dx = bp.x - col.x;
          const dz = bp.z - col.z;
          const d = Math.hypot(dx, dz);
          const minD = col.radius + ballR;
          if (d < minD && d > 0.001) {
            const nx = dx / d;
            const nz = dz / d;
            bp.x = col.x + nx * minD;
            bp.z = col.z + nz * minD;
            const vn = bv.x * nx + bv.z * nz;
            if (vn < 0) {
              bv.x -= 1.65 * vn * nx;
              bv.z -= 1.65 * vn * nz;
            }
          }
        }

        // True rolling quaternion rotation matching exact XZ velocity vector (zero GC!)
        const horizSpeed = Math.hypot(bv.x, bv.z);
        if (ballMeshRef.current && horizSpeed > 0.01) {
          _rollAxis.set(bv.z, 0, -bv.x).normalize();
          const angle = (horizSpeed * dt) / ballR;
          _rollQuat.setFromAxisAngle(_rollAxis, angle);
          ballMeshRef.current.quaternion.premultiply(_rollQuat);
        }
      }
    }

    if (ballRootRef.current) {
      ballRootRef.current.position.set(bp.x, 0, bp.z);
    }
    if (ballMeshRef.current) {
      ballMeshRef.current.position.y = bp.y;
    }
    if (ballShadowRef.current) {
      const lift = Math.max(0, bp.y - ballR);
      const shOut = computeDynamicContactShadow(lift, 0.36, _propShadowOut);
      ballShadowRef.current.scale.setScalar(shOut.scale);
      ballShadowRef.current.visible = shOut.visible;
      (ballShadowRef.current.material as THREE.MeshBasicMaterial).opacity = shOut.opacity;
    }
    if (!anim.ballWorldPos) {
      anim.ballWorldPos = [bp.x, bp.y, bp.z];
    } else {
      anim.ballWorldPos[0] = bp.x;
      anim.ballWorldPos[1] = bp.y;
      anim.ballWorldPos[2] = bp.z;
    }

    // --- C. Full World-Space Rigid-Body Physics, Lifting, Bowling & Head-Bonk for the 3 Halftone Blocks ---
    if (carouselLiveRef.blocksToppleSeq !== lastToppleSeqRef.current) {
      lastToppleSeqRef.current = carouselLiveRef.blocksToppleSeq;
      triggerToppleBlocks();
    }
    if (carouselLiveRef.blocksRestackSeq !== lastRestackSeqRef.current) {
      lastRestackSeqRef.current = carouselLiveRef.blocksRestackSeq;
      blocksRestackingRef.current = true;
    }
    if (worldStore.physicsBlocks.length !== lastBlockCountRef.current) {
      lastBlockCountRef.current = worldStore.physicsBlocks.length;
      if (!blocksScatteredRef.current) {
        triggerToppleBlocks();
      } else {
        blocksRestackingRef.current = true;
      }
    }

    const bodies = blockBodiesRef.current;
    const ballSpeedNow = Math.hypot(bv.x, bv.y, bv.z);
    let allRestacked = true;
    const nowPerf = performance.now();

    for (let i = 0; i < 3; i++) {
      const b = bodies[i];
      const grp = blockRefs.current[i];
      if (!grp) continue;

      const isThisCarried =
        carouselLiveRef.carriedObject === 'block' && carouselLiveRef.carriedBlockIndex === i;
      const isThisDragged =
        dragStateRef.current.kind === 'block' &&
        dragStateRef.current.moved &&
        dragStateRef.current.blockIdx === i;

      if (isThisCarried) {
        // Physically lock the actual 3D halftone cube between Yumi's two white sphere hands!
        const [cx, cy, cz] = carouselLiveRef.carryAnchorWorldPos;
        const ease = 1 - Math.exp(-18 * dt);
        b.px += (cx - b.px) * ease;
        b.py += (Math.max(0.24, cy) - b.py) * ease;
        b.pz += (cz - b.pz) * ease;
        b.rx += (0 - b.rx) * ease;
        b.ry += (anim.facingAngle - b.ry) * ease;
        b.rz += (0 - b.rz) * ease;
        b.vx = 0;
        b.vy = 0;
        b.vz = 0;
        b.avx = 0;
        b.avy = 0;
        b.avz = 0;
        allRestacked = false;
      } else if (isThisDragged) {
        allRestacked = false;
      } else if (blocksRestackingRef.current) {
        const restX = CAROUSEL_ANCHORS.blocks[0] + BLOCK_REST_POS[i][0];
        const restY = BLOCK_REST_POS[i][1];
        const restZ = CAROUSEL_ANCHORS.blocks[2] + BLOCK_REST_POS[i][2];
        const restYaw = BLOCK_REST_YAW[i];
        const ease = 1 - Math.exp(-8.2 * dt);
        b.px += (restX - b.px) * ease;
        b.py += (restY - b.py) * ease;
        b.pz += (restZ - b.pz) * ease;
        b.rx += (0 - b.rx) * ease;
        b.ry += (restYaw - b.ry) * ease;
        b.rz += (0 - b.rz) * ease;
        b.vx = 0;
        b.vy = 0;
        b.vz = 0;
        b.avx = 0;
        b.avy = 0;
        b.avz = 0;
        if (Math.hypot(b.px - restX, b.py - restY, b.pz - restZ) > 0.015) {
          allRestacked = false;
        }
      } else {
        // Ball ↔ Block Bowling Collision (rolling or thrown ball knocks stacked blocks flying!)
        if (!isBallCarried && !isBallDragged && ballSpeedNow > 0.95) {
          const bdx = b.px - bp.x;
          const bdy = b.py - bp.y;
          const bdz = b.pz - bp.z;
          const bd = Math.hypot(bdx, bdy, bdz);
          if (bd < 0.56 && bd > 0.001) {
            if (!blocksScatteredRef.current) {
              triggerToppleBlocks();
              worldStore.recordPhysicalEvent('[the rolling ball bowled over the halftone blocks]');
              soundEngine.playBlockTopple(3);
            }
            const nx = bdx / bd;
            const nz = bdz / bd;
            b.vx += bv.x * 0.72 + nx * 1.4;
            b.vy = Math.max(b.vy, 1.9);
            b.vz += bv.z * 0.72 + nz * 1.4;
            b.avx += (Math.random() - 0.5) * 9;
            b.avz += (Math.random() - 0.5) * 9;
            bv.x *= 0.65;
            bv.z *= 0.65;
          }
        }

        // Yumi ↔ Loose Block solid push OR falling-block Head-Bonk ("ow... the blocks are mean.")!
        const ydx = b.px - anim.position[0];
        const ydz = b.pz - anim.position[2];
        const yd = Math.hypot(ydx, ydz);
        if (yd < 0.56 && yd > 0.001) {
          if (b.py > 0.62 && b.vy < -0.75 && nowPerf - lastBonkAtRef.current > 2400) {
            // REAL HEAD BONK!
            lastBonkAtRef.current = nowPerf;
            const nx = ydx / yd;
            const nz = ydz / yd;
            b.vx = nx * 2.2;
            b.vy = 2.6;
            b.vz = nz * 2.2;
            b.avx = 7.5;
            b.avz = -6.5;
            soundEngine.playBonkBoing();
            carouselStore.triggerBodyRecoil(-0.14, 0.16);
            carouselStore.triggerYumiDizzy(3600);
            worldStore.recordPhysicalEvent('[a falling halftone block bonked Mi on the head]');
            speakCarouselPropReaction('blocks', 'annoyed', {
              durationMs: 4200,
              overrideText: '...ow. the blocks are mean.',
            });
          } else if (blocksScatteredRef.current && b.py < 0.45) {
            // Solid floor-level push when Yumi walks into a scattered cube!
            const nx = ydx / yd;
            const nz = ydz / yd;
            b.px = anim.position[0] + nx * 0.56;
            b.pz = anim.position[2] + nz * 0.56;
            const miSpd = Math.hypot(anim.velocity[0] || 0, anim.velocity[1] || 0);
            if (miSpd > 0.25) {
              b.vx = (anim.velocity[0] || 0) * 0.95 + nx * 0.85;
              b.vz = (anim.velocity[1] || 0) * 0.95 + nz * 0.85;
              b.avy += (Math.random() - 0.5) * 3.5;
            }
          }
        }

        // Integrate rigid-body gravity & tumble whenever scattered or moving
        if (
          blocksScatteredRef.current ||
          Math.abs(b.vx) > 0.02 ||
          Math.abs(b.vy) > 0.02 ||
          Math.abs(b.vz) > 0.02 ||
          b.py > 0.2
        ) {
          const isRestStackedTop = !blocksScatteredRef.current && i === 2;
          if (!isRestStackedTop) {
            b.vy -= 15.2 * dt;
            b.px += b.vx * dt;
            b.py += b.vy * dt;
            b.pz += b.vz * dt;
            b.rx += b.avx * dt;
            b.ry += b.avy * dt;
            b.rz += b.avz * dt;

            if (b.py <= 0.18) {
              b.py = 0.18;
              if (Math.abs(b.vy) > 0.65) {
                b.vy = -b.vy * 0.42;
                soundEngine.playBlockThud();
              } else {
                b.vy = 0;
              }
              const damp = Math.exp(-4.6 * dt);
              b.vx *= damp;
              b.vz *= damp;
              b.avx *= damp;
              b.avy *= damp;
              b.avz *= damp;
              if (Math.hypot(b.vx, b.vz) < 0.08 && Math.abs(b.vy) < 0.05) {
                const snapX = Math.round(b.rx / (Math.PI * 0.5)) * (Math.PI * 0.5);
                const snapZ = Math.round(b.rz / (Math.PI * 0.5)) * (Math.PI * 0.5);
                b.rx += (snapX - b.rx) * Math.min(1, dt * 10);
                b.rz += (snapZ - b.rz) * Math.min(1, dt * 10);
              }
            }
            // Keep scattered/thrown blocks safely inside the floating circular disc!
            const discR = Math.hypot(b.px, b.pz);
            const maxDiscR = CAROUSEL_WALKABLE_RADIUS - 0.22;
            if (discR > maxDiscR && discR > 0.001) {
              const nx = b.px / discR;
              const nz = b.pz / discR;
              b.px = nx * maxDiscR;
              b.pz = nz * maxDiscR;
              const vn = b.vx * nx + b.vz * nz;
              if (vn > 0) {
                b.vx -= 1.5 * vn * nx;
                b.vz -= 1.5 * vn * nz;
              }
            }
          }
        }
      }

      grp.position.set(b.px, b.py, b.pz);
      grp.rotation.set(b.rx, b.ry, b.rz);
      const bSh = blockShadowRefs.current[i];
      if (bSh) {
        bSh.position.set(b.px, 0.016, b.pz);
        const lift = Math.max(0, b.py - 0.18);
        const shOut = computeDynamicContactShadow(lift, 0.34, _propShadowOut);
        bSh.scale.setScalar(shOut.scale);
        bSh.visible = shOut.visible;
        (bSh.material as THREE.MeshBasicMaterial).opacity = shOut.opacity;
      }
      carouselLiveRef.blockWorldPositions[i][0] = b.px;
      carouselLiveRef.blockWorldPositions[i][1] = b.py;
      carouselLiveRef.blockWorldPositions[i][2] = b.pz;
    }
    if (blocksRestackingRef.current && allRestacked) {
      blocksRestackingRef.current = false;
      blocksScatteredRef.current = false;
    }
  });

  const handleCupTap = (cupIndex: number, e: ThreeEvent<MouseEvent>) => {
    if (worldStore.getState().drawMode || e.delta > 6) return;
    e.stopPropagation();
    soundEngine.unlock();

    if (shellGame.phase === 'idle' || shellGame.phase === 'revealed') {
      soundEngine.playCupSlide();
      carouselStore.startShellGame();
      worldStore.recordPhysicalEvent('[user started shuffling the three shell game cups]');
      // Exact Short "Cheater" peeking blush (`— —`) while cups shuffle!
      carouselStore.triggerYumiPeeking(2100);
      worldStore.commandWalkTo(
        CAROUSEL_ANCHORS.shellCups[0] - 0.72,
        CAROUSEL_ANCHORS.shellCups[2] - 0.62,
        false,
      );
      speakCarouselPropReaction('shell_cups', 'smug', { durationMs: 3800 });
      return;
    }

    if (shellGame.phase === 'picking') {
      soundEngine.playCupLift();
      // 30% chance Yumi playfully cheats by levitating the cup with her iconic Smug Side-Glance!
      const cheat = Math.random() < 0.3;
      const result = carouselStore.pickShellCup(cupIndex, cheat);
      if (result === 'yumi_cheated') {
        worldStore.recordPhysicalEvent('[Mi tried to sneakily cheat at the 3-cup shell game]');
        speakCarouselPropReaction('shell_cups', 'surprised', { durationMs: 4200 });
      } else if (result === 'won') {
        worldStore.recordPhysicalEvent('[user guessed the right cup in the 3-cup shell game]');
        // Exact Short "Cheater" celebration: BOTH hands raised high beside her plum hat (`^ ^` + `u`)!
        carouselStore.triggerYumiCheering(2600);
        speakCarouselPropReaction('shell_cups', 'happy', { durationMs: 3800, forceHearts: true });
      } else {
        worldStore.recordPhysicalEvent('[user picked an empty cup in the 3-cup shell game]');
        speakCarouselPropReaction('shell_cups', 'smug', { durationMs: 3500 });
      }
    }
  };

  return (
    <group name="carousel_cups_ball_blocks">
      {/* Ep 10 / Short "Cheater" 3 Hollow Inverted Halftone Cups */}
      <group position={CAROUSEL_ANCHORS.shellCups} rotation={[0, -0.35, 0]}>
        {[0, 1, 2].map((idx) => (
          <group key={`cupwrap_${idx}`}>
            <mesh
              ref={(el) => {
                cupShadowRefs.current[idx] = el;
              }}
              position={[CUP_OFFSETS[idx], 0.016, 0]}
              rotation={[-Math.PI / 2, 0, 0]}
              raycast={NOOP_RAYCAST}
              renderOrder={2}
            >
              <circleGeometry args={[0.31, 18]} />
              <meshBasicMaterial map={shadowTex} transparent opacity={0.34} depthWrite={false} polygonOffset polygonOffsetFactor={-3} polygonOffsetUnits={-3} />
            </mesh>
            {/* White Curved Ink Motion-Arc Slash Trail (`step_764_shot_3`) */}
            <sprite
              ref={(el) => {
                cupArcRefs.current[idx] = el;
              }}
              position={[CUP_OFFSETS[idx], 0.4, 0.08]}
              visible={false}
              raycast={NOOP_RAYCAST}
            >
              <spriteMaterial
                map={cupArcTex}
                transparent
                opacity={0.9}
                depthWrite={false}
                toneMapped={false}
              />
            </sprite>
            <group
              ref={(el) => {
                cupRefs.current[idx] = el;
              }}
              position={[CUP_OFFSETS[idx], 0, 0]}
              onPointerOver={(e) => {
                e.stopPropagation();
                setHover(
                  true,
                  shellGame.phase === 'picking'
                    ? 'shell cup · tap to pick!'
                    : 'shell game cups · tap to shuffle',
                );
              }}
              onPointerOut={() => setHover(false)}
              onClick={(e) => handleCupTap(idx, e)}
            >
              {/* Open-ended halftone cup walls */}
              <mesh position={[0, 0.22, 0]} material={cupMat} castShadow receiveShadow>
                <cylinderGeometry args={[0.165, 0.245, 0.44, 18, 1, true]} />
              </mesh>
              {/* Crisp hollow white inner cavity visible when flipped upright (`step_764_shot_2`) */}
              <mesh position={[0, 0.22, 0]} material={cupInnerMat}>
                <cylinderGeometry args={[0.158, 0.236, 0.435, 18, 1, true]} />
              </mesh>
              {/* Closed top base of inverted cup */}
              <mesh position={[0, 0.44, 0]} rotation={[-Math.PI / 2, 0, 0]} material={cupMat} castShadow>
                <circleGeometry args={[0.165, 18]} />
              </mesh>
              {/* Dark inner base shadow inside hollow cup */}
              <mesh position={[0, 0.434, 0]} rotation={[Math.PI / 2, 0, 0]} material={cupInnerMat}>
                <circleGeometry args={[0.158, 18]} />
              </mesh>
              {/* Bold dark ink circular rim ring around open mouth (`step_764_shot_2`) */}
              <mesh position={[0, 0.008, 0]} rotation={[Math.PI / 2, 0, 0]} material={cupRimMat}>
                <torusGeometry args={[0.242, 0.014, 6, 20]} />
              </mesh>
              {/* Inverted-hull outer outline */}
              <mesh position={[0, 0.22, 0]} scale={[1.075, 1.045, 1.075]} material={outlineMat}>
                <cylinderGeometry args={[0.165, 0.245, 0.44, 18]} />
              </mesh>
            </group>
          </group>
        ))}

        {/* Small white ball hidden beneath one cup */}
        <mesh ref={hiddenBallRef} position={[0, 0.095, 0]} visible={false} material={ballMat}>
          <sphereGeometry args={[0.095, 12, 10]} />
        </mesh>
      </group>

      {/* Ep 1 Iconic Halftone White Ball ("it is the ball.") — Tap to Roll, Drag to Lift & Toss! */}
      <group
        ref={ballRootRef}
        position={[CAROUSEL_ANCHORS.ball[0], 0, CAROUSEL_ANCHORS.ball[2]]}
        onPointerOver={(e) => {
          e.stopPropagation();
          setHover(true, 'the ball · tap to roll · drag to lift & toss');
        }}
        onPointerOut={() => setHover(false)}
        onPointerDown={(e) => {
          if (worldStore.getState().drawMode) return;
          e.stopPropagation();
          soundEngine.unlock();
          const ds = dragStateRef.current;
          ds.kind = 'ball';
          ds.blockIdx = -1;
          ds.pointerId = e.pointerId;
          ds.downClientX = e.clientX;
          ds.downClientY = e.clientY;
          ds.moved = false;
          ds.prevWorldX = ballPosRef.current.x;
          ds.prevWorldZ = ballPosRef.current.z;
          ds.velX = 0;
          ds.velZ = 0;
          ds.lastMoveMs = performance.now();
          carouselLiveRef.userDraggingProp = true;
        }}
        onClick={(e) => {
          if (worldStore.getState().drawMode || e.delta > 8) return;
          e.stopPropagation();
          soundEngine.unlock();
          soundEngine.playBallKick();
          if (carouselLiveRef.carriedObject === 'ball') {
            const ang = worldStore.anim.facingAngle;
            carouselStore.dropOrThrowCarriedObject('throw', Math.sin(ang), Math.cos(ang), 5.2);
            speakCarouselPropReaction('ball', 'happy', { durationMs: 3200 });
            return;
          }
          const ang = Math.atan2(
            ballPosRef.current.z - worldStore.anim.position[2],
            ballPosRef.current.x - worldStore.anim.position[0],
          ) + (Math.random() - 0.5) * 0.7;
          ballVelRef.current.set(Math.cos(ang) * 4.4, 3.4, Math.sin(ang) * 4.4);
          miWorldContinuity.recordBallMoved('user');
          carouselLiveRef.pendingBallCatchAt = performance.now() + 580;
          carouselLiveRef.pendingBallPasserPos[0] = userAvatarState.active ? userAvatarState.x : camera.position.x;
          carouselLiveRef.pendingBallPasserPos[1] = 0;
          carouselLiveRef.pendingBallPasserPos[2] = userAvatarState.active ? userAvatarState.z : camera.position.z;
          worldStore.anim.lookTarget = [ballPosRef.current.x, 0.28, ballPosRef.current.z];
          worldStore.recordPhysicalEvent('[user kicked the white halftone ball across the disc]');
          speakCarouselPropReaction('ball', 'happy', { durationMs: 3400 });
        }}
      >
        <mesh
          ref={ballShadowRef}
          position={[0, 0.016, 0]}
          rotation={[-Math.PI / 2, 0, 0]}
          raycast={NOOP_RAYCAST}
          renderOrder={2}
        >
          <circleGeometry args={[0.34, 18]} />
          <meshBasicMaterial map={shadowTex} transparent opacity={0.36} depthWrite={false} polygonOffset polygonOffsetFactor={-3} polygonOffsetUnits={-3} />
        </mesh>
        <group ref={ballMeshRef} position={[0, 0.25, 0]}>
          <mesh material={ballMat} castShadow receiveShadow>
            <sphereGeometry args={[0.25, 20, 18]} />
          </mesh>
          <mesh scale={1.065} material={outlineMat}>
            <sphereGeometry args={[0.25, 20, 18]} />
          </mesh>
        </group>
      </group>

      {/* Ep 3 / Ep 8 / Short "Blocks are mean." Interactive World-Space Liftable, Throwable & Bonkable Halftone Cubes */}
      <group name="carousel_world_blocks">
        {BLOCK_REST_POS.map((pos, idx) => (
          <group key={`cblk_wrap_${idx}`}>
            <mesh
              ref={(el) => {
                blockShadowRefs.current[idx] = el;
              }}
              position={[CAROUSEL_ANCHORS.blocks[0] + pos[0], 0.016, CAROUSEL_ANCHORS.blocks[2] + pos[2]]}
              rotation={[-Math.PI / 2, 0, 0]}
              raycast={NOOP_RAYCAST}
              renderOrder={2}
            >
              <circleGeometry args={[0.29, 16]} />
              <meshBasicMaterial map={shadowTex} transparent opacity={0.34} depthWrite={false} polygonOffset polygonOffsetFactor={-3} polygonOffsetUnits={-3} />
            </mesh>
            <group
              ref={(el) => {
                blockRefs.current[idx] = el;
              }}
              position={[CAROUSEL_ANCHORS.blocks[0] + pos[0], pos[1], CAROUSEL_ANCHORS.blocks[2] + pos[2]]}
              rotation={[0, BLOCK_REST_YAW[idx], 0]}
              onPointerOver={(e) => {
                e.stopPropagation();
                setHover(
                  true,
                  blocksScatteredRef.current
                    ? 'halftone block · tap to stack · drag to lift & drop'
                    : 'halftone block · tap to topple · drag to lift & drop',
                );
              }}
              onPointerOut={() => setHover(false)}
              onPointerDown={(e) => {
                if (worldStore.getState().drawMode) return;
                e.stopPropagation();
                soundEngine.unlock();
                const b = blockBodiesRef.current[idx];
                const ds = dragStateRef.current;
                ds.kind = 'block';
                ds.blockIdx = idx;
                ds.pointerId = e.pointerId;
                ds.downClientX = e.clientX;
                ds.downClientY = e.clientY;
                ds.moved = false;
                ds.prevWorldX = b.px;
                ds.prevWorldZ = b.pz;
                ds.velX = 0;
                ds.velZ = 0;
                ds.lastMoveMs = performance.now();
                carouselLiveRef.userDraggingProp = true;
              }}
              onClick={(e) => {
                if (worldStore.getState().drawMode || e.delta > 8) return;
                e.stopPropagation();
                soundEngine.unlock();
                soundEngine.playBlockThud();
                const b = blockBodiesRef.current[idx];
                worldStore.anim.lookTarget = [b.px, Math.max(0.35, b.py), b.pz];
                if (carouselLiveRef.carriedObject === 'block' && carouselLiveRef.carriedBlockIndex === idx) {
                  const ang = worldStore.anim.facingAngle;
                  carouselStore.dropOrThrowCarriedObject('throw', Math.sin(ang), Math.cos(ang), 4.4);
                  speakCarouselPropReaction('blocks', 'smug', { durationMs: 3200 });
                  return;
                }
                if (!blocksScatteredRef.current) {
                  triggerToppleBlocks();
                  worldStore.recordPhysicalEvent('[user knocked over the stack of halftone blocks]');
                  worldStore.commandWalkTo(
                    CAROUSEL_ANCHORS.blocks[0] - 0.85,
                    CAROUSEL_ANCHORS.blocks[2] + 0.45,
                    false,
                  );
                  speakCarouselPropReaction('blocks', 'annoyed', { durationMs: 4000 });
                } else {
                  blocksRestackingRef.current = true;
                  worldStore.recordPhysicalEvent('[user stacked the halftone blocks back up]');
                  speakCarouselPropReaction('blocks', 'happy', { durationMs: 3400 });
                }
              }}
            >
              <mesh geometry={blockGeo} material={blockMat} castShadow receiveShadow />
              <mesh geometry={blockGeo} material={outlineMat} scale={[1.07, 1.07, 1.07]} />
              <lineSegments geometry={blockEdgesGeo} material={edgeMat} />
            </group>
          </group>
        ))}
      </group>
    </group>
  );
}

// Unused helper export reference guard
void _upAxis;

// ============================================================================
// 8b. Project Carousel 3D Paper Butterflies with Real Hat & Hand Perching (v5)
// ============================================================================

interface CarouselButterflyState {
  phase: number;
  orbitR: number;
  centerX: number;
  centerZ: number;
  baseY: number;
  speed: number;
  x: number;
  y: number;
  z: number;
  mode: 'roam' | 'approaching' | 'perched' | 'departing';
  perchSlot: 'hat' | 'hand';
  modeTimer: number;
}

const BUTTERFLY_WING_COLORS = ['#8ec6e8', '#f2cf78', '#f2a8be'] as const;

function CarouselPaperButterflies() {
  const { season, twilightMode, era } = useCarouselStore();
  const groupRefs = useRef<Array<THREE.Group | null>>([null, null, null]);
  const leftWingRefs = useRef<Array<THREE.Mesh | null>>([null, null, null]);
  const rightWingRefs = useRef<Array<THREE.Mesh | null>>([null, null, null]);
  const perchCooldownRef = useRef(12);

  const statesRef = useRef<CarouselButterflyState[]>([
    {
      phase: 0.4,
      orbitR: 1.55,
      centerX: CAROUSEL_ANCHORS.garden[0] + 0.9,
      centerZ: CAROUSEL_ANCHORS.garden[2] - 0.3,
      baseY: 1.18,
      speed: 0.72,
      x: -2.2,
      y: 1.2,
      z: 1.1,
      mode: 'roam',
      perchSlot: 'hand',
      modeTimer: 0,
    },
    {
      phase: 2.3,
      orbitR: 2.15,
      centerX: 0.2,
      centerZ: 0.4,
      baseY: 1.48,
      speed: 0.58,
      x: 1.2,
      y: 1.5,
      z: -0.6,
      mode: 'roam',
      perchSlot: 'hat',
      modeTimer: 0,
    },
    {
      phase: 4.1,
      orbitR: 1.8,
      centerX: -0.8,
      centerZ: -1.4,
      baseY: 1.32,
      speed: 0.66,
      x: -1.4,
      y: 1.3,
      z: -1.8,
      mode: 'roam',
      perchSlot: 'hand',
      modeTimer: 0,
    },
  ]);

  const { wingGeo, bodyGeo, wingMats, inkMat } = useMemo(() => {
    const shape = new THREE.Shape();
    shape.moveTo(0, 0);
    shape.bezierCurveTo(0.06, 0.08, 0.13, 0.06, 0.11, 0.005);
    shape.bezierCurveTo(0.12, -0.05, 0.05, -0.08, 0, -0.015);
    shape.closePath();
    const wGeo = new THREE.ShapeGeometry(shape, 8);
    const bGeo = new THREE.CapsuleGeometry(0.009, 0.055, 4, 6);
    const mats = BUTTERFLY_WING_COLORS.map(
      (hex) =>
        new THREE.MeshBasicMaterial({
          color: hex,
          side: THREE.DoubleSide,
          toneMapped: false,
        }),
    );
    const iMat = new THREE.MeshBasicMaterial({ color: CAROUSEL_INK, toneMapped: false });
    return { wingGeo: wGeo, bodyGeo: bGeo, wingMats: mats, inkMat: iMat };
  }, []);

  useEffect(() => {
    return () => {
      wingGeo.dispose();
      bodyGeo.dispose();
      wingMats.forEach((m) => m.dispose());
      inkMat.dispose();
      if (worldStore.anim.butterflyPerchOnMi !== 'none') {
        worldStore.anim.butterflyPerchOnMi = 'none';
      }
      worldStore.anim.butterflyFocusPos = null;
    };
  }, [wingGeo, bodyGeo, wingMats, inkMat]);

  const activeCount =
    era === 'white_void'
      ? 0
      : twilightMode || era === 'twilight'
        ? 1
        : season === 'winter'
          ? 1
          : season === 'autumn'
            ? 2
            : 3;

  useFrame(({ clock }, rawDelta) => {
    const dt = Math.min(rawDelta, 0.06);
    const t = clock.getElapsedTime();
    const anim = worldStore.anim;
    const states = statesRef.current;

    const miCalmStanding =
      !anim.isMoving &&
      !anim.isDrawing &&
      !anim.isNapping &&
      Math.hypot(anim.velocity[0], anim.velocity[1]) < 0.08;

    let anyPerchedSlot: 'none' | 'hat' | 'hand' = 'none';
    let focusX = 0;
    let focusY = 0;
    let focusZ = 0;
    let hasFocus = false;

    const anyPerchingNow = states.some((s) => s.mode !== 'roam');
    if (!anyPerchingNow && activeCount > 0 && miCalmStanding) {
      perchCooldownRef.current -= dt;
      if (perchCooldownRef.current <= 0) {
        perchCooldownRef.current = 18 + Math.random() * 14;
        const chosen = states[0];
        chosen.mode = 'approaching';
        chosen.perchSlot = carouselLiveRef.yumiWearHat && Math.random() < 0.5 ? 'hat' : 'hand';
        chosen.modeTimer = 0;
      }
    }

    for (let i = 0; i < 3; i++) {
      const grp = groupRefs.current[i];
      if (!grp) continue;
      if (i >= activeCount) {
        grp.visible = false;
        states[i].mode = 'roam';
        continue;
      }
      grp.visible = true;
      const st = states[i];

      let targetX: number;
      let targetY: number;
      let targetZ: number;
      let flapRate = 13.5 + i * 1.4;
      let flapAmp = 0.78;

      if (st.mode === 'approaching') {
        if (!miCalmStanding) {
          st.mode = 'departing';
          st.modeTimer = 0;
        }
        const anchor = st.perchSlot === 'hat' ? anim.hatPerchWorldPos : anim.handPerchWorldPos;
        targetX = anchor[0];
        targetY = anchor[1] + 0.04;
        targetZ = anchor[2];
        const ease = 1 - Math.exp(-3.4 * dt);
        st.x += (targetX - st.x) * ease;
        st.y += (targetY - st.y) * ease;
        st.z += (targetZ - st.z) * ease;
        if (Math.hypot(targetX - st.x, targetY - st.y, targetZ - st.z) < 0.08) {
          st.mode = 'perched';
          st.modeTimer = 5.5 + Math.random() * 3.0;
          worldStore.triggerTimedReaction('curious_headtilt', 4200, 'sparkle');
        }
        focusX = st.x;
        focusY = st.y;
        focusZ = st.z;
        hasFocus = true;
      } else if (st.mode === 'perched') {
        const anchor = st.perchSlot === 'hat' ? anim.hatPerchWorldPos : anim.handPerchWorldPos;
        st.x = anchor[0];
        st.y = anchor[1] + 0.035;
        st.z = anchor[2];
        flapRate = 3.2;
        flapAmp = 0.34;
        anyPerchedSlot = st.perchSlot;
        focusX = st.x;
        focusY = st.y;
        focusZ = st.z;
        hasFocus = true;
        st.modeTimer -= dt;
        if (!miCalmStanding || st.modeTimer <= 0) {
          st.mode = 'departing';
          st.modeTimer = 1.2;
        }
      } else if (st.mode === 'departing') {
        st.modeTimer -= dt;
        st.y += dt * 0.95;
        st.x += Math.cos(t * 2.1 + st.phase) * dt * 0.85;
        st.z += Math.sin(t * 2.1 + st.phase) * dt * 0.85;
        flapRate = 17.5;
        flapAmp = 0.88;
        if (st.modeTimer <= 0) {
          st.mode = 'roam';
        }
      } else {
        st.phase += dt * st.speed;
        targetX = st.centerX + Math.sin(st.phase) * st.orbitR;
        targetZ = st.centerZ + Math.sin(st.phase * 2.0) * (st.orbitR * 0.58);
        targetY = st.baseY + Math.sin(st.phase * 2.7 + i) * 0.28;
        const ease = 1 - Math.exp(-4.2 * dt);
        const prevX = st.x;
        const prevZ = st.z;
        st.x += (targetX - st.x) * ease;
        st.y += (targetY - st.y) * ease;
        st.z += (targetZ - st.z) * ease;
        const vx = st.x - prevX;
        const vz = st.z - prevZ;
        if (vx * vx + vz * vz > 1e-6) {
          grp.rotation.y = Math.atan2(vx, vz);
        }
      }

      grp.position.set(st.x, st.y, st.z);
      const flap = Math.sin(t * flapRate + i * 1.9) * flapAmp;
      const lw = leftWingRefs.current[i];
      const rw = rightWingRefs.current[i];
      if (lw) lw.rotation.y = -0.35 - flap;
      if (rw) rw.rotation.y = 0.35 + flap;
    }

    anim.butterflyPerchOnMi = anyPerchedSlot;
    if (hasFocus) {
      if (!anim.butterflyFocusPos) {
        anim.butterflyFocusPos = [focusX, focusY, focusZ];
      } else {
        anim.butterflyFocusPos[0] = focusX;
        anim.butterflyFocusPos[1] = focusY;
        anim.butterflyFocusPos[2] = focusZ;
      }
    } else if (anim.butterflyFocusPos) {
      anim.butterflyFocusPos = null;
    }
  });

  if (activeCount === 0) return null;

  return (
    <group name="carousel_paper_butterflies">
      {[0, 1, 2].map((idx) => (
        <group
          key={`cbutt_${idx}`}
          ref={(el) => {
            groupRefs.current[idx] = el;
          }}
          onClick={(e) => {
            if (worldStore.getState().drawMode || e.delta > 6) return;
            e.stopPropagation();
            soundEngine.unlock();
            soundEngine.playGiggleBoop();
            const st = statesRef.current[idx];
            st.mode = 'departing';
            st.modeTimer = 1.25;
            worldStore.triggerTimedReaction('giggling_squint', 2600, 'sparkle');
          }}
        >
          <mesh geometry={bodyGeo} material={inkMat} rotation={[Math.PI * 0.42, 0, 0]} />
          <mesh
            ref={(el) => {
              rightWingRefs.current[idx] = el;
            }}
            geometry={wingGeo}
            material={wingMats[idx]}
          />
          <mesh
            ref={(el) => {
              leftWingRefs.current[idx] = el;
            }}
            geometry={wingGeo}
            material={wingMats[idx]}
            scale={[-1, 1, 1]}
          />
        </group>
      ))}
    </group>
  );
}

// ============================================================================
// 9. Master Canonical Project Carousel World Props Group
//    (Ko-fi stone & flower names completely removed!)
// ============================================================================

export function CarouselCanonicalProps() {
  const era = useCarouselStore().era;
  if (era === 'white_void') return null;

  return (
    <group name="project_carousel_canonical_props">
      <CarouselGazeboBenchAndMusicBox />
      <CarouselCrayonGarden />
      <CarouselEaselAndTicTacToe />
      <CarouselHalftonePineTree />
      <CarouselStandingMirror />
      <CarouselAmberLantern />
      <CarouselMailbox />
      <CarouselShellCupsBallAndBlocks />
      <CarouselPaperButterflies />
    </group>
  );
}

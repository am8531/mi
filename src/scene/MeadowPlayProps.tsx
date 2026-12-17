import { useEffect, useMemo, useRef } from 'react';
import { useFrame, type ThreeEvent } from '@react-three/fiber';
import * as THREE from 'three';
import { worldStore } from '../store/worldStore';
import { BUILT_IN_PROP_MAP, worldEditStore } from '../store/worldEditStore';
import { soundEngine } from '../audio/soundEngine';
import {
  getInkOutlineMaterial,
  getSoftContactShadowTexture,
  getToonGradientMap,
} from './StudioMaterials';

const ESPRESSO_INK = '#1E2442';

/**
 * Zero-GC imperative interaction bus shared between Mi's autonomous scheduler
 * and the 5 new sketchbook meadow play props (read at 60 FPS inside `useFrame`).
 */
export const meadowPropInteractions = {
  // 5 vertical chimes bars (0..4): sway impulse & glow pulse [0..1]
  chimeStrikeImpulse: [0, 0, 0, 0, 0] as number[],
  chimeGlow: [0, 0, 0, 0, 0] as number[],

  // 3 spinning paper pinwheels: spin speed boost [0..18] & stem wobble
  pinwheelBoost: [0, 0, 0] as number[],
  pinwheelWobble: [0, 0, 0] as number[],

  // Stargazing telescope peering flag & gentle sky-scan offset
  telescopePeeringUntil: 0,

  // Toy blocks cluster imperative mode sequence
  blocksSeq: 0,
  blocksMode: 'stack' as 'stack' | 'wobble' | 'topple' | 'tidy',

  strikeChimeBar(barIndex: number, playSound = true): void {
    const idx = ((Math.round(barIndex) % 5) + 5) % 5;
    this.chimeStrikeImpulse[idx] = 1.0;
    this.chimeGlow[idx] = 1.0;
    if (playSound) {
      soundEngine.playMeadowChimeNote(idx);
    }
  },

  spinPinwheels(boost = 11.5): void {
    for (let i = 0; i < 3; i++) {
      this.pinwheelBoost[i] = Math.max(this.pinwheelBoost[i], boost * (0.85 + i * 0.14));
      this.pinwheelWobble[i] = 1.0;
    }
  },

  setTelescopePeering(durationMs = 5500): void {
    const nowPerf = typeof performance !== 'undefined' ? performance.now() : Date.now();
    this.telescopePeeringUntil = Math.max(this.telescopePeeringUntil, nowPerf + durationMs);
  },

  nudgeToyBlocks(mode: 'stack' | 'wobble' | 'topple' | 'tidy'): void {
    this.blocksMode = mode;
    this.blocksSeq += 1;
    soundEngine.playBlockTopple(mode === 'topple' ? 3 : 2);
  },
};

function setHoverCursor(active: boolean, label?: string): void {
  if (typeof document === 'undefined') return;
  document.body.style.cursor = active ? 'pointer' : 'auto';
  worldStore.setHoveredLabel(active ? (label ?? null) : null);
}

/**
 * 1. Meadow Chime / Ink Xylophone Stand (`chimes`)
 * Wooden A-frame holding 5 pastel-tinted vertical chimes that sway, softly glow,
 * and play gentle Web Audio pentatonic music-box / kalimba notes when struck.
 */
const CHIME_COLORS = ['#e7a49c', '#ebd08a', '#9fc1a4', '#98b7d9', '#bea7d6'] as const;
const CHIME_LENGTHS = [0.64, 0.58, 0.52, 0.46, 0.4] as const;
const CHIME_X = [-0.36, -0.18, 0, 0.18, 0.36] as const;

export function MeadowChimesStand() {
  const def = BUILT_IN_PROP_MAP.chimes.defaultTransform;
  const barGroupRefs = useRef<(THREE.Group | null)[]>([null, null, null, null, null]);
  const barMatRefs = useRef<(THREE.MeshToonMaterial | null)[]>([null, null, null, null, null]);
  const barPhaseRef = useRef<number[]>([0, 0, 0, 0, 0]);
  const barAmpRef = useRef<number[]>([0, 0, 0, 0, 0]);
  const nextTapIdxRef = useRef(0);

  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  useFrame((state, rawDelta) => {
    const dt = Math.min(rawDelta, 0.05);
    const t = state.clock.elapsedTime;

    for (let i = 0; i < 5; i++) {
      if (meadowPropInteractions.chimeStrikeImpulse[i] > 0.01) {
        barAmpRef.current[i] = Math.min(
          0.42,
          barAmpRef.current[i] + meadowPropInteractions.chimeStrikeImpulse[i] * 0.32,
        );
        barPhaseRef.current[i] = 0;
        meadowPropInteractions.chimeStrikeImpulse[i] = 0;
      }

      if (barAmpRef.current[i] > 0.002) {
        barPhaseRef.current[i] += dt * (11.5 + i * 1.1);
        barAmpRef.current[i] *= Math.exp(-dt * 2.4);
      } else {
        barAmpRef.current[i] = 0;
      }

      if (meadowPropInteractions.chimeGlow[i] > 0.004) {
        meadowPropInteractions.chimeGlow[i] = Math.max(
          0,
          meadowPropInteractions.chimeGlow[i] - dt * 1.5,
        );
      }

      const grp = barGroupRefs.current[i];
      if (grp) {
        const breeze = Math.sin(t * 1.3 + i * 0.9) * 0.025;
        const swing = Math.sin(barPhaseRef.current[i]) * barAmpRef.current[i];
        grp.rotation.x = swing;
        grp.rotation.z = breeze + swing * 0.22;
      }

      const mat = barMatRefs.current[i];
      if (mat) {
        mat.emissiveIntensity = meadowPropInteractions.chimeGlow[i] * 0.65;
      }
    }
  });

  const handleBarTap = (idx: number, e: ThreeEvent<MouseEvent>) => {
    if (worldEditStore.isEditMode()) return;
    if (worldStore.getState().drawMode || e.delta > 6) return;
    e.stopPropagation();
    meadowPropInteractions.strikeChimeBar(idx, true);
    worldStore.onUserInterrupt?.('prop_tap');
    worldStore.focusLandmark('chimes', { inspected: true });
    worldStore.recordPhysicalEvent('[user tapped the meadow chimes]');
  };

  const handleFrameTap = (e: ThreeEvent<MouseEvent>) => {
    if (worldEditStore.isEditMode()) return;
    if (worldStore.getState().drawMode || e.delta > 6) return;
    e.stopPropagation();
    const idx = nextTapIdxRef.current % 5;
    nextTapIdxRef.current += 1;
    meadowPropInteractions.strikeChimeBar(idx, true);
    worldStore.onUserInterrupt?.('prop_tap');
    worldStore.focusLandmark('chimes', { inspected: true });
  };

  return (
    <group
      position={[def.x, def.y, def.z]}
      rotation={[0, def.rotY, 0]}
      onClick={handleFrameTap}
      onPointerOver={(e) => {
        if (worldStore.getState().drawMode) return;
        e.stopPropagation();
        setHoverCursor(true, 'Meadow Chimes · tap to play');
      }}
      onPointerOut={() => setHoverCursor(false)}
    >
      {/* Contact shadow */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.012, 0]}>
        <planeGeometry args={[1.45, 0.78]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.34} depthWrite={false} />
      </mesh>

      {/* Wooden A-frame left & right legs */}
      {[-0.56, 0.56].map((lx, sideIdx) => (
        <group key={sideIdx} position={[lx, 0, 0]}>
          <mesh position={[0, 0.6, 0.14]} rotation={[-0.2, 0, 0]} castShadow>
            <boxGeometry args={[0.07, 1.24, 0.065]} />
            <meshToonMaterial color="#d9c6a5" gradientMap={toonGrad} />
          </mesh>
          <mesh position={[0, 0.6, 0.14]} rotation={[-0.2, 0, 0]} scale={[1.18, 1.02, 1.2]} material={outlineMat}>
            <boxGeometry args={[0.07, 1.24, 0.065]} />
          </mesh>
          <mesh position={[0, 0.6, -0.14]} rotation={[0.2, 0, 0]} castShadow>
            <boxGeometry args={[0.07, 1.24, 0.065]} />
            <meshToonMaterial color="#d9c6a5" gradientMap={toonGrad} />
          </mesh>
          <mesh position={[0, 0.6, -0.14]} rotation={[0.2, 0, 0]} scale={[1.18, 1.02, 1.2]} material={outlineMat}>
            <boxGeometry args={[0.07, 1.24, 0.065]} />
          </mesh>
        </group>
      ))}

      {/* Top crossbar */}
      <mesh position={[0, 1.22, 0]} castShadow>
        <boxGeometry args={[1.34, 0.085, 0.095]} />
        <meshToonMaterial color="#cbb38e" gradientMap={toonGrad} />
      </mesh>
      <mesh position={[0, 1.22, 0]} scale={[1.02, 1.2, 1.22]} material={outlineMat}>
        <boxGeometry args={[1.34, 0.085, 0.095]} />
      </mesh>

      {/* 5 pastel hanging chime bars */}
      {CHIME_X.map((cx, i) => {
        const len = CHIME_LENGTHS[i];
        const col = CHIME_COLORS[i];
        return (
          <group
            key={i}
            ref={(el) => {
              barGroupRefs.current[i] = el;
            }}
            position={[cx, 1.18, 0]}
            onClick={(e) => handleBarTap(i, e)}
          >
            {/* Hanging thread */}
            <mesh position={[0, -0.07, 0]}>
              <cylinderGeometry args={[0.008, 0.008, 0.14, 6]} />
              <meshBasicMaterial color={ESPRESSO_INK} />
            </mesh>
            {/* Pastel chime bar */}
            <mesh position={[0, -0.14 - len * 0.5, 0]} castShadow>
              <cylinderGeometry args={[0.042, 0.042, len, 10]} />
              <meshToonMaterial
                ref={(m) => {
                  barMatRefs.current[i] = m;
                }}
                color={col}
                emissive={col}
                emissiveIntensity={0}
                gradientMap={toonGrad}
              />
            </mesh>
            <mesh
              position={[0, -0.14 - len * 0.5, 0]}
              scale={[1.18, 1.03, 1.18]}
              material={outlineMat}
            >
              <cylinderGeometry args={[0.042, 0.042, len, 10]} />
            </mesh>
          </group>
        );
      })}
    </group>
  );
}

/**
 * 2. Spinning Paper Pinwheel Patch (`pinwheel`)
 * Cluster of 3 hand-drawn pastel paper pinwheels on thin stems that spin softly
 * in the breeze and burst into rapid spinning + wobble when Mi or the user nudges them.
 */
const PINWHEEL_SPECS = [
  { x: 0, z: 0, h: 0.92, scale: 1.05, colors: ['#e99da7', '#f7f4ec', '#8eb6dc', '#f0cf85'] },
  { x: -0.34, z: 0.18, h: 0.72, scale: 0.85, colors: ['#9ec4a3', '#f7f4ec', '#e99da7', '#c5b0de'] },
  { x: 0.32, z: -0.14, h: 0.8, scale: 0.92, colors: ['#8eb6dc', '#f7f4ec', '#f0cf85', '#9ec4a3'] },
] as const;

export function PaperPinwheelPatch() {
  const def = BUILT_IN_PROP_MAP.pinwheel.defaultTransform;
  const wheelRefs = useRef<(THREE.Group | null)[]>([null, null, null]);
  const stemRefs = useRef<(THREE.Group | null)[]>([null, null, null]);

  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  useFrame((state, rawDelta) => {
    const dt = Math.min(rawDelta, 0.05);
    const t = state.clock.elapsedTime;

    for (let i = 0; i < 3; i++) {
      const boost = meadowPropInteractions.pinwheelBoost[i];
      const baseSpeed = 1.25 + i * 0.28 + Math.sin(t * 0.65 + i) * 0.35;
      const wheel = wheelRefs.current[i];
      if (wheel) {
        wheel.rotation.z -= (baseSpeed + boost) * dt;
      }
      if (boost > 0.01) {
        meadowPropInteractions.pinwheelBoost[i] = Math.max(0, boost * Math.exp(-dt * 1.15));
      }

      const wob = meadowPropInteractions.pinwheelWobble[i];
      const stem = stemRefs.current[i];
      if (stem) {
        const idleSway = Math.sin(t * 1.6 + i * 1.8) * 0.04;
        const burstWobble = Math.sin(t * 18 + i) * wob * 0.16;
        stem.rotation.z = idleSway + burstWobble;
        stem.rotation.x = Math.cos(t * 1.2 + i) * 0.03 + Math.cos(t * 15 + i) * wob * 0.09;
      }
      if (wob > 0.005) {
        meadowPropInteractions.pinwheelWobble[i] = Math.max(0, wob - dt * 1.35);
      }
    }
  });

  const handleClick = (e: ThreeEvent<MouseEvent>) => {
    if (worldEditStore.isEditMode()) return;
    if (worldStore.getState().drawMode || e.delta > 6) return;
    e.stopPropagation();
    meadowPropInteractions.spinPinwheels(14.0);
    soundEngine.playWindChimes();
    worldStore.onUserInterrupt?.('prop_tap');
    worldStore.focusLandmark('pinwheel', { inspected: true });
    worldStore.recordPhysicalEvent('[user spun the paper pinwheels]');
  };

  return (
    <group
      position={[def.x, def.y, def.z]}
      rotation={[0, def.rotY, 0]}
      onClick={handleClick}
      onPointerOver={(e) => {
        if (worldStore.getState().drawMode) return;
        e.stopPropagation();
        setHoverCursor(true, 'Paper Pinwheels · tap to spin');
      }}
      onPointerOut={() => setHoverCursor(false)}
    >
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.012, 0]}>
        <circleGeometry args={[0.68, 20]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.34} depthWrite={false} />
      </mesh>

      {/* Small mossy grass mound base */}
      <mesh position={[0, 0.055, 0]} scale={[1.2, 0.35, 1.05]} castShadow>
        <sphereGeometry args={[0.42, 14, 10]} />
        <meshToonMaterial color="#c9d7bd" gradientMap={toonGrad} />
      </mesh>
      <mesh position={[0, 0.055, 0]} scale={[1.25, 0.39, 1.1]} material={outlineMat}>
        <sphereGeometry args={[0.42, 14, 10]} />
      </mesh>

      {PINWHEEL_SPECS.map((pw, idx) => (
        <group
          key={idx}
          ref={(el) => {
            stemRefs.current[idx] = el;
          }}
          position={[pw.x, 0.06, pw.z]}
        >
          {/* Thin ink wooden stem */}
          <mesh position={[0, pw.h * 0.5, 0]} castShadow>
            <cylinderGeometry args={[0.018, 0.022, pw.h, 8]} />
            <meshToonMaterial color="#d9c6a5" gradientMap={toonGrad} />
          </mesh>
          <mesh position={[0, pw.h * 0.5, 0]} scale={[1.38, 1.01, 1.38]} material={outlineMat}>
            <cylinderGeometry args={[0.018, 0.022, pw.h, 8]} />
          </mesh>

          {/* Spinning 4-blade paper wheel */}
          <group
            ref={(el) => {
              wheelRefs.current[idx] = el;
            }}
            position={[0, pw.h, 0.04]}
            scale={pw.scale}
          >
            {[0, 1, 2, 3].map((blade) => {
              const ang = (blade * Math.PI) / 2;
              return (
                <group key={blade} rotation={[0, 0, ang]}>
                  <mesh position={[0.11, 0.06, 0]} rotation={[0.18, 0.25, -0.32]} castShadow>
                    <boxGeometry args={[0.21, 0.12, 0.014]} />
                    <meshToonMaterial color={pw.colors[blade]} gradientMap={toonGrad} />
                  </mesh>
                  <mesh
                    position={[0.11, 0.06, 0]}
                    rotation={[0.18, 0.25, -0.32]}
                    scale={[1.08, 1.15, 1.8]}
                    material={outlineMat}
                  >
                    <boxGeometry args={[0.21, 0.12, 0.014]} />
                  </mesh>
                </group>
              );
            })}
            {/* Center pin */}
            <mesh position={[0, 0, 0.022]}>
              <sphereGeometry args={[0.036, 10, 8]} />
              <meshBasicMaterial color={ESPRESSO_INK} />
            </mesh>
          </group>
        </group>
      ))}
    </group>
  );
}

/**
 * 3. Stargazing Brass/Ink Telescope (`telescope`)
 * Low-poly sketchbook tripod spyglass tilted skyward so Mi can walk behind the
 * eyepiece and peer up at clouds, sun, or stars.
 */
export function StargazingTelescope() {
  const def = BUILT_IN_PROP_MAP.telescope.defaultTransform;
  const barrelPivotRef = useRef<THREE.Group>(null);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  useFrame((state) => {
    const barrel = barrelPivotRef.current;
    if (!barrel) return;
    const t = state.clock.elapsedTime;
    const nowPerf = performance.now();
    const isPeering = nowPerf < meadowPropInteractions.telescopePeeringUntil;
    const targetYaw = isPeering ? Math.sin(t * 0.9) * 0.22 : Math.sin(t * 0.25) * 0.04;
    const targetPitch = isPeering ? -0.56 + Math.cos(t * 0.7) * 0.08 : -0.52;
    barrel.rotation.y += (targetYaw - barrel.rotation.y) * 0.08;
    barrel.rotation.x += (targetPitch - barrel.rotation.x) * 0.08;
  });

  const handleClick = (e: ThreeEvent<MouseEvent>) => {
    if (worldEditStore.isEditMode()) return;
    if (worldStore.getState().drawMode || e.delta > 6) return;
    e.stopPropagation();
    meadowPropInteractions.setTelescopePeering(4200);
    soundEngine.playShutterClick();
    worldStore.onUserInterrupt?.('prop_tap');
    worldStore.focusLandmark('telescope', { inspected: true });
    worldStore.recordPhysicalEvent('[user adjusted the stargazing telescope]');
  };

  return (
    <group
      position={[def.x, def.y, def.z]}
      rotation={[0, def.rotY, 0]}
      onClick={handleClick}
      onPointerOver={(e) => {
        if (worldStore.getState().drawMode) return;
        e.stopPropagation();
        setHoverCursor(true, 'Stargazing Telescope · tap to peek');
      }}
      onPointerOut={() => setHoverCursor(false)}
    >
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.012, 0]}>
        <circleGeometry args={[0.62, 18]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.34} depthWrite={false} />
      </mesh>

      {/* 3 wooden tripod legs */}
      {[0, 1, 2].map((i) => {
        const ang = (i * Math.PI * 2) / 3 + 0.35;
        return (
          <group key={i} position={[0, 0.94, 0]} rotation={[0, ang, 0]}>
            <mesh position={[0, -0.47, 0.17]} rotation={[0.31, 0, 0]} castShadow>
              <cylinderGeometry args={[0.022, 0.028, 1.0, 8]} />
              <meshToonMaterial color="#c8a882" gradientMap={toonGrad} />
            </mesh>
            <mesh
              position={[0, -0.47, 0.17]}
              rotation={[0.31, 0, 0]}
              scale={[1.35, 1.01, 1.35]}
              material={outlineMat}
            >
              <cylinderGeometry args={[0.022, 0.028, 1.0, 8]} />
            </mesh>
          </group>
        );
      })}

      {/* Brass mount hub */}
      <mesh position={[0, 0.96, 0]} castShadow>
        <cylinderGeometry args={[0.08, 0.095, 0.09, 12]} />
        <meshToonMaterial color="#d8b96f" gradientMap={toonGrad} />
      </mesh>
      <mesh position={[0, 0.96, 0]} scale={[1.14, 1.14, 1.14]} material={outlineMat}>
        <cylinderGeometry args={[0.08, 0.095, 0.09, 12]} />
      </mesh>

      {/* Tilted sketchbook spyglass barrel pointing toward +Z skyward */}
      <group ref={barrelPivotRef} position={[0, 1.05, 0]} rotation={[-0.52, 0, 0]}>
        {/* Main cream-indigo tube */}
        <mesh position={[0, 0, 0.08]} rotation={[Math.PI / 2, 0, 0]} castShadow>
          <cylinderGeometry args={[0.092, 0.068, 0.78, 14]} />
          <meshToonMaterial color="#f2efe8" gradientMap={toonGrad} />
        </mesh>
        <mesh
          position={[0, 0, 0.08]}
          rotation={[Math.PI / 2, 0, 0]}
          scale={[1.1, 1.02, 1.1]}
          material={outlineMat}
        >
          <cylinderGeometry args={[0.092, 0.068, 0.78, 14]} />
        </mesh>

        {/* Brass front lens rim */}
        <mesh position={[0, 0, 0.49]} rotation={[Math.PI / 2, 0, 0]} castShadow>
          <cylinderGeometry args={[0.105, 0.095, 0.11, 14]} />
          <meshToonMaterial color="#ddb96c" gradientMap={toonGrad} />
        </mesh>
        <mesh
          position={[0, 0, 0.49]}
          rotation={[Math.PI / 2, 0, 0]}
          scale={[1.1, 1.08, 1.1]}
          material={outlineMat}
        >
          <cylinderGeometry args={[0.105, 0.095, 0.11, 14]} />
        </mesh>
        {/* Sky-tinted glass lens */}
        <mesh position={[0, 0, 0.548]}>
          <circleGeometry args={[0.088, 14]} />
          <meshBasicMaterial color="#9bc1e6" />
        </mesh>

        {/* Rear eyepiece */}
        <mesh position={[0, 0, -0.37]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.044, 0.052, 0.16, 12]} />
          <meshToonMaterial color="#424a73" gradientMap={toonGrad} />
        </mesh>
        <mesh
          position={[0, 0, -0.37]}
          rotation={[Math.PI / 2, 0, 0]}
          scale={[1.15, 1.06, 1.15]}
          material={outlineMat}
        >
          <cylinderGeometry args={[0.044, 0.052, 0.16, 12]} />
        </mesh>
      </group>
    </group>
  );
}

/**
 * 4. Cozy Picnic Blanket & Sketchbook Cushion (`picnic`)
 * Walkable woven pastel plaid blanket (`y = 0.028` with polygonOffset to avoid Z-fighting),
 * round cream cushion, and tiny open storybook.
 */
function createPlaidBlanketTexture(): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.fillStyle = '#f6f1e6';
    ctx.fillRect(0, 0, size, size);

    // Soft dusty-rose horizontal & vertical woven bands
    ctx.fillStyle = 'rgba(222, 162, 165, 0.34)';
    for (let i = 24; i < size; i += 48) {
      ctx.fillRect(0, i, size, 18);
      ctx.fillRect(i, 0, 18, size);
    }

    // Soft sage accent stripes
    ctx.fillStyle = 'rgba(155, 188, 162, 0.28)';
    for (let i = 8; i < size; i += 48) {
      ctx.fillRect(0, i, size, 6);
      ctx.fillRect(i, 0, 6, size);
    }

    // Hand-inked sketchbook outer border & stitching
    ctx.strokeStyle = ESPRESSO_INK;
    ctx.lineWidth = 6;
    ctx.strokeRect(6, 6, size - 12, size - 12);
    ctx.setLineDash([8, 6]);
    ctx.lineWidth = 2;
    ctx.strokeRect(16, 16, size - 32, size - 32);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

export function CozyPicnicBlanket() {
  const def = BUILT_IN_PROP_MAP.picnic.defaultTransform;
  const plaidTex = useMemo(() => createPlaidBlanketTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  useEffect(() => {
    return () => {
      plaidTex.dispose();
    };
  }, [plaidTex]);

  const handleClick = (e: ThreeEvent<MouseEvent>) => {
    if (worldEditStore.isEditMode()) return;
    if (worldStore.getState().drawMode || e.delta > 6) return;
    e.stopPropagation();
    worldStore.onUserInterrupt?.('prop_tap');
    worldStore.focusLandmark('picnic', { inspected: true });
    worldStore.recordPhysicalEvent('[user tapped the cozy picnic blanket]');
  };

  return (
    <group
      position={[def.x, def.y, def.z]}
      rotation={[0, def.rotY, 0]}
      onClick={handleClick}
      onPointerOver={(e) => {
        if (worldStore.getState().drawMode) return;
        e.stopPropagation();
        setHoverCursor(true, 'Cozy Picnic Blanket · tap to focus');
      }}
      onPointerOut={() => setHoverCursor(false)}
    >
      {/* Flat woven plaid blanket raised slightly above ground to prevent Z-fighting */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.028, 0]} receiveShadow>
        <planeGeometry args={[2.15, 1.75]} />
        <meshToonMaterial
          map={plaidTex}
          gradientMap={toonGrad}
          polygonOffset
          polygonOffsetFactor={-2}
          polygonOffsetUnits={-2}
        />
      </mesh>

      {/* Round tufted pastel cushion at back-left corner */}
      <group position={[-0.52, 0.085, -0.38]}>
        <mesh scale={[1, 0.42, 1]} castShadow receiveShadow>
          <sphereGeometry args={[0.32, 16, 12]} />
          <meshToonMaterial color="#f5e6cf" gradientMap={toonGrad} />
        </mesh>
        <mesh scale={[1.07, 0.48, 1.07]} material={outlineMat}>
          <sphereGeometry args={[0.32, 16, 12]} />
        </mesh>
        {/* Center button */}
        <mesh position={[0, 0.135, 0]}>
          <sphereGeometry args={[0.03, 8, 8]} />
          <meshBasicMaterial color={ESPRESSO_INK} />
        </mesh>
      </group>

      {/* Tiny open sketchbook resting near front-right corner */}
      <group position={[0.56, 0.052, 0.36]} rotation={[0, -0.45, 0]}>
        <mesh position={[-0.12, 0, 0]} rotation={[0, 0, 0.09]} castShadow>
          <boxGeometry args={[0.24, 0.025, 0.32]} />
          <meshToonMaterial color="#faf8f3" gradientMap={toonGrad} />
        </mesh>
        <mesh position={[0.12, 0, 0]} rotation={[0, 0, -0.09]} castShadow>
          <boxGeometry args={[0.24, 0.025, 0.32]} />
          <meshToonMaterial color="#faf8f3" gradientMap={toonGrad} />
        </mesh>
        <mesh position={[0, -0.014, 0]}>
          <boxGeometry args={[0.5, 0.016, 0.35]} />
          <meshBasicMaterial color="#6e5a7a" />
        </mesh>
      </group>
    </group>
  );
}

/**
 * 5. Stackable Wooden Toy Blocks Cluster (`blocks_pile`)
 * 4 matte pastel ink-outlined cubes that gently stack, wobble, or topple with
 * lightweight spring/impulse physics when Mi or the user nudges them—and re-stack cleanly!
 */
interface ToyCubeState {
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  rx: number;
  ry: number;
  rz: number;
  vrx: number;
  vrz: number;
  tx: number;
  ty: number;
  tz: number;
  try: number;
}

const CUBE_SIZE = 0.24;
const CUBE_HALF = CUBE_SIZE * 0.5;
const CUBE_COLORS = ['#e6a89c', '#9ec2a5', '#9ab9db', '#ecd38d'] as const;

const STACKED_TARGETS: readonly { x: number; y: number; z: number; ry: number }[] = [
  { x: -0.14, y: CUBE_HALF, z: 0.04, ry: 0.08 },
  { x: 0.14, y: CUBE_HALF, z: -0.02, ry: -0.12 },
  { x: 0.0, y: CUBE_HALF + CUBE_SIZE, z: 0.01, ry: 0.22 },
  { x: 0.01, y: CUBE_HALF + CUBE_SIZE * 2, z: 0.0, ry: -0.18 },
];

export function ToyBlocksCluster() {
  const def = BUILT_IN_PROP_MAP.blocks_pile.defaultTransform;
  const cubeRefs = useRef<(THREE.Group | null)[]>([null, null, null, null]);
  const lastSeqRef = useRef<number>(meadowPropInteractions.blocksSeq);
  const toppledRef = useRef<boolean>(false);
  const tidySpringRef = useRef<boolean>(true);

  const statesRef = useRef<ToyCubeState[]>(
    STACKED_TARGETS.map((t) => ({
      x: t.x,
      y: t.y,
      z: t.z,
      vx: 0,
      vy: 0,
      vz: 0,
      rx: 0,
      ry: t.ry,
      rz: 0,
      vrx: 0,
      vrz: 0,
      tx: t.x,
      ty: t.y,
      tz: t.z,
      try: t.ry,
    })),
  );

  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  const applyMode = (mode: 'stack' | 'wobble' | 'topple' | 'tidy') => {
    const cubes = statesRef.current;
    if (mode === 'topple') {
      toppledRef.current = true;
      tidySpringRef.current = false;
      for (let i = 0; i < cubes.length; i++) {
        const c = cubes[i];
        const ang = (i * Math.PI * 2) / cubes.length + 0.45;
        const speed = 1.05 + i * 0.35;
        c.vx = Math.cos(ang) * speed;
        c.vz = Math.sin(ang) * speed;
        c.vy = 1.4 + i * 0.45;
        c.vrx = (i % 2 === 0 ? 1 : -1) * (3.2 + i);
        c.vrz = (i % 2 === 0 ? -1 : 1) * (2.6 + i * 0.8);
      }
    } else if (mode === 'wobble') {
      tidySpringRef.current = true;
      for (let i = 0; i < cubes.length; i++) {
        const c = cubes[i];
        c.vrz += (i % 2 === 0 ? 1 : -1) * (1.8 + i * 0.65);
        c.vy = Math.max(c.vy, 0.5 + i * 0.15);
      }
    } else {
      // 'stack' or 'tidy' smoothly pulls all cubes back into a neat pastel tower
      toppledRef.current = false;
      tidySpringRef.current = true;
      for (let i = 0; i < cubes.length; i++) {
        const c = cubes[i];
        c.vx = 0;
        c.vy = 0;
        c.vz = 0;
        c.vrx = 0;
        c.vrz = 0;
      }
    }
  };

  useFrame((_, rawDelta) => {
    const dt = Math.min(rawDelta, 0.05);
    if (meadowPropInteractions.blocksSeq !== lastSeqRef.current) {
      lastSeqRef.current = meadowPropInteractions.blocksSeq;
      applyMode(meadowPropInteractions.blocksMode);
    }

    const cubes = statesRef.current;
    for (let i = 0; i < cubes.length; i++) {
      const c = cubes[i];
      if (tidySpringRef.current) {
        const k = 1 - Math.exp(-dt * 8.5);
        c.x += (c.tx - c.x) * k;
        c.y += (c.ty - c.y) * k;
        c.z += (c.tz - c.z) * k;
        c.rx += (0 - c.rx) * k;
        c.ry += (c.try - c.ry) * k;
        c.rz += (0 - c.rz) * k;
        if (Math.abs(c.vrz) > 0.01) {
          c.rz += c.vrz * dt;
          c.vrz *= Math.exp(-dt * 5.5);
        }
      } else {
        // Lightweight gravity & bounce physics inside local cluster radius (<= 0.72m)
        c.vy -= 9.2 * dt;
        c.x += c.vx * dt;
        c.y += c.vy * dt;
        c.z += c.vz * dt;
        c.rx += c.vrx * dt;
        c.rz += c.vrz * dt;

        if (c.y < CUBE_HALF) {
          c.y = CUBE_HALF;
          c.vy = Math.abs(c.vy) > 0.45 ? -c.vy * 0.36 : 0;
          c.vx *= 0.78;
          c.vz *= 0.78;
          c.vrx *= 0.72;
          c.vrz *= 0.72;
          // Settle flat onto a face
          c.rx *= 0.85;
          c.rz *= 0.85;
        }
        const r = Math.hypot(c.x, c.z);
        if (r > 0.72) {
          const s = 0.72 / r;
          c.x *= s;
          c.z *= s;
          c.vx *= -0.5;
          c.vz *= -0.5;
        }
      }

      const grp = cubeRefs.current[i];
      if (grp) {
        grp.position.set(c.x, c.y, c.z);
        grp.rotation.set(c.rx, c.ry, c.rz);
      }
    }
  });

  const handleClick = (e: ThreeEvent<MouseEvent>) => {
    if (worldEditStore.isEditMode()) return;
    if (worldStore.getState().drawMode || e.delta > 6) return;
    e.stopPropagation();
    const nextMode = toppledRef.current ? 'tidy' : 'topple';
    meadowPropInteractions.nudgeToyBlocks(nextMode);
    worldStore.onUserInterrupt?.('prop_tap');
    worldStore.focusLandmark('blocks_pile', { inspected: true });
    worldStore.recordPhysicalEvent(
      nextMode === 'topple'
        ? '[user toppled the pastel wooden toy blocks]'
        : '[user neatly restacked the toy blocks]',
    );
  };

  return (
    <group
      position={[def.x, def.y, def.z]}
      rotation={[0, def.rotY, 0]}
      onClick={handleClick}
      onPointerOver={(e) => {
        if (worldStore.getState().drawMode) return;
        e.stopPropagation();
        setHoverCursor(true, 'Toy Blocks · tap to topple or stack');
      }}
      onPointerOut={() => setHoverCursor(false)}
    >
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.012, 0]}>
        <circleGeometry args={[0.62, 18]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.34} depthWrite={false} />
      </mesh>

      {CUBE_COLORS.map((col, idx) => (
        <group
          key={idx}
          ref={(el) => {
            cubeRefs.current[idx] = el;
          }}
          position={[STACKED_TARGETS[idx].x, STACKED_TARGETS[idx].y, STACKED_TARGETS[idx].z]}
          rotation={[0, STACKED_TARGETS[idx].ry, 0]}
        >
          <mesh castShadow receiveShadow>
            <boxGeometry args={[CUBE_SIZE, CUBE_SIZE, CUBE_SIZE]} />
            <meshToonMaterial color={col} gradientMap={toonGrad} />
          </mesh>
          <mesh scale={[1.09, 1.09, 1.09]} material={outlineMat}>
            <boxGeometry args={[CUBE_SIZE, CUBE_SIZE, CUBE_SIZE]} />
          </mesh>
        </group>
      ))}
    </group>
  );
}

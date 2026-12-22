import { useEffect, useMemo, useRef, type ReactNode } from 'react';
import { useFrame, type ThreeEvent } from '@react-three/fiber';
import * as THREE from 'three';
import type { WorldProp } from '../types';
import { worldStore, useWorldStore } from '../store/worldStore';
import { useCarouselStore } from '../store/carouselStore';
import { useWorldEditStore, worldEditStore } from '../store/worldEditStore';
import { EditSelectionIndicator } from './EditableWorldProp';
import { shouldTreatPointerAsTap } from './worldEditMath';
import { clampToIsland } from '../utils/navigation';
import { PaperStandee } from './PaperStandee';
import {
  ESPRESSO_INK,
  getCharmHeartTexture,
  getHalftonePaperTexture,
  getInkOutlineMaterial,
  getMusicNoteTexture,
  getSoapBubbleTexture,
  getSoftContactShadowTexture,
  getToonGradientMap,
  getWarmSteamTexture,
} from './StudioMaterials';
import { registerPropObjectBounds, unregisterPropObjectBounds } from './propBoundsRegistry';

interface SinglePropProps {
  prop: WorldProp;
  selected: boolean;
  onTap: (prop: WorldProp) => void;
}

function DraggablePropWrapper({
  prop,
  onTap,
  children,
}: {
  prop: WorldProp;
  onTap: (prop: WorldProp) => void;
  disableDrag?: boolean;
  children: ReactNode;
}) {
  const editSnap = useWorldEditStore();
  const editMode = editSnap.editMode;
  const selectedEditId = editSnap.selectedId;
  const dynMeta = editSnap.dynamicMeta[prop.id];

  const groupRef = useRef<THREE.Group>(null);
  const startPointerRef = useRef<[number, number] | null>(null);

  const posY = dynMeta?.y ?? 0;
  const rotY = dynMeta?.rotY ?? 0;
  const scale = dynMeta?.scale ?? 1;
  const locked = dynMeta?.locked ?? false;
  const isEditSelected = editMode && selectedEditId === prop.id;

  useEffect(() => {
    if (groupRef.current) {
      groupRef.current.userData.editablePropId = prop.id;
      groupRef.current.updateWorldMatrix(true, true);
      registerPropObjectBounds(prop.id, groupRef.current, { minRadius: 0.38, maxRadius: 0.85 });
      if (prop.kind === 'ball') {
        registerPropObjectBounds('ball', groupRef.current, { minRadius: 0.42, maxRadius: 0.65 });
      }
    }
  }, [prop.id, prop.kind, prop.position, posY, rotY, scale]);

  useEffect(() => {
    return () => {
      unregisterPropObjectBounds(prop.id);
      if (prop.kind === 'ball') {
        unregisterPropObjectBounds('ball');
      }
    };
  }, [prop.id, prop.kind]);

  // Accident-proof normal play: when Edit Mode is OFF, tapping a prop NEVER drags or moves it;
  // only clean taps (< 8px movement) invoke onTap. When Edit Mode is ON, WorldEditSceneController
  // handles selection and smooth plane dragging.
  const handlePointerDown = (e: ThreeEvent<PointerEvent>) => {
    if (worldEditStore.isEditMode()) return;
    if (worldStore.getState().drawMode) return;
    e.stopPropagation();
    startPointerRef.current = [e.clientX, e.clientY];
  };

  const handlePointerUp = (e: ThreeEvent<PointerEvent>) => {
    if (worldEditStore.isEditMode()) {
      startPointerRef.current = null;
      return;
    }
    const start = startPointerRef.current;
    startPointerRef.current = null;
    if (!start || worldStore.getState().drawMode) return;
    if (shouldTreatPointerAsTap(e.clientX - start[0], e.clientY - start[1])) {
      e.stopPropagation();
      onTap(prop);
    }
  };

  return (
    <group
      ref={groupRef}
      userData={{ editablePropId: prop.id }}
      position={[prop.position[0], posY, prop.position[2]]}
      rotation={[0, rotY, 0]}
      scale={[scale, scale, scale]}
      onPointerOver={(e) => {
        if (worldStore.getState().drawMode || worldEditStore.isEditMode()) return;
        e.stopPropagation();
        document.body.style.cursor = 'pointer';
        worldStore.setHoveredLabel(`${prop.name} · tap`);
      }}
      onPointerOut={() => {
        if (worldEditStore.isEditMode()) return;
        document.body.style.cursor = 'auto';
        worldStore.setHoveredLabel(null);
      }}
      onPointerDown={handlePointerDown}
      onPointerUp={handlePointerUp}
    >
      {children}
      {isEditSelected && (
        <EditSelectionIndicator
          radius={0.62 / Math.max(0.35, scale)}
          locked={locked}
          heightY={posY / Math.max(0.35, scale)}
        />
      )}
    </group>
  );
}

/**
 * 1. Signature Carousel Music Box (Video 2 bittersweet magic!):
 * Starts completely pale monochrome ink-and-paper. When wound (`prop.active`), it smoothly
 * blooms into muted vintage crimson-and-cream stripes + warm antique gold while spinning
 * and floating sketchy crayon-pink hearts upward!
 */
function CarouselMusicBox({ prop, selected, onTap }: SinglePropProps) {
  const rootRef = useRef<THREE.Group>(null);
  const roofRef = useRef<THREE.Group>(null);
  const crankRef = useRef<THREE.Group>(null);
  const heartsRef = useRef<THREE.Group>(null);
  const dropAgeRef = useRef(0);
  const bloomRef = useRef(prop.active ? 1 : 0);

  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const heartTex = useMemo(() => getCharmHeartTexture(), []);
  const halftoneTex = useMemo(() => getHalftonePaperTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  const mats = useMemo(() => {
    return {
      base: new THREE.MeshToonMaterial({ color: '#dfddd6', map: halftoneTex, gradientMap: toonGrad }),
      trim: new THREE.MeshToonMaterial({ color: '#d0cec7', gradientMap: toonGrad }),
      pole: new THREE.MeshToonMaterial({ color: '#d5d3cc', gradientMap: toonGrad }),
      horse: new THREE.MeshToonMaterial({ color: '#f4f2ec', gradientMap: toonGrad }),
      stripeA: new THREE.MeshToonMaterial({ color: '#d6d4cd', map: halftoneTex, gradientMap: toonGrad }),
      stripeB: new THREE.MeshToonMaterial({ color: '#f2f0ea', gradientMap: toonGrad }),
      knob: new THREE.MeshToonMaterial({ color: '#c8c6bf', gradientMap: toonGrad }),
    };
  }, [halftoneTex, toonGrad]);

  const colors = useMemo(
    () => ({
      baseMono: new THREE.Color('#dfddd6'),
      baseBloom: new THREE.Color('#8e4a44'),
      trimMono: new THREE.Color('#d0cec7'),
      trimBloom: new THREE.Color('#d8ae58'),
      poleMono: new THREE.Color('#d5d3cc'),
      poleBloom: new THREE.Color('#d6ac55'),
      stripeAMono: new THREE.Color('#d6d4cd'),
      stripeABloom: new THREE.Color('#b84a48'),
      stripeBMono: new THREE.Color('#f2f0ea'),
      stripeBBloom: new THREE.Color('#faf3e3'),
      knobMono: new THREE.Color('#c8c6bf'),
      knobBloom: new THREE.Color('#b84a48'),
    }),
    [],
  );

  useEffect(() => {
    return () => {
      Object.values(mats).forEach((m) => m.dispose());
    };
  }, [mats]);

  useFrame((state, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    const t = state.clock.elapsedTime;
    dropAgeRef.current += dt;

    if (rootRef.current && dropAgeRef.current < 0.6) {
      const p = dropAgeRef.current / 0.6;
      rootRef.current.position.y = Math.abs(Math.sin(p * Math.PI * 2)) * (1 - p) * 0.4;
    } else if (rootRef.current) {
      rootRef.current.position.y = 0;
    }

    // Smooth monochrome -> warm vintage color bloom!
    bloomRef.current = THREE.MathUtils.damp(bloomRef.current, prop.active ? 1 : 0, 2.8, dt);
    const b = bloomRef.current;
    mats.base.color.lerpColors(colors.baseMono, colors.baseBloom, b);
    mats.trim.color.lerpColors(colors.trimMono, colors.trimBloom, b);
    mats.pole.color.lerpColors(colors.poleMono, colors.poleBloom, b);
    mats.stripeA.color.lerpColors(colors.stripeAMono, colors.stripeABloom, b);
    mats.stripeB.color.lerpColors(colors.stripeBMono, colors.stripeBBloom, b);
    mats.knob.color.lerpColors(colors.knobMono, colors.knobBloom, b);

    if (prop.active) {
      if (roofRef.current) roofRef.current.rotation.y += dt * 1.15;
      if (crankRef.current) crankRef.current.rotation.z -= dt * 4.2;
    }

    if (heartsRef.current) {
      heartsRef.current.visible = prop.active;
      heartsRef.current.children.forEach((child, idx) => {
        const phase = (t * 0.45 + idx * 0.33) % 1;
        child.position.y = 0.88 + phase * 1.25;
        child.position.x = Math.sin(t * 1.8 + idx * 2.1) * 0.28;
        child.position.z = Math.cos(t * 1.5 + idx * 1.7) * 0.24;
        const sc = Math.sin(phase * Math.PI) * 0.3;
        child.scale.setScalar(Math.max(0.001, sc));
      });
    }
  });

  return (
    <DraggablePropWrapper prop={prop} onTap={onTap}>
      <group rotation={[0, prop.rotationY, 0]}>
        <mesh position={[0, 0.012, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <circleGeometry args={[0.56, 22]} />
          <meshBasicMaterial map={shadowTex} transparent opacity={0.42} depthWrite={false} />
        </mesh>

        <group ref={rootRef}>
          <mesh position={[0, 0.12, 0]} material={mats.base} castShadow>
            <cylinderGeometry args={[0.38, 0.43, 0.22, 10]} />
          </mesh>
          <mesh position={[0, 0.12, 0]} material={outlineMat} scale={[1.06, 1.09, 1.06]}>
            <cylinderGeometry args={[0.38, 0.43, 0.22, 10]} />
          </mesh>

          <mesh position={[0, 0.235, 0]} material={mats.trim} castShadow>
            <cylinderGeometry args={[0.405, 0.405, 0.048, 10]} />
          </mesh>
          <mesh position={[0, 0.235, 0]} material={outlineMat} scale={[1.05, 1.25, 1.05]}>
            <cylinderGeometry args={[0.405, 0.405, 0.048, 10]} />
          </mesh>

          <group ref={roofRef}>
            <mesh position={[0, 0.49, 0]} material={mats.pole} castShadow>
              <cylinderGeometry args={[0.045, 0.045, 0.5, 10]} />
            </mesh>
            <mesh position={[0, 0.49, 0]} material={outlineMat} scale={[1.35, 1.02, 1.35]}>
              <cylinderGeometry args={[0.045, 0.045, 0.5, 10]} />
            </mesh>

            {[0, 1, 2].map((i) => {
              const a = (i / 3) * Math.PI * 2;
              const px = Math.cos(a) * 0.24;
              const pz = Math.sin(a) * 0.24;
              const yOff = i % 2 === 0 ? 0.04 : -0.04;
              return (
                <group key={i} position={[px, 0.47, pz]} rotation={[0, -a, 0]}>
                  <mesh material={mats.pole}>
                    <cylinderGeometry args={[0.015, 0.015, 0.44, 8]} />
                  </mesh>
                  <mesh position={[0, yOff, 0]} material={mats.horse} castShadow>
                    <boxGeometry args={[0.14, 0.095, 0.065]} />
                  </mesh>
                  <mesh position={[0, yOff, 0]} material={outlineMat} scale={[1.12, 1.15, 1.2]}>
                    <boxGeometry args={[0.14, 0.095, 0.065]} />
                  </mesh>
                  <mesh position={[0, yOff + 0.045, 0]} material={mats.stripeA}>
                    <boxGeometry args={[0.055, 0.024, 0.072]} />
                  </mesh>
                </group>
              );
            })}

            {/* Striped Carousel Canopy (monochrome -> vintage red & cream!) */}
            {[0, 1, 2, 3, 4, 5, 6, 7].map((wedge) => (
              <mesh
                key={wedge}
                position={[0, 0.83, 0]}
                rotation={[0, (wedge / 8) * Math.PI * 2, 0]}
                material={wedge % 2 === 0 ? mats.stripeA : mats.stripeB}
                castShadow
              >
                <coneGeometry args={[0.45, 0.35, 1, 1, false, 0, (Math.PI * 2) / 8]} />
              </mesh>
            ))}
            <mesh position={[0, 0.83, 0]} material={outlineMat} scale={[1.055, 1.06, 1.055]}>
              <coneGeometry args={[0.45, 0.35, 8]} />
            </mesh>

            <mesh position={[0, 1.03, 0]} material={mats.trim} castShadow>
              <sphereGeometry args={[0.064, 12, 12]} />
            </mesh>
            <mesh position={[0, 1.03, 0]} material={outlineMat} scale={1.18}>
              <sphereGeometry args={[0.064, 12, 12]} />
            </mesh>
          </group>

          <group ref={crankRef} position={[0.41, 0.13, 0]}>
            <mesh rotation={[0, 0, Math.PI / 2]} material={mats.pole}>
              <cylinderGeometry args={[0.018, 0.018, 0.14, 8]} />
            </mesh>
            <mesh position={[0.07, 0.07, 0]} material={mats.pole}>
              <boxGeometry args={[0.028, 0.14, 0.028]} />
            </mesh>
            <mesh position={[0.11, 0.13, 0]} material={mats.knob}>
              <sphereGeometry args={[0.044, 10, 10]} />
            </mesh>
            <mesh position={[0.11, 0.13, 0]} material={outlineMat} scale={1.22}>
              <sphereGeometry args={[0.044, 10, 10]} />
            </mesh>
          </group>

          <group ref={heartsRef} visible={false}>
            {[0, 1, 2].map((idx) => (
              <sprite key={idx} position={[0, 0.9, 0]}>
                <spriteMaterial map={heartTex} transparent depthWrite={false} />
              </sprite>
            ))}
          </group>

          {selected && (
            <mesh position={[0, 0.02, 0]} rotation={[-Math.PI / 2, 0, 0]}>
              <ringGeometry args={[0.49, 0.53, 28]} />
              <meshBasicMaterial color={ESPRESSO_INK} toneMapped={false} />
            </mesh>
          )}
        </group>
      </group>
    </DraggablePropWrapper>
  );
}

function makeDiceFaceTexture(value: number): THREE.CanvasTexture {
  const size = 128;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;

  ctx.fillStyle = '#f5f4ef';
  ctx.fillRect(0, 0, size, size);
  ctx.strokeStyle = ESPRESSO_INK;
  ctx.lineWidth = 7;
  ctx.strokeRect(3.5, 3.5, size - 7, size - 7);

  const pipCoords: Record<number, [number, number][]> = {
    1: [[64, 64]],
    2: [[36, 36], [92, 92]],
    3: [[36, 36], [64, 64], [92, 92]],
    4: [[36, 36], [92, 36], [36, 92], [92, 92]],
    5: [[36, 36], [92, 36], [64, 64], [36, 92], [92, 92]],
    6: [[36, 32], [92, 32], [36, 64], [92, 64], [36, 96], [92, 96]],
  };

  ctx.fillStyle = value === 1 ? '#5a2f52' : ESPRESSO_INK;
  for (const [px, py] of pipCoords[value] || []) {
    ctx.beginPath();
    ctx.arc(px, py, value === 1 ? 15.5 : 10.5, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

const DICE_TARGET_EULERS: Record<number, [number, number, number]> = {
  1: [0, 0, 0],
  2: [0, 0, Math.PI / 2],
  3: [-Math.PI / 2, 0, 0],
  4: [Math.PI / 2, 0, 0],
  5: [0, 0, -Math.PI / 2],
  6: [Math.PI, 0, 0],
};

/** 2. Ink-Outlined Paper Die (d6) */
function InkDiceProp({ prop, selected, onTap }: SinglePropProps) {
  const cubeRef = useRef<THREE.Mesh>(null);
  const rollAnimRef = useRef(0.65);

  useEffect(() => {
    const unsub = worldStore.subscribePropTrigger((id) => {
      if (id === prop.id) {
        rollAnimRef.current = 0;
      }
    });
    return unsub;
  }, [prop.id]);

  const faceMaterials = useMemo(() => {
    const order = [2, 5, 1, 6, 3, 4];
    return order.map(
      (num) =>
        new THREE.MeshBasicMaterial({
          map: makeDiceFaceTexture(num),
          toneMapped: false,
        }),
    );
  }, []);

  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);

  useEffect(() => {
    return () => {
      faceMaterials.forEach((m) => {
        m.map?.dispose();
        m.dispose();
      });
    };
  }, [faceMaterials]);

  useFrame((_, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    if (!cubeRef.current) return;

    const val = prop.diceValue ?? 1;
    const [tx, ty, tz] = DICE_TARGET_EULERS[val] || [0, 0, 0];

    if (rollAnimRef.current < 0.75) {
      rollAnimRef.current += dt;
      const p = Math.min(1, rollAnimRef.current / 0.75);
      const hop = Math.abs(Math.sin(p * Math.PI * 2.5)) * (1 - p) * 0.9;
      cubeRef.current.position.y = 0.21 + hop;
      const spinRem = (1 - p) * Math.PI * 4;
      cubeRef.current.rotation.set(tx + spinRem, ty + spinRem * 0.7, tz + spinRem * 0.5);
    } else {
      cubeRef.current.position.y = 0.21;
      cubeRef.current.rotation.x = THREE.MathUtils.damp(cubeRef.current.rotation.x, tx, 12, dt);
      cubeRef.current.rotation.y = THREE.MathUtils.damp(cubeRef.current.rotation.y, ty, 12, dt);
      cubeRef.current.rotation.z = THREE.MathUtils.damp(cubeRef.current.rotation.z, tz, 12, dt);
    }
  });

  return (
    <DraggablePropWrapper prop={prop} onTap={onTap}>
      <mesh position={[0, 0.012, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[0.38, 18]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.4} depthWrite={false} />
      </mesh>

      <mesh ref={cubeRef} position={[0, 0.21, 0]} material={faceMaterials} castShadow>
        <boxGeometry args={[0.42, 0.42, 0.42]} />
      </mesh>

      {selected && (
        <mesh position={[0, 0.02, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[0.34, 0.38, 20]} />
          <meshBasicMaterial color={ESPRESSO_INK} toneMapped={false} />
        </mesh>
      )}
    </DraggablePropWrapper>
  );
}

/** 3. Matte Halftone-Gray Ink-Outlined Ball (Video 1 iconic ball: "it is the ball.") */
function BouncyBallProp({ prop, selected, onTap }: SinglePropProps) {
  const groupRef = useRef<THREE.Group>(null);
  const ballRef = useRef<THREE.Group>(null);
  const velRef = useRef(new THREE.Vector3(0, 0, 0));
  const posRef = useRef(new THREE.Vector3(prop.position[0], 0.28, prop.position[2]));
  const lastKickSeqRef = useRef<number>(worldStore.anim.ballKickSeq);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const halftoneTex = useMemo(() => getHalftonePaperTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  const ballMat = useMemo(
    () =>
      new THREE.MeshToonMaterial({
        color: '#d4d2cb',
        map: halftoneTex,
        gradientMap: toonGrad,
      }),
    [halftoneTex, toonGrad],
  );
  const seamMat = useMemo(
    () => new THREE.MeshBasicMaterial({ color: ESPRESSO_INK, toneMapped: false }),
    [],
  );

  useEffect(() => {
    if (!worldStore.anim.ballWorldPos) {
      worldStore.anim.ballWorldPos = [posRef.current.x, posRef.current.y, posRef.current.z];
    }
    const unsub = worldStore.subscribePropTrigger((id) => {
      if (id === prop.id) {
        const angle = Math.random() * Math.PI * 2;
        velRef.current.set(Math.cos(angle) * 4.2, 3.5, Math.sin(angle) * 4.2);
      }
    });
    return () => {
      unsub();
      ballMat.dispose();
      seamMat.dispose();
    };
  }, [prop.id, ballMat, seamMat]);

  useFrame((_, rawDelta) => {
    const dt = Math.min(rawDelta, 0.06);
    const p = posRef.current;
    const v = velRef.current;
    const anim = worldStore.anim;

    // Receive directional kick impulse from Mi or user (zero React re-renders)
    if (anim.ballKickSeq !== lastKickSeqRef.current) {
      lastKickSeqRef.current = anim.ballKickSeq;
      v.set(anim.ballKickVel[0], anim.ballKickVel[1], anim.ballKickVel[2]);
    }

    if (v.lengthSq() > 0.002 || p.y > 0.29) {
      v.y -= 9.8 * dt;
      p.addScaledVector(v, dt);

      if (p.y < 0.28) {
        p.y = 0.28;
        if (Math.abs(v.y) > 0.65) {
          v.y = -v.y * 0.64;
        } else {
          v.y = 0;
        }
        v.x *= 0.91;
        v.z *= 0.91;
      }

      const clamped = clampToIsland(p.x, p.z);
      if (clamped.x !== p.x || clamped.z !== p.z) {
        p.x = clamped.x;
        p.z = clamped.z;
        v.x *= -0.72;
        v.z *= -0.72;
      }

      if (ballRef.current) {
        ballRef.current.rotation.x += v.z * dt * 2.2;
        ballRef.current.rotation.z -= v.x * dt * 2.2;
      }
    }

    if (groupRef.current) {
      groupRef.current.position.set(p.x, 0, p.z);
    }
    if (ballRef.current) {
      ballRef.current.position.y = p.y;
    }

    if (!anim.ballWorldPos) {
      anim.ballWorldPos = [p.x, p.y, p.z];
    } else {
      anim.ballWorldPos[0] = p.x;
      anim.ballWorldPos[1] = p.y;
      anim.ballWorldPos[2] = p.z;
    }
  });

  return (
    <group
      ref={groupRef}
      position={[prop.position[0], 0, prop.position[2]]}
      onPointerOver={(e) => {
        if (worldStore.getState().drawMode) return;
        e.stopPropagation();
        document.body.style.cursor = 'pointer';
        worldStore.setHoveredLabel(`${prop.name} · tap to kick`);
      }}
      onPointerOut={() => {
        document.body.style.cursor = 'auto';
        worldStore.setHoveredLabel(null);
      }}
      onClick={(e) => {
        if (worldStore.getState().drawMode || e.delta > 6) return;
        e.stopPropagation();
        worldStore.onUserInterrupt?.('prop_tap');
        const ang = Math.random() * Math.PI * 2;
        worldStore.kickBall(Math.cos(ang), Math.sin(ang), 5.2);
        onTap(prop);
      }}
    >
      <mesh position={[0, 0.012, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[0.38, 18]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.4} depthWrite={false} />
      </mesh>

      <group ref={ballRef} position={[0, 0.28, 0]}>
        <mesh material={ballMat} castShadow>
          <sphereGeometry args={[0.28, 20, 18]} />
        </mesh>
        <mesh material={outlineMat} scale={1.06}>
          <sphereGeometry args={[0.28, 20, 18]} />
        </mesh>
        <mesh material={seamMat}>
          <torusGeometry args={[0.278, 0.011, 8, 24]} />
        </mesh>
      </group>

      {selected && (
        <mesh position={[0, 0.02, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[0.34, 0.38, 20]} />
          <meshBasicMaterial color={ESPRESSO_INK} toneMapped={false} />
        </mesh>
      )}
    </group>
  );
}

/** 4. Folded White Paper Glider with Crisp Ink Edges */
function PaperPlaneProp({ prop, selected, onTap }: SinglePropProps) {
  const planeRef = useRef<THREE.Group>(null);
  const flightRef = useRef<number | null>(null);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);

  const { wingGeo, keelGeo } = useMemo(() => {
    const wGeo = new THREE.BufferGeometry();
    const verts = new Float32Array([
      0, 0.02, 0.45,
      -0.34, 0.06, -0.32,
      -0.05, 0.0, -0.26,
      0, 0.02, 0.45,
      0.05, 0.0, -0.26,
      0.34, 0.06, -0.32,
    ]);
    wGeo.setAttribute('position', new THREE.BufferAttribute(verts, 3));
    wGeo.computeVertexNormals();

    const kGeo = new THREE.BufferGeometry();
    const kVerts = new Float32Array([
      0, 0.02, 0.45,
      -0.05, 0.0, -0.26,
      0, -0.1, -0.28,
      0, 0.02, 0.45,
      0, -0.1, -0.28,
      0.05, 0.0, -0.26,
    ]);
    kGeo.setAttribute('position', new THREE.BufferAttribute(kVerts, 3));
    kGeo.computeVertexNormals();

    return { wingGeo: wGeo, keelGeo: kGeo };
  }, []);

  useEffect(() => {
    const unsub = worldStore.subscribePropTrigger((id) => {
      if (id === prop.id) {
        flightRef.current = 0;
      }
    });
    return () => {
      unsub();
      wingGeo.dispose();
      keelGeo.dispose();
    };
  }, [prop.id, wingGeo, keelGeo]);

  useFrame((_, rawDelta) => {
    const dt = Math.min(rawDelta, 0.06);
    if (!planeRef.current) return;

    if (flightRef.current !== null) {
      flightRef.current += dt;
      const dur = 2.6;
      const p = Math.min(1, flightRef.current / dur);
      const angle = p * Math.PI * 2;
      const radius = 2.4 * Math.sin(p * Math.PI);
      const gx = Math.sin(angle) * radius;
      const gz = (1 - Math.cos(angle)) * radius * 0.7;
      const gy = 0.14 + Math.sin(p * Math.PI) * 1.9;
      planeRef.current.position.set(gx, gy, gz);
      planeRef.current.rotation.set(
        -Math.cos(p * Math.PI) * 0.35,
        angle + Math.PI * 0.5,
        -0.38 * Math.sin(p * Math.PI),
      );
      if (p >= 1) {
        flightRef.current = null;
      }
    } else {
      planeRef.current.position.set(0, 0.13, 0);
      planeRef.current.rotation.set(0.06, prop.rotationY, 0.08);
    }
  });

  return (
    <DraggablePropWrapper prop={prop} onTap={onTap}>
      <mesh position={[0, 0.012, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[0.45, 18]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.4} depthWrite={false} />
      </mesh>

      <group ref={planeRef} position={[0, 0.13, 0]}>
        <mesh geometry={wingGeo} castShadow>
          <meshBasicMaterial color="#fbfaf6" side={THREE.DoubleSide} toneMapped={false} />
        </mesh>
        <mesh geometry={keelGeo} castShadow>
          <meshBasicMaterial color="#dedcd5" side={THREE.DoubleSide} toneMapped={false} />
        </mesh>
      </group>

      {selected && (
        <mesh position={[0, 0.02, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[0.38, 0.42, 20]} />
          <meshBasicMaterial color={ESPRESSO_INK} toneMapped={false} />
        </mesh>
      )}
    </DraggablePropWrapper>
  );
}

/** 5. Quiet Porcelain Teacup with Gentle Rising Steam */
function WarmTeacupProp({ prop, selected, onTap }: SinglePropProps) {
  const steamRef = useRef<THREE.Group>(null);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const steamTex = useMemo(() => getWarmSteamTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  useFrame((state) => {
    const t = state.clock.elapsedTime;
    if (steamRef.current) {
      steamRef.current.children.forEach((child, idx) => {
        const phase = (t * 0.38 + idx * 0.5) % 1;
        child.position.y = 0.42 + phase * 0.56;
        child.position.x = Math.sin(t * 1.4 + idx * 2.4) * 0.065;
        const sc = 0.16 + Math.sin(phase * Math.PI) * 0.24;
        child.scale.set(sc, sc * 1.45, 1);
      });
    }
  });

  return (
    <DraggablePropWrapper prop={prop} onTap={onTap}>
      <group rotation={[0, prop.rotationY, 0]}>
        <mesh position={[0, 0.012, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <circleGeometry args={[0.42, 18]} />
          <meshBasicMaterial map={shadowTex} transparent opacity={0.4} depthWrite={false} />
        </mesh>

        <mesh position={[0, 0.036, 0]} castShadow>
          <cylinderGeometry args={[0.31, 0.24, 0.05, 18]} />
          <meshToonMaterial color="#e6e4dd" gradientMap={toonGrad} />
        </mesh>
        <mesh position={[0, 0.036, 0]} material={outlineMat} scale={[1.06, 1.35, 1.06]}>
          <cylinderGeometry args={[0.31, 0.24, 0.05, 18]} />
        </mesh>

        <mesh position={[0, 0.2, 0]} castShadow>
          <cylinderGeometry args={[0.215, 0.145, 0.28, 18]} />
          <meshToonMaterial color="#f5f4ef" gradientMap={toonGrad} />
        </mesh>
        <mesh position={[0, 0.2, 0]} material={outlineMat} scale={[1.07, 1.04, 1.07]}>
          <cylinderGeometry args={[0.215, 0.145, 0.28, 18]} />
        </mesh>

        <mesh position={[0.21, 0.21, 0]} rotation={[0, 0, -0.2]} castShadow>
          <torusGeometry args={[0.085, 0.024, 10, 16, Math.PI * 1.3]} />
          <meshToonMaterial color="#e6e4dd" gradientMap={toonGrad} />
        </mesh>

        <mesh position={[0, 0.312, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <circleGeometry args={[0.19, 18]} />
          <meshBasicMaterial color={prop.active ? '#6d8274' : '#58565e'} toneMapped={false} />
        </mesh>

        <group ref={steamRef}>
          <sprite position={[-0.04, 0.52, 0]}>
            <spriteMaterial map={steamTex} transparent depthWrite={false} opacity={0.5} />
          </sprite>
          <sprite position={[0.05, 0.68, 0.02]}>
            <spriteMaterial map={steamTex} transparent depthWrite={false} opacity={0.36} />
          </sprite>
        </group>

        {selected && (
          <mesh position={[0, 0.02, 0]} rotation={[-Math.PI / 2, 0, 0]}>
            <ringGeometry args={[0.35, 0.39, 20]} />
            <meshBasicMaterial color={ESPRESSO_INK} toneMapped={false} />
          </mesh>
        )}
      </group>
    </DraggablePropWrapper>
  );
}

/** 6. Minimalist Paper Note Signpost */
function StickyNoteProp({ prop, selected, onTap }: SinglePropProps) {
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  const noteTexture = useMemo(() => {
    const c = document.createElement('canvas');
    c.width = 256;
    c.height = 256;
    const ctx = c.getContext('2d')!;

    ctx.fillStyle = '#fcfbf7';
    ctx.fillRect(0, 0, 256, 256);
    ctx.strokeStyle = ESPRESSO_INK;
    ctx.lineWidth = 8;
    ctx.strokeRect(4, 4, 248, 248);

    ctx.fillStyle = ESPRESSO_INK;
    ctx.font = '500 22px "IBM Plex Mono", monospace';
    ctx.textAlign = 'center';
    const words = (prop.noteText || 'note').split(/\s+/);
    const lines: string[] = [];
    let current = '';
    for (const word of words) {
      const test = current ? `${current} ${word}` : word;
      if (test.length > 14 && current) {
        lines.push(current);
        current = word;
      } else {
        current = test;
      }
    }
    if (current) lines.push(current);

    lines.slice(0, 5).forEach((line, i) => {
      ctx.fillText(line, 128, 78 + i * 32);
    });

    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.needsUpdate = true;
    return tex;
  }, [prop.noteText]);

  useEffect(() => {
    return () => noteTexture.dispose();
  }, [noteTexture]);

  return (
    <DraggablePropWrapper prop={prop} onTap={onTap}>
      <group rotation={[0, prop.rotationY, 0]}>
        <mesh position={[0, 0.012, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <circleGeometry args={[0.38, 18]} />
          <meshBasicMaterial map={shadowTex} transparent opacity={0.4} depthWrite={false} />
        </mesh>

        <mesh position={[0, 0.032, 0]} castShadow>
          <cylinderGeometry args={[0.2, 0.24, 0.06, 12]} />
          <meshToonMaterial color="#dedcd5" gradientMap={toonGrad} />
        </mesh>
        <mesh position={[0, 0.032, 0]} material={outlineMat} scale={[1.08, 1.3, 1.08]}>
          <cylinderGeometry args={[0.2, 0.24, 0.06, 12]} />
        </mesh>
        <mesh position={[0, 0.35, -0.02]} castShadow>
          <boxGeometry args={[0.06, 0.64, 0.06]} />
          <meshToonMaterial color="#d4d2cb" gradientMap={toonGrad} />
        </mesh>
        <mesh position={[0, 0.35, -0.02]} material={outlineMat} scale={[1.3, 1.04, 1.3]}>
          <boxGeometry args={[0.06, 0.64, 0.06]} />
        </mesh>

        <group position={[0, 0.66, 0.03]} rotation={[-0.1, 0, -0.04]}>
          <mesh castShadow>
            <boxGeometry args={[0.58, 0.58, 0.024]} />
            <meshBasicMaterial map={noteTexture} toneMapped={false} />
          </mesh>
        </group>

        {selected && (
          <mesh position={[0, 0.02, 0]} rotation={[-Math.PI / 2, 0, 0]}>
            <ringGeometry args={[0.32, 0.36, 20]} />
            <meshBasicMaterial color={ESPRESSO_INK} toneMapped={false} />
          </mesh>
        )}
      </group>
    </DraggablePropWrapper>
  );
}

/** 7. Paper Pinwheel */
function PinwheelProp({ prop, selected, onTap }: SinglePropProps) {
  const wheelRef = useRef<THREE.Group>(null);
  const spinVelRef = useRef(0.9);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  useEffect(() => {
    const unsub = worldStore.subscribePropTrigger((id) => {
      if (id === prop.id) {
        spinVelRef.current = 17.0;
      }
    });
    return unsub;
  }, [prop.id]);

  useFrame((_, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    spinVelRef.current = THREE.MathUtils.damp(spinVelRef.current, 0.85, 0.75, dt);
    if (wheelRef.current) {
      wheelRef.current.rotation.z -= spinVelRef.current * dt;
    }
  });

  const vaneColors = prop.active
    ? ['#313466', '#f7f5ef', '#5a2f52', '#dedcd5']
    : ['#d6d4cd', '#f5f4ef', '#c9c7c0', '#eae8e1'];

  return (
    <DraggablePropWrapper prop={prop} onTap={onTap}>
      <group rotation={[0, prop.rotationY, 0]}>
        <mesh position={[0, 0.012, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <circleGeometry args={[0.36, 18]} />
          <meshBasicMaterial map={shadowTex} transparent opacity={0.4} depthWrite={false} />
        </mesh>

        <mesh position={[0, 0.04, 0]} castShadow>
          <cylinderGeometry args={[0.17, 0.21, 0.08, 12]} />
          <meshToonMaterial color="#dedcd5" gradientMap={toonGrad} />
        </mesh>
        <mesh position={[0, 0.04, 0]} material={outlineMat} scale={[1.08, 1.25, 1.08]}>
          <cylinderGeometry args={[0.17, 0.21, 0.08, 12]} />
        </mesh>
        <mesh position={[0, 0.56, 0]} castShadow>
          <cylinderGeometry args={[0.024, 0.03, 1.04, 8]} />
          <meshToonMaterial color="#d2d0c9" gradientMap={toonGrad} />
        </mesh>

        <group ref={wheelRef} position={[0, 0.98, 0.05]}>
          {vaneColors.map((col, idx) => (
            <group key={`vane_${idx}`} rotation={[0, 0, (idx * Math.PI) / 2]}>
              <mesh position={[0.14, 0.14, 0]} rotation={[0.25, 0.2, 0.45]} castShadow>
                <boxGeometry args={[0.28, 0.16, 0.018]} />
                <meshToonMaterial color={col} gradientMap={toonGrad} />
              </mesh>
              <mesh position={[0.14, 0.14, 0]} rotation={[0.25, 0.2, 0.45]} material={outlineMat} scale={[1.07, 1.12, 1.8]}>
                <boxGeometry args={[0.28, 0.16, 0.018]} />
              </mesh>
            </group>
          ))}
          <mesh rotation={[Math.PI / 2, 0, 0]} position={[0, 0, 0.02]}>
            <cylinderGeometry args={[0.044, 0.044, 0.04, 12]} />
            <meshBasicMaterial color={ESPRESSO_INK} toneMapped={false} />
          </mesh>
        </group>

        {selected && (
          <mesh position={[0, 0.02, 0]} rotation={[-Math.PI / 2, 0, 0]}>
            <ringGeometry args={[0.3, 0.34, 20]} />
            <meshBasicMaterial color={ESPRESSO_INK} toneMapped={false} />
          </mesh>
        )}
      </group>
    </DraggablePropWrapper>
  );
}

/** 8. Quiet Hand Bell (summons Pip over!) */
function BrassBellProp({ prop, selected, onTap }: SinglePropProps) {
  const bellRef = useRef<THREE.Group>(null);
  const ringEnergyRef = useRef(0);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  useEffect(() => {
    const unsub = worldStore.subscribePropTrigger((id) => {
      if (id === prop.id) {
        ringEnergyRef.current = 1.0;
      }
    });
    return unsub;
  }, [prop.id]);

  useFrame(({ clock }, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    ringEnergyRef.current = Math.max(0, ringEnergyRef.current - dt * 1.15);
    if (bellRef.current) {
      const e = ringEnergyRef.current;
      bellRef.current.rotation.z = e * Math.sin(clock.elapsedTime * 34) * 0.48;
      bellRef.current.position.y = e * Math.abs(Math.sin(clock.elapsedTime * 17)) * 0.14;
    }
  });

  return (
    <DraggablePropWrapper prop={prop} onTap={onTap}>
      <group rotation={[0, prop.rotationY, 0]}>
        <mesh position={[0, 0.012, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <circleGeometry args={[0.34, 18]} />
          <meshBasicMaterial map={shadowTex} transparent opacity={0.4} depthWrite={false} />
        </mesh>

        <group ref={bellRef}>
          <mesh position={[0, 0.16, 0]} castShadow>
            <cylinderGeometry args={[0.1, 0.22, 0.28, 16]} />
            <meshToonMaterial color={prop.active ? '#d8bc78' : '#e2e0d8'} gradientMap={toonGrad} />
          </mesh>
          <mesh position={[0, 0.16, 0]} material={outlineMat} scale={[1.08, 1.06, 1.08]}>
            <cylinderGeometry args={[0.1, 0.22, 0.28, 16]} />
          </mesh>
          <mesh position={[0, 0.46, 0]} castShadow>
            <cylinderGeometry args={[0.036, 0.028, 0.26, 10]} />
            <meshToonMaterial color="#42404d" gradientMap={toonGrad} />
          </mesh>
          <mesh position={[0, 0.6, 0]}>
            <sphereGeometry args={[0.044, 10, 10]} />
            <meshToonMaterial color="#d8d6cf" gradientMap={toonGrad} />
          </mesh>
        </group>

        {selected && (
          <mesh position={[0, 0.02, 0]} rotation={[-Math.PI / 2, 0, 0]}>
            <ringGeometry args={[0.29, 0.33, 20]} />
            <meshBasicMaterial color={ESPRESSO_INK} toneMapped={false} />
          </mesh>
        )}
      </group>
    </DraggablePropWrapper>
  );
}

/** 9. Paper-and-Ink Sky Telescope */
function TelescopeProp({ prop, selected, onTap }: SinglePropProps) {
  const tubeRef = useRef<THREE.Group>(null);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  useFrame((_, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    if (!tubeRef.current) return;
    const targetPitch = prop.active ? -0.68 : -0.34;
    tubeRef.current.rotation.x = THREE.MathUtils.damp(
      tubeRef.current.rotation.x,
      targetPitch,
      6,
      dt,
    );
  });

  return (
    <DraggablePropWrapper prop={prop} onTap={onTap}>
      <group rotation={[0, prop.rotationY, 0]}>
        <mesh position={[0, 0.012, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <circleGeometry args={[0.46, 18]} />
          <meshBasicMaterial map={shadowTex} transparent opacity={0.4} depthWrite={false} />
        </mesh>

        {[0, (Math.PI * 2) / 3, (Math.PI * 4) / 3].map((ang, i) => (
          <mesh
            key={`t_leg_${i}`}
            position={[Math.cos(ang) * 0.17, 0.42, Math.sin(ang) * 0.17]}
            rotation={[Math.sin(ang) * 0.28, -ang, Math.cos(ang) * 0.28]}
            castShadow
          >
            <cylinderGeometry args={[0.022, 0.028, 0.92, 8]} />
            <meshToonMaterial color="#d4d2cb" gradientMap={toonGrad} />
          </mesh>
        ))}

        <group ref={tubeRef} position={[0, 0.92, 0]} rotation={[-0.38, 0, 0]}>
          <mesh rotation={[Math.PI / 2, 0, 0]} castShadow>
            <cylinderGeometry args={[0.095, 0.06, 0.78, 14]} />
            <meshToonMaterial color="#e5e3dc" gradientMap={toonGrad} />
          </mesh>
          <mesh rotation={[Math.PI / 2, 0, 0]} material={outlineMat} scale={[1.12, 1.03, 1.12]}>
            <cylinderGeometry args={[0.095, 0.06, 0.78, 14]} />
          </mesh>
          <mesh position={[0, 0, 0.39]} rotation={[Math.PI / 2, 0, 0]}>
            <cylinderGeometry args={[0.086, 0.086, 0.02, 14]} />
            <meshBasicMaterial color={prop.active ? '#8caad4' : '#6a6c7a'} toneMapped={false} />
          </mesh>
        </group>

        {selected && (
          <mesh position={[0, 0.02, 0]} rotation={[-Math.PI / 2, 0, 0]}>
            <ringGeometry args={[0.38, 0.42, 20]} />
            <meshBasicMaterial color={ESPRESSO_INK} toneMapped={false} />
          </mesh>
        )}
      </group>
    </DraggablePropWrapper>
  );
}

/** 10. Quiet Soap Bubble Pot & Wand */
function BubbleWandProp({ prop, selected, onTap }: SinglePropProps) {
  const wandRef = useRef<THREE.Group>(null);
  const bubblesRef = useRef<THREE.Group>(null);
  const blowAgeRef = useRef(5);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const bubbleTex = useMemo(() => getSoapBubbleTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  useEffect(() => {
    const unsub = worldStore.subscribePropTrigger((id) => {
      if (id === prop.id) {
        blowAgeRef.current = 0;
      }
    });
    return unsub;
  }, [prop.id]);

  useFrame(({ clock }, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    const t = clock.getElapsedTime();
    if (blowAgeRef.current < 3.2) {
      blowAgeRef.current += dt;
    }

    if (wandRef.current) {
      const lift = blowAgeRef.current < 1.1 ? Math.sin((blowAgeRef.current / 1.1) * Math.PI) : 0;
      wandRef.current.position.y = 0.44 + lift * 0.34;
      wandRef.current.rotation.z = -0.14 + lift * Math.sin(t * 14) * 0.28;
    }

    if (bubblesRef.current) {
      if (blowAgeRef.current < 3.1) {
        bubblesRef.current.visible = true;
        const p = blowAgeRef.current / 3.1;
        bubblesRef.current.children.forEach((child, idx) => {
          const delay = idx * 0.08;
          const bp = Math.max(0, Math.min(1, (p - delay) / (1 - delay)));
          if (bp <= 0 || bp >= 1) {
            child.scale.setScalar(0.001);
            return;
          }
          const ang = idx * 0.95 + t * 0.8;
          const spread = 0.1 + bp * (0.55 + (idx % 3) * 0.2);
          child.position.set(
            Math.cos(ang) * spread,
            0.78 + bp * (1.7 + (idx % 3) * 0.35),
            Math.sin(ang) * spread,
          );
          const sc = Math.sin(bp * Math.PI) * (0.2 + (idx % 3) * 0.075);
          child.scale.setScalar(Math.max(0.001, sc));
        });
      } else {
        bubblesRef.current.visible = false;
      }
    }
  });

  return (
    <DraggablePropWrapper prop={prop} onTap={onTap}>
      <group rotation={[0, prop.rotationY, 0]}>
        <mesh position={[0, 0.012, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <circleGeometry args={[0.36, 18]} />
          <meshBasicMaterial map={shadowTex} transparent opacity={0.4} depthWrite={false} />
        </mesh>

        <mesh position={[0, 0.16, 0]} castShadow>
          <cylinderGeometry args={[0.17, 0.19, 0.32, 16]} />
          <meshToonMaterial color={prop.active ? '#8faeb8' : '#e2e0d9'} gradientMap={toonGrad} />
        </mesh>
        <mesh position={[0, 0.16, 0]} material={outlineMat} scale={[1.08, 1.06, 1.08]}>
          <cylinderGeometry args={[0.17, 0.19, 0.32, 16]} />
        </mesh>

        <group ref={wandRef} position={[0.04, 0.44, 0]} rotation={[0, 0, -0.14]}>
          <mesh>
            <cylinderGeometry args={[0.016, 0.018, 0.44, 8]} />
            <meshBasicMaterial color={ESPRESSO_INK} toneMapped={false} />
          </mesh>
          <mesh position={[0, 0.3, 0]}>
            <torusGeometry args={[0.095, 0.015, 8, 18]} />
            <meshBasicMaterial color={ESPRESSO_INK} toneMapped={false} />
          </mesh>
        </group>

        <group ref={bubblesRef} visible={false}>
          {[0, 1, 2, 3, 4, 5, 6, 7].map((idx) => (
            <sprite key={`bub_${idx}`} position={[0, 0.9, 0]}>
              <spriteMaterial map={bubbleTex} transparent depthWrite={false} />
            </sprite>
          ))}
        </group>

        {selected && (
          <mesh position={[0, 0.02, 0]} rotation={[-Math.PI / 2, 0, 0]}>
            <ringGeometry args={[0.28, 0.32, 20]} />
            <meshBasicMaterial color={ESPRESSO_INK} toneMapped={false} />
          </mesh>
        )}
      </group>
    </DraggablePropWrapper>
  );
}

/** 11. Minimalist Ink-Outlined Ukulele */
function UkuleleProp({ prop, selected, onTap }: SinglePropProps) {
  const bodyRef = useRef<THREE.Group>(null);
  const notesRef = useRef<THREE.Group>(null);
  const strumAgeRef = useRef(5);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const noteTex = useMemo(() => getMusicNoteTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  useEffect(() => {
    const unsub = worldStore.subscribePropTrigger((id) => {
      if (id === prop.id) {
        strumAgeRef.current = 0;
      }
    });
    return unsub;
  }, [prop.id]);

  useFrame((_, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    if (strumAgeRef.current < 2.2) {
      strumAgeRef.current += dt;
    }

    if (bodyRef.current) {
      if (strumAgeRef.current < 0.7) {
        const p = strumAgeRef.current / 0.7;
        bodyRef.current.rotation.z = Math.sin(p * Math.PI * 4) * (1 - p) * 0.16;
        bodyRef.current.position.y = Math.abs(Math.sin(p * Math.PI * 2)) * (1 - p) * 0.12;
      } else {
        bodyRef.current.rotation.z = 0;
        bodyRef.current.position.y = 0;
      }
    }

    if (notesRef.current) {
      if (strumAgeRef.current < 2.0) {
        notesRef.current.visible = true;
        const p = strumAgeRef.current / 2.0;
        notesRef.current.children.forEach((child, idx) => {
          const ang = idx * 2.1 + 0.4;
          child.position.set(
            Math.cos(ang) * (0.16 + p * 0.35),
            0.75 + p * 0.95 + idx * 0.12,
            Math.sin(ang) * (0.16 + p * 0.35),
          );
          const sc = Math.sin(p * Math.PI) * 0.28;
          child.scale.setScalar(Math.max(0.001, sc));
        });
      } else {
        notesRef.current.visible = false;
      }
    }
  });

  return (
    <DraggablePropWrapper prop={prop} onTap={onTap}>
      <group rotation={[0, prop.rotationY, 0]}>
        <mesh position={[0, 0.012, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <circleGeometry args={[0.42, 18]} />
          <meshBasicMaterial map={shadowTex} transparent opacity={0.4} depthWrite={false} />
        </mesh>

        <group ref={bodyRef}>
          <group position={[0, 0.36, 0]} rotation={[-0.26, 0, 0]}>
            <mesh position={[0, -0.09, 0]} scale={[1.05, 1.0, 0.38]} castShadow>
              <cylinderGeometry args={[0.24, 0.24, 0.28, 18]} />
              <meshToonMaterial color={prop.active ? '#d6c4ae' : '#e5e3dc'} gradientMap={toonGrad} />
            </mesh>
            <mesh position={[0, -0.09, 0]} scale={[1.11, 1.05, 0.44]} material={outlineMat}>
              <cylinderGeometry args={[0.24, 0.24, 0.28, 18]} />
            </mesh>
            <mesh position={[0, 0.14, 0]} scale={[0.82, 0.85, 0.38]} castShadow>
              <cylinderGeometry args={[0.22, 0.22, 0.28, 16]} />
              <meshToonMaterial color={prop.active ? '#d6c4ae' : '#e5e3dc'} gradientMap={toonGrad} />
            </mesh>
            <mesh position={[0, 0.06, 0.094]}>
              <circleGeometry args={[0.074, 16]} />
              <meshBasicMaterial color={ESPRESSO_INK} toneMapped={false} />
            </mesh>
            <mesh position={[0, 0.48, 0.02]} castShadow>
              <boxGeometry args={[0.084, 0.46, 0.048]} />
              <meshToonMaterial color="#4a4854" gradientMap={toonGrad} />
            </mesh>
          </group>
        </group>

        <group ref={notesRef} visible={false}>
          {[0, 1, 2].map((idx) => (
            <sprite key={`unote_${idx}`} position={[0, 0.85, 0]}>
              <spriteMaterial map={noteTex} transparent depthWrite={false} />
            </sprite>
          ))}
        </group>

        {selected && (
          <mesh position={[0, 0.02, 0]} rotation={[-Math.PI / 2, 0, 0]}>
            <ringGeometry args={[0.34, 0.38, 20]} />
            <meshBasicMaterial color={ESPRESSO_INK} toneMapped={false} />
          </mesh>
        )}
      </group>
    </DraggablePropWrapper>
  );
}

/** 12. Monochrome Rangefinder Camera on Tripod */
function StudioCameraProp({ prop, selected, onTap }: SinglePropProps) {
  const headRef = useRef<THREE.Group>(null);
  const flashRef = useRef<THREE.Mesh>(null);
  const flashAgeRef = useRef(5);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  useEffect(() => {
    const unsub = worldStore.subscribePropTrigger((id) => {
      if (id === prop.id) {
        flashAgeRef.current = 0;
      }
    });
    return unsub;
  }, [prop.id]);

  useFrame((_, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    if (flashAgeRef.current < 0.8) {
      flashAgeRef.current += dt;
    }

    if (flashRef.current) {
      if (flashAgeRef.current < 0.35) {
        const p = flashAgeRef.current / 0.35;
        flashRef.current.visible = true;
        flashRef.current.scale.setScalar(0.4 + Math.sin(p * Math.PI) * 2.1);
      } else {
        flashRef.current.visible = false;
      }
    }
    if (headRef.current) {
      const kick =
        flashAgeRef.current < 0.45
          ? Math.sin((flashAgeRef.current / 0.45) * Math.PI) * 0.14
          : 0;
      headRef.current.rotation.x = -kick;
    }
  });

  return (
    <DraggablePropWrapper prop={prop} onTap={onTap}>
      <group rotation={[0, prop.rotationY, 0]}>
        <mesh position={[0, 0.012, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <circleGeometry args={[0.42, 18]} />
          <meshBasicMaterial map={shadowTex} transparent opacity={0.4} depthWrite={false} />
        </mesh>

        {[0, (Math.PI * 2) / 3, (Math.PI * 4) / 3].map((ang, i) => (
          <mesh
            key={`c_leg_${i}`}
            position={[Math.cos(ang) * 0.14, 0.3, Math.sin(ang) * 0.14]}
            rotation={[Math.sin(ang) * 0.3, -ang, Math.cos(ang) * 0.3]}
            castShadow
          >
            <cylinderGeometry args={[0.02, 0.024, 0.66, 8]} />
            <meshToonMaterial color="#d2d0c9" gradientMap={toonGrad} />
          </mesh>
        ))}

        <group ref={headRef} position={[0, 0.68, 0]}>
          <mesh castShadow>
            <boxGeometry args={[0.4, 0.24, 0.2]} />
            <meshToonMaterial color="#e5e3dc" gradientMap={toonGrad} />
          </mesh>
          <mesh material={outlineMat} scale={[1.07, 1.1, 1.12]}>
            <boxGeometry args={[0.4, 0.24, 0.2]} />
          </mesh>
          <mesh position={[0, -0.01, 0.14]} rotation={[Math.PI / 2, 0, 0]} castShadow>
            <cylinderGeometry args={[0.092, 0.1, 0.12, 16]} />
            <meshToonMaterial color="#3c3a44" gradientMap={toonGrad} />
          </mesh>
          <mesh ref={flashRef} position={[-0.14, 0.2, 0.09]} visible={false}>
            <sphereGeometry args={[0.12, 12, 12]} />
            <meshBasicMaterial color="#ffffff" transparent opacity={0.95} toneMapped={false} />
          </mesh>
        </group>

        {selected && (
          <mesh position={[0, 0.02, 0]} rotation={[-Math.PI / 2, 0, 0]}>
            <ringGeometry args={[0.34, 0.38, 20]} />
            <meshBasicMaterial color={ESPRESSO_INK} toneMapped={false} />
          </mesh>
        )}
      </group>
    </DraggablePropWrapper>
  );
}

export function InteractiveProps() {
  const props = useWorldStore((s) => s.props);
  const selectedPropId = useWorldStore((s) => s.selectedPropId);
  const carouselEnabled = useCarouselStore().enabled;

  // Automatically clear any previously saved spawned toys (like a paper plane) out of the 3-cup shell game
  useEffect(() => {
    worldStore.relocateConflictingProps();
  }, [carouselEnabled]);

  const handleTap = (prop: WorldProp) => {
    worldStore.selectProp(prop.id);
    if (prop.kind === 'music_box') {
      worldStore.interactWithProp(prop.id, 'toggle_color', 'user');
    } else if (prop.kind === 'dice') {
      worldStore.interactWithProp(prop.id, 'roll', 'user');
    } else if (prop.kind === 'ball' || prop.kind === 'paper_plane') {
      worldStore.interactWithProp(prop.id, 'kick', 'user');
    } else if (prop.kind === 'teacup') {
      worldStore.interactWithProp(prop.id, 'sip', 'user');
    } else {
      worldStore.interactWithProp(prop.id, 'inspect', 'user');
    }
  };

  return (
    <group>
      {props.map((prop) => {
        const selected = prop.id === selectedPropId;
        switch (prop.kind) {
          case 'music_box':
            // Single permanent wooden carousel lives in SketchbookWorld; never render a duplicate prop
            return null;
          case 'dice':
            return <InkDiceProp key={prop.id} prop={prop} selected={selected} onTap={handleTap} />;
          case 'ball':
            if (carouselEnabled && prop.id === 'ball_welcome') {
              // CarouselShellCupsBallAndBlocks renders the faithful Ep 1 halftone white ball
              return null;
            }
            return <BouncyBallProp key={prop.id} prop={prop} selected={selected} onTap={handleTap} />;
          case 'paper_plane':
            return <PaperPlaneProp key={prop.id} prop={prop} selected={selected} onTap={handleTap} />;
          case 'teacup':
            return <WarmTeacupProp key={prop.id} prop={prop} selected={selected} onTap={handleTap} />;
          case 'sticky_note':
            return <StickyNoteProp key={prop.id} prop={prop} selected={selected} onTap={handleTap} />;
          case 'pinwheel':
            return <PinwheelProp key={prop.id} prop={prop} selected={selected} onTap={handleTap} />;
          case 'bell':
            return <BrassBellProp key={prop.id} prop={prop} selected={selected} onTap={handleTap} />;
          case 'telescope':
            return <TelescopeProp key={prop.id} prop={prop} selected={selected} onTap={handleTap} />;
          case 'bubble_wand':
            return <BubbleWandProp key={prop.id} prop={prop} selected={selected} onTap={handleTap} />;
          case 'ukulele':
            return <UkuleleProp key={prop.id} prop={prop} selected={selected} onTap={handleTap} />;
          case 'camera':
            return <StudioCameraProp key={prop.id} prop={prop} selected={selected} onTap={handleTap} />;
          case 'standee':
            return (
              <DraggablePropWrapper key={prop.id} prop={prop} onTap={handleTap}>
                <PaperStandee prop={{ ...prop, position: [0, 0, 0] }} selected={selected} onTap={handleTap} />
              </DraggablePropWrapper>
            );
          default:
            return null;
        }
      })}
    </group>
  );
}

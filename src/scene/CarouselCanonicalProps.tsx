import { useEffect, useMemo, useRef } from 'react';
import { useFrame, useThree, type ThreeEvent } from '@react-three/fiber';
import * as THREE from 'three';
import {
  CAROUSEL_INK,
  CAROUSEL_LANTERN_AMBER,
  createCarouselHalftoneMaterial,
  getCarouselOutlineMaterial,
  getCrayonFlowerTexture,
  getYumiAbstractPaintingTexture,
} from './carouselMaterials';
import { getSoftContactShadowTexture } from './StudioMaterials';
import {
  CAROUSEL_ANCHORS,
  CAROUSEL_STATIC_COLLIDERS,
  CAROUSEL_WALKABLE_RADIUS,
  carouselLiveRef,
  carouselStore,
  useCarouselStore,
  type CarouselViewerFlower,
} from '../store/carouselStore';
import { useWorldStore, worldStore } from '../store/worldStore';
import { worldEditStore } from '../store/worldEditStore';
import { soundEngine } from '../audio/soundEngine';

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
  const spinAngleRef = useRef(0);
  const spinVelRef = useRef(0);

  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);

  const mats = useMemo(() => {
    const whiteHalf = createCarouselHalftoneMaterial({
      color: '#eceee9',
      shadeFactor: 0.78,
      halftoneStrength: 0.72,
      dotScale: 4.0,
    });
    const benchHalf = createCarouselHalftoneMaterial({
      color: '#dfe2df',
      shadeFactor: 0.76,
      halftoneStrength: 0.74,
      dotScale: 3.9,
    });
    const redStripe = createCarouselHalftoneMaterial({
      color: '#cc3b34',
      shadeFactor: 0.80,
      halftoneStrength: 0.42,
      dotScale: 4.4,
    });
    const creamStripe = createCarouselHalftoneMaterial({
      color: '#f5f3ec',
      shadeFactor: 0.82,
      halftoneStrength: 0.48,
      dotScale: 4.4,
    });
    const woodBase = createCarouselHalftoneMaterial({
      color: '#9e7048',
      shadeFactor: 0.78,
      halftoneStrength: 0.44,
      dotScale: 4.4,
    });
    const brass = createCarouselHalftoneMaterial({
      color: '#deb854',
      shadeFactor: 0.82,
      halftoneStrength: 0.36,
      dotScale: 4.6,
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
  });

  return (
    <group name="carousel_gazebo_bench_musicbox">
      {/* Ep 8 White Halftone Octagonal Gazebo Pavilion */}
      <group position={CAROUSEL_ANCHORS.gazebo} rotation={[0, 0.36, 0]}>
        {/* Signature soft circular gazebo ground shadow disc (matching ep11_mirror & ep12_winter_world) */}
        <mesh position={[0, 0.008, 0]} rotation={[-Math.PI / 2, 0, 0]} raycast={NOOP_RAYCAST} renderOrder={2}>
          <circleGeometry args={[2.16, 40]} />
          <meshBasicMaterial color="#9aa4b4" transparent opacity={0.22} depthWrite={false} toneMapped={false} />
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
            setHover(true, 'bench · tap for yumi to sit');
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
            worldStore.speakReaction({
              text: '...a quiet place to sit.',
              mood: 'happy',
              gesture: 'sit',
              durationMs: 3600,
            });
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
            carouselSpinning ? 'mini carousel · spinning' : 'mini carousel · tap to wind',
          );
        }}
        onPointerOut={() => setHover(false)}
        onClick={(e) => {
          if (worldStore.getState().drawMode || e.delta > 6) return;
          e.stopPropagation();
          soundEngine.unlock();
          worldStore.windCarousel('user');
        }}
      >
        <mesh position={[0, 0.011, 0]} rotation={[-Math.PI / 2, 0, 0]} raycast={NOOP_RAYCAST}>
          <circleGeometry args={[0.56, 24]} />
          <meshBasicMaterial map={shadowTex} transparent opacity={0.38} depthWrite={false} />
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
      </group>
    </group>
  );
}

// ============================================================================
// 2. Ep 9 Mixed-Media 2D Crayon-Scribble Flower Cluster (ZERO Name Labels!)
//    + Halftone Watering Can (`ep09_clean_06_t4_39.png`)
// ============================================================================

function CrayonFlowerBillboard({ flower, index }: { flower: CarouselViewerFlower; index: number }) {
  const tex = useMemo(
    () => getCrayonFlowerTexture(flower.style, flower.colorHex),
    [flower.style, flower.colorHex],
  );
  const meshRef = useRef<THREE.Mesh>(null);
  const phase = useMemo(() => index * 1.37, [index]);

  useFrame(({ clock }) => {
    if (!meshRef.current) return;
    meshRef.current.rotation.z = Math.sin(clock.getElapsedTime() * 1.35 + phase) * 0.045;
  });

  const planeW = 0.62 * flower.scale;
  const planeH = flower.height;

  return (
    <mesh
      ref={meshRef}
      position={[flower.offsetX, planeH * 0.48, flower.offsetZ]}
      rotation={[0, flower.rotY, 0]}
    >
      <planeGeometry args={[planeW, planeH]} />
      <meshBasicMaterial
        map={tex}
        transparent
        alphaTest={0.14}
        side={THREE.DoubleSide}
        toneMapped={false}
      />
    </mesh>
  );
}

function CarouselCrayonGarden() {
  const viewerFlowers = useCarouselStore().viewerFlowers;
  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);

  const canMat = useMemo(
    () =>
      createCarouselHalftoneMaterial({
        color: '#e2e4e1',
        shadeFactor: 0.78,
        halftoneStrength: 0.68,
        dotScale: 4.0,
      }),
    [],
  );

  useEffect(() => () => canMat.dispose(), [canMat]);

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
        worldStore.commandWalkTo(
          CAROUSEL_ANCHORS.garden[0] + 1.45,
          CAROUSEL_ANCHORS.garden[2] - 0.15,
          false,
        );
        worldStore.speakReaction({
          text: '...another colorful flower.',
          mood: 'happy',
          gesture: 'hop',
          hearts: true,
          durationMs: 3600,
        });
      }}
    >
      {/* Organic mixed-media crayon-scribble flowers growing directly out of the disc (zero boxes, zero names!) */}
      {viewerFlowers.map((fl, idx) => (
        <CrayonFlowerBillboard key={fl.id} flower={fl} index={idx} />
      ))}

      {/* Cute Halftone Watering Can sitting beside the flower patch (`ep09_clean_06_t4_39.png`) */}
      <group position={[0.92, 0, 0.42]} rotation={[0, -0.65, 0]}>
        <mesh position={[0, 0.01, 0]} rotation={[-Math.PI / 2, 0, 0]} raycast={NOOP_RAYCAST}>
          <circleGeometry args={[0.26, 16]} />
          <meshBasicMaterial map={shadowTex} transparent opacity={0.36} depthWrite={false} />
        </mesh>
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
      </group>
    </group>
  );
}

// ============================================================================
// 3. Ep 6 Interactive Ground Ink 3x3 Tic-Tac-Toe + Ep 5 Persistent White-Paper Easel
// ============================================================================

function CarouselEaselAndTicTacToe() {
  const ticTacToe = useCarouselStore().ticTacToe;
  const customEaselDataUrl = useCarouselStore().customEaselDataUrl;
  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);
  const defaultPaintingTex = useMemo(() => getYumiAbstractPaintingTexture(), []);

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
        dotScale: 4.0,
      }),
    [],
  );

  useEffect(() => () => woodMat.dispose(), [woodMat]);

  const tttTex = useMemo(() => {
    const size = 512;
    const c = document.createElement('canvas');
    c.width = size;
    c.height = size;
    const ctx = c.getContext('2d');
    if (ctx) {
      ctx.clearRect(0, 0, size, size);
      ctx.strokeStyle = CAROUSEL_INK;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.lineWidth = 9;

      const drawLine = (x1: number, y1: number, x2: number, y2: number) => {
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.quadraticCurveTo((x1 + x2) * 0.5 + 4, (y1 + y2) * 0.5 - 3, x2, y2);
        ctx.stroke();
      };

      drawLine(176, 38, 170, 474);
      drawLine(338, 42, 344, 470);
      drawLine(40, 174, 474, 170);
      drawLine(44, 338, 470, 344);

      for (let i = 0; i < 9; i++) {
        const mark = ticTacToe.board[i];
        if (!mark) continue;
        const col = i % 3;
        const row = Math.floor(i / 3);
        const cx = 92 + col * 164;
        const cy = 92 + row * 164;
        ctx.lineWidth = 10;
        if (mark === 'X') {
          drawLine(cx - 40, cy - 42, cx + 40, cy + 40);
          drawLine(cx + 38, cy - 40, cx - 42, cy + 38);
        } else {
          ctx.beginPath();
          ctx.ellipse(cx, cy, 42, 38, 0.14, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
    }
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.needsUpdate = true;
    return tex;
  }, [ticTacToe.board]);

  useEffect(() => () => tttTex.dispose(), [tttTex]);

  const handleBoardClick = (e: ThreeEvent<MouseEvent>) => {
    if (worldStore.getState().drawMode || e.delta > 6 || !e.uv) return;
    e.stopPropagation();
    soundEngine.unlock();
    const col = Math.min(2, Math.max(0, Math.floor(e.uv.x * 3)));
    const row = Math.min(2, Math.max(0, Math.floor((1 - e.uv.y) * 3)));
    const idx = row * 3 + col;
    const res = carouselStore.playTicTacToeCell(idx);
    if (!res.accepted) return;
    soundEngine.playPaperPop();
    worldStore.anim.lookTarget = [
      CAROUSEL_ANCHORS.ticTacToe[0],
      0.1,
      CAROUSEL_ANCHORS.ticTacToe[2],
    ];
    if (res.winner === 'draw') {
      worldStore.speakReaction({
        text: 'then we both won.',
        mood: 'happy',
        gesture: 'tilt',
        hearts: true,
        durationMs: 4200,
      });
    } else if (res.winner === 'O') {
      worldStore.speakReaction({
        text: 'oh. three in a row.',
        mood: 'happy',
        gesture: 'hop',
        hearts: true,
        durationMs: 4000,
      });
    } else if (res.winner === 'X') {
      worldStore.speakReaction({
        text: 'you beat me... again.',
        mood: 'annoyed',
        gesture: 'tilt',
        durationMs: 4000,
      });
    } else {
      worldStore.speakReaction({
        text: 'my turn.',
        mood: 'curious',
        gesture: 'tilt',
        durationMs: 2600,
      });
    }
  };

  return (
    <group name="carousel_easel_and_ttt">
      {/* Ground 3x3 Ink Tic-Tac-Toe Grid (Ep 6) */}
      <mesh
        position={[CAROUSEL_ANCHORS.ticTacToe[0], 0.015, CAROUSEL_ANCHORS.ticTacToe[2]]}
        rotation={[-Math.PI / 2, 0, 0.14]}
        onPointerOver={(e) => {
          e.stopPropagation();
          setHover(true, 'tic-tac-toe · tap a square to play');
        }}
        onPointerOut={() => setHover(false)}
        onClick={handleBoardClick}
      >
        <planeGeometry args={[1.65, 1.65]} />
        <meshBasicMaterial map={tttTex} transparent depthWrite={false} toneMapped={false} />
      </mesh>

      {/* Ep 5 Minimalist 3-Legged Halftone Easel holding Yumi's abstract black-ink painting */}
      <group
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
          <mesh position={[0, 0, 0.023]}>
            <planeGeometry args={[0.9, 0.9]} />
            <meshBasicMaterial
              map={customEaselTex ? undefined : defaultPaintingTex}
              color="#faf9f5"
              toneMapped={false}
            />
          </mesh>
          {customEaselTex && (
            <mesh position={[0, 0, 0.026]}>
              <planeGeometry args={[0.9, 0.9]} />
              <meshBasicMaterial
                map={customEaselTex}
                transparent
                depthWrite={false}
                toneMapped={false}
              />
            </mesh>
          )}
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
function getPinnedNoteTexture(handle: string): THREE.CanvasTexture {
  const cached = treeNoteCache.get(handle);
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
    ctx.font = 'italic 600 22px "IBM Plex Mono", ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(handle, 128, 102);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  treeNoteCache.set(handle, tex);
  return tex;
}

function CarouselHalftonePineTree() {
  const treeNotes = useCarouselStore().treeNotes;
  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);

  const { pineMat, trunkMat, tierGeos } = useMemo(() => {
    const pMat = createCarouselHalftoneMaterial({
      color: '#ebedea',
      shadeFactor: 0.78,
      halftoneStrength: 0.76,
      dotScale: 4.0,
    });
    const tMat = createCarouselHalftoneMaterial({
      color: '#cfd2cf',
      shadeFactor: 0.74,
      halftoneStrength: 0.72,
      dotScale: 3.8,
    });
    // Taller, sleeker evergreen proportions matching ep12_winter_world.png & ep12_07_t3_55.png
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
        setHover(true, 'winter pine tree · viewer notes');
      }}
      onPointerOut={() => setHover(false)}
      onClick={(e) => {
        if (worldStore.getState().drawMode || e.delta > 6) return;
        e.stopPropagation();
        soundEngine.unlock();
        soundEngine.playPaperPop();
        worldStore.anim.lookTarget = [CAROUSEL_ANCHORS.pineTree[0], 1.5, CAROUSEL_ANCHORS.pineTree[2]];
        worldStore.speakReaction({
          text: "they're all here.",
          mood: 'happy',
          gesture: 'tilt',
          hearts: true,
          durationMs: 4000,
        });
      }}
    >
      {/* Ground Contact Shadow */}
      <mesh position={[0, 0.01, 0]} rotation={[-Math.PI / 2, 0, 0]} raycast={NOOP_RAYCAST}>
        <circleGeometry args={[1.38, 28]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.34} depthWrite={false} />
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
  const mirrorPlaneRef = useRef<THREE.Mesh>(null);
  const mirrorRootRef = useRef<THREE.Group>(null);
  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);

  const frameMat = useMemo(
    () =>
      createCarouselHalftoneMaterial({
        color: '#e6e8e6',
        shadeFactor: 0.78,
        halftoneStrength: 0.68,
        dotScale: 4.0,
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

  // Zero-GC real-time planar mirror pass each frame
  useFrame(() => {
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
        setHover(true, 'mirror · tap for yumi to look');
      }}
      onPointerOut={() => setHover(false)}
      onClick={(e) => {
        if (worldStore.getState().drawMode || e.delta > 6) return;
        e.stopPropagation();
        soundEngine.unlock();
        soundEngine.playPaperPop();
        const seq = carouselStore.bumpMirrorInspect();
        const line = MIRROR_TEST_LINES[(seq - 1) % MIRROR_TEST_LINES.length];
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
        worldStore.speakReaction({
          text: line,
          mood: seq % 2 === 1 ? 'confused' : 'annoyed',
          gesture: 'tilt',
          durationMs: 4200,
        });
      }}
    >
      {/* Contact Shadow */}
      <mesh position={[0, 0.01, 0]} rotation={[-Math.PI / 2, 0, 0]} raycast={NOOP_RAYCAST}>
        <circleGeometry args={[0.85, 22]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.32} depthWrite={false} />
      </mesh>

      {/* Live Planar Mirror Glass Surface */}
      <mesh ref={mirrorPlaneRef} position={[0, 1.14, 0.045]} material={mirrorMat}>
        <planeGeometry args={[1.04, 1.98]} />
      </mesh>

      {/* Thin Sleek White Halftone Frame matching ep11_mirror.png */}
      <mesh position={[0, 1.14, 0]} material={frameMat} castShadow receiveShadow>
        <boxGeometry args={[1.14, 2.08, 0.068]} />
      </mesh>
      <mesh position={[0, 1.14, 0]} scale={[1.04, 1.022, 1.14]} material={outlineMat}>
        <boxGeometry args={[1.14, 2.08, 0.068]} />
      </mesh>

      {/* Twin Bottom Stand Feet (exact match to ep11_mirror.png!) */}
      {[-0.44, 0.44].map((fx, i) => (
        <group key={`mf_${i}`} position={[fx, 0.04, 0.04]}>
          <mesh material={frameMat} castShadow>
            <boxGeometry args={[0.1, 0.08, 0.36]} />
          </mesh>
          <mesh material={outlineMat} scale={[1.22, 1.25, 1.08]}>
            <boxGeometry args={[0.1, 0.08, 0.36]} />
          </mesh>
        </group>
      ))}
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
        dotScale: 4.5,
      }),
    [],
  );

  useEffect(() => () => metalMat.dispose(), [metalMat]);

  useFrame(({ clock }) => {
    const t = clock.getElapsedTime();
    let lx = CAROUSEL_ANCHORS.lantern[0];
    let ly = 0.0;
    let lz = CAROUSEL_ANCHORS.lantern[2];

    if (carried) {
      const [hx, hy, hz] = worldStore.anim.handPerchWorldPos;
      lx = hx;
      ly = Math.max(0.18, hy - 0.16);
      lz = hz;
    }

    if (groupRef.current) {
      groupRef.current.position.set(lx, ly, lz);
      groupRef.current.rotation.z = carried ? Math.sin(t * 2.6) * 0.08 : 0;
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
        worldStore.togglePortableLantern('toggle_carry');
      }}
    >
      {!carried && (
        <mesh position={[0, 0.011, 0]} rotation={[-Math.PI / 2, 0, 0]} raycast={NOOP_RAYCAST}>
          <circleGeometry args={[0.36, 18]} />
          <meshBasicMaterial map={shadowTex} transparent opacity={0.34} depthWrite={false} />
        </mesh>
      )}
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
  );
}

// ============================================================================
// 7. Ep 4 Halftone Mailbox -> Triggers Tilted Handwritten `!mail` Postcard
// ============================================================================

function CarouselMailbox() {
  const activeMail = useCarouselStore().activeMailCard;
  const flagRef = useRef<THREE.Group>(null);
  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);

  const bodyMat = useMemo(
    () =>
      createCarouselHalftoneMaterial({
        color: '#e6e8e5',
        shadeFactor: 0.78,
        halftoneStrength: 0.72,
        dotScale: 4.0,
      }),
    [],
  );
  const flagMat = useMemo(
    () =>
      createCarouselHalftoneMaterial({
        color: '#c94343',
        shadeFactor: 0.82,
        halftoneStrength: 0.32,
        dotScale: 4.5,
      }),
    [],
  );

  useEffect(() => {
    return () => {
      bodyMat.dispose();
      flagMat.dispose();
    };
  }, [bodyMat, flagMat]);

  useFrame((_, rawDelta) => {
    if (!flagRef.current) return;
    const targetRot = activeMail ? 0 : -1.1;
    flagRef.current.rotation.x += (targetRot - flagRef.current.rotation.x) * Math.min(1, rawDelta * 8);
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
        worldStore.speakReaction({
          text: `...a letter from ${card.author.toLowerCase()}.`,
          mood: 'curious',
          gesture: 'tilt',
          durationMs: 4200,
        });
      }}
    >
      <mesh position={[0, 0.01, 0]} rotation={[-Math.PI / 2, 0, 0]} raycast={NOOP_RAYCAST}>
        <circleGeometry args={[0.38, 18]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.34} depthWrite={false} />
      </mesh>
      <mesh position={[0, 0.56, 0]} material={bodyMat} castShadow>
        <boxGeometry args={[0.1, 1.12, 0.1]} />
      </mesh>
      <mesh position={[0, 0.56, 0]} scale={[1.28, 1.02, 1.28]} material={outlineMat}>
        <boxGeometry args={[0.1, 1.12, 0.1]} />
      </mesh>
      <mesh position={[0, 1.14, 0]} material={bodyMat} castShadow>
        <boxGeometry args={[0.34, 0.24, 0.56]} />
      </mesh>
      <mesh position={[0, 1.14, 0]} scale={[1.09, 1.12, 1.06]} material={outlineMat}>
        <boxGeometry args={[0.34, 0.24, 0.56]} />
      </mesh>
      <mesh position={[0, 1.26, 0]} rotation={[Math.PI / 2, 0, 0]} material={bodyMat} castShadow>
        <cylinderGeometry args={[0.17, 0.17, 0.56, 12, 1, false, 0, Math.PI]} />
      </mesh>
      <group ref={flagRef} position={[0.19, 1.16, 0.1]}>
        <mesh position={[0, 0.1, 0]} material={flagMat}>
          <boxGeometry args={[0.025, 0.22, 0.04]} />
        </mesh>
        <mesh position={[0, 0.2, 0.04]} material={flagMat}>
          <boxGeometry args={[0.025, 0.07, 0.11]} />
        </mesh>
      </group>
    </group>
  );
}

// ============================================================================
// 8. REAL 3D PROP PHYSICS: 3-Cup Shell Game (with Curved Swaps & Levitation Cheat!)
//    + Rigid-Body Rolling/Bouncing Halftone Ball + Stacked Halftone Cubes
// ============================================================================

const CUP_OFFSETS: ReadonlyArray<number> = [-0.66, 0, 0.66];
const CUP_SWAPS: ReadonlyArray<[number, number]> = [
  [0, 1],
  [1, 2],
  [0, 2],
  [2, 1],
  [1, 0],
];

function CarouselShellCupsBallAndBlocks() {
  const shellGame = useCarouselStore().shellGame;
  const cupRefs = useRef<(THREE.Group | null)[]>([null, null, null]);
  const cupShadowRefs = useRef<(THREE.Mesh | null)[]>([null, null, null]);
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

  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);

  const { cupMat, ballMat, blockMat, blockGeo, blockEdgesGeo, edgeMat } = useMemo(() => {
    const cMat = createCarouselHalftoneMaterial({
      color: '#e8eae7',
      shadeFactor: 0.78,
      halftoneStrength: 0.72,
      dotScale: 4.0,
    });
    const bMat = createCarouselHalftoneMaterial({
      color: '#eef0ed',
      shadeFactor: 0.80,
      halftoneStrength: 0.68,
      dotScale: 4.0,
    });
    const kMat = createCarouselHalftoneMaterial({
      color: '#dfe2df',
      shadeFactor: 0.76,
      halftoneStrength: 0.74,
      dotScale: 3.8,
    });
    const kGeo = new THREE.BoxGeometry(0.36, 0.36, 0.36);
    const kEdges = new THREE.EdgesGeometry(kGeo);
    const eMat = new THREE.LineBasicMaterial({ color: CAROUSEL_INK, toneMapped: false });
    return {
      cupMat: cMat,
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
      ballMat.dispose();
      blockMat.dispose();
      blockGeo.dispose();
      blockEdgesGeo.dispose();
      edgeMat.dispose();
    };
  }, [cupMat, ballMat, blockMat, blockGeo, blockEdgesGeo, edgeMat]);

  useFrame(({ clock }, rawDelta) => {
    const dt = Math.min(rawDelta, 0.05);
    const t = clock.getElapsedTime();

    // --- A. 3-Cup Shell Game Curved-Arc Swap Physics & Cheat Levitation ---
    if (shellGame.shuffleSeq !== lastShuffleSeqRef.current) {
      lastShuffleSeqRef.current = shellGame.shuffleSeq;
      shuffleTimerRef.current = 0;
      cupOrderRef.current = [0, 1, 2];
    }

    const totalShuffleDur = 2.0; // 5 crisp 0.40s curved arc swaps
    if (shellGame.phase === 'shuffling') {
      shuffleTimerRef.current += dt;
      const swapDur = totalShuffleDur / CUP_SWAPS.length;
      const swapIdx = Math.min(CUP_SWAPS.length - 1, Math.floor(shuffleTimerRef.current / swapDur));
      const localU = Math.min(1, (shuffleTimerRef.current - swapIdx * swapDur) / swapDur);
      const easeU = localU * localU * (3 - 2 * localU);

      // Compute starting order before swapIdx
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
        g.rotation.z = 0;
        const sh = cupShadowRefs.current[i];
        if (sh) {
          sh.position.set(x, 0.011, z);
          sh.scale.setScalar(1);
        }
      }

      if (shuffleTimerRef.current >= totalShuffleDur) {
        // Commit final order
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
        // Exact Short "Cheater" cup levitation (`0.88m` float with gentle eerie bob!)
        const targetY = isCheatingLevitate
          ? 0.88 + Math.sin(t * 4.8) * 0.07
          : isLifted
            ? 0.44
            : 0;
        const targetRotZ = isCheatingLevitate
          ? Math.sin(t * 3.8) * 0.16
          : isLifted
            ? 0.14
            : 0;
        const ease = 1 - Math.exp(-9.5 * dt);
        g.position.x += (targetX - g.position.x) * ease;
        g.position.y += (targetY - g.position.y) * ease;
        g.position.z += (0 - g.position.z) * ease;
        g.rotation.z += (targetRotZ - g.rotation.z) * ease;

        const sh = cupShadowRefs.current[i];
        if (sh) {
          sh.position.set(g.position.x, 0.011, g.position.z);
          const sScale = Math.max(0.55, 1 - g.position.y * 0.38);
          sh.scale.setScalar(sScale);
        }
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

    // --- B. Full 3D Rigid-Body Rolling & Bouncing Physics for Ep 1 Halftone White Ball ---
    const bp = ballPosRef.current;
    const bv = ballVelRef.current;
    const anim = worldStore.anim;
    const ballR = 0.25;

    if (anim.ballKickSeq !== lastKickSeqRef.current) {
      lastKickSeqRef.current = anim.ballKickSeq;
      bv.set(anim.ballKickVel[0], anim.ballKickVel[1], anim.ballKickVel[2]);
    }

    if (bv.lengthSq() > 0.0008 || bp.y > ballR + 0.004) {
      bv.y -= 14.5 * dt;
      bp.x += bv.x * dt;
      bp.y += bv.y * dt;
      bp.z += bv.z * dt;

      // Ground bounce + rolling friction
      if (bp.y <= ballR) {
        bp.y = ballR;
        if (Math.abs(bv.y) > 0.72) {
          bv.y = -bv.y * 0.62;
          soundEngine.playPaperPop();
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

      // Bounce cleanly off static props & Yumi!
      for (let c = 0; c < CAROUSEL_STATIC_COLLIDERS.length; c++) {
        const col = CAROUSEL_STATIC_COLLIDERS[c];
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

      // Yumi soft bump collision
      const mdx = bp.x - anim.position[0];
      const mdz = bp.z - anim.position[2];
      const md = Math.hypot(mdx, mdz);
      if (md < 0.62 && md > 0.001 && bp.y < 1.1) {
        const nx = mdx / md;
        const nz = mdz / md;
        bp.x = anim.position[0] + nx * 0.62;
        bp.z = anim.position[2] + nz * 0.62;
        const vn = bv.x * nx + bv.z * nz;
        if (vn < 0) {
          bv.x -= 1.55 * vn * nx;
          bv.z -= 1.55 * vn * nz;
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

    if (ballRootRef.current) {
      ballRootRef.current.position.set(bp.x, 0, bp.z);
    }
    if (ballMeshRef.current) {
      ballMeshRef.current.position.y = bp.y;
    }
    if (ballShadowRef.current) {
      const lift = Math.max(0, bp.y - ballR);
      const sc = Math.max(0.45, 1.0 - lift * 0.25);
      ballShadowRef.current.scale.setScalar(sc);
    }
    if (!anim.ballWorldPos) {
      anim.ballWorldPos = [bp.x, bp.y, bp.z];
    } else {
      anim.ballWorldPos[0] = bp.x;
      anim.ballWorldPos[1] = bp.y;
      anim.ballWorldPos[2] = bp.z;
    }
  });

  const handleCupTap = (cupIndex: number, e: ThreeEvent<MouseEvent>) => {
    if (worldStore.getState().drawMode || e.delta > 6) return;
    e.stopPropagation();
    soundEngine.unlock();
    soundEngine.playPaperPop();

    if (shellGame.phase === 'idle' || shellGame.phase === 'revealed') {
      carouselStore.startShellGame();
      worldStore.commandWalkTo(
        CAROUSEL_ANCHORS.shellCups[0] - 0.72,
        CAROUSEL_ANCHORS.shellCups[2] - 0.62,
        false,
      );
      worldStore.speakReaction({
        text: '...watch closely. which cup has it?',
        mood: 'smug',
        gesture: 'tilt',
        durationMs: 3800,
      });
      return;
    }

    if (shellGame.phase === 'picking') {
      // 30% chance Yumi playfully cheats by levitating the cup (Short "Cheater"!)
      const cheat = Math.random() < 0.3;
      const result = carouselStore.pickShellCup(cupIndex, cheat);
      if (result === 'yumi_cheated') {
        carouselStore.triggerYumiDizzy(3800);
        worldStore.speakReaction({
          text: "...what? i didn't move it.",
          mood: 'smug',
          gesture: 'shrug',
          durationMs: 4200,
        });
      } else if (result === 'won') {
        worldStore.speakReaction({
          text: 'oh. you found it.',
          mood: 'happy',
          gesture: 'hop',
          hearts: true,
          durationMs: 3800,
        });
      } else {
        worldStore.speakReaction({
          text: 'nope. wrong cup.',
          mood: 'smug',
          gesture: 'tilt',
          durationMs: 3500,
        });
      }
    }
  };

  return (
    <group name="carousel_cups_ball_blocks">
      {/* Ep 10 / Short "Cheater" 3 Inverted Halftone Cups */}
      <group position={CAROUSEL_ANCHORS.shellCups} rotation={[0, -0.35, 0]}>
        {[0, 1, 2].map((idx) => (
          <group key={`cupwrap_${idx}`}>
            <mesh
              ref={(el) => {
                cupShadowRefs.current[idx] = el;
              }}
              position={[CUP_OFFSETS[idx], 0.011, 0]}
              rotation={[-Math.PI / 2, 0, 0]}
              raycast={NOOP_RAYCAST}
            >
              <circleGeometry args={[0.31, 18]} />
              <meshBasicMaterial map={shadowTex} transparent opacity={0.34} depthWrite={false} />
            </mesh>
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
              <mesh position={[0, 0.22, 0]} material={cupMat} castShadow receiveShadow>
                <cylinderGeometry args={[0.165, 0.245, 0.44, 16]} />
              </mesh>
              <mesh position={[0, 0.22, 0]} scale={[1.075, 1.045, 1.075]} material={outlineMat}>
                <cylinderGeometry args={[0.165, 0.245, 0.44, 16]} />
              </mesh>
            </group>
          </group>
        ))}

        {/* Small white ball hidden beneath one cup */}
        <mesh ref={hiddenBallRef} position={[0, 0.095, 0]} visible={false} material={ballMat}>
          <sphereGeometry args={[0.095, 12, 10]} />
        </mesh>
      </group>

      {/* Ep 1 Iconic Halftone White Ball ("it is the ball.") with Full 3D Rigid-Body Physics */}
      <group
        ref={ballRootRef}
        position={[CAROUSEL_ANCHORS.ball[0], 0, CAROUSEL_ANCHORS.ball[2]]}
        onPointerOver={(e) => {
          e.stopPropagation();
          setHover(true, 'the ball · tap to roll');
        }}
        onPointerOut={() => setHover(false)}
        onClick={(e) => {
          if (worldStore.getState().drawMode || e.delta > 6) return;
          e.stopPropagation();
          soundEngine.unlock();
          soundEngine.playPaperPop();
          const ang = Math.atan2(
            ballPosRef.current.z - worldStore.anim.position[2],
            ballPosRef.current.x - worldStore.anim.position[0],
          ) + (Math.random() - 0.5) * 0.7;
          ballVelRef.current.set(Math.cos(ang) * 4.4, 3.4, Math.sin(ang) * 4.4);
          worldStore.anim.lookTarget = [ballPosRef.current.x, 0.28, ballPosRef.current.z];
          worldStore.speakReaction({
            text: 'it is the ball.',
            mood: 'curious',
            gesture: 'tilt',
            durationMs: 3200,
          });
        }}
      >
        <mesh
          ref={ballShadowRef}
          position={[0, 0.011, 0]}
          rotation={[-Math.PI / 2, 0, 0]}
          raycast={NOOP_RAYCAST}
        >
          <circleGeometry args={[0.34, 18]} />
          <meshBasicMaterial map={shadowTex} transparent opacity={0.36} depthWrite={false} />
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

      {/* Ep 3 / Ep 8 Stacked Monochrome Halftone Cubes (`ep08_05.png`) */}
      <group
        position={CAROUSEL_ANCHORS.blocks}
        onPointerOver={(e) => {
          e.stopPropagation();
          setHover(true, 'halftone blocks · tap to drop one');
        }}
        onPointerOut={() => setHover(false)}
        onClick={(e) => {
          if (worldStore.getState().drawMode || e.delta > 6) return;
          e.stopPropagation();
          soundEngine.unlock();
          worldStore.dropPhysicsBlock(true);
        }}
      >
        {[
          { pos: [0, 0.18, 0] as [number, number, number], rot: 0.14 },
          { pos: [0.4, 0.18, 0.1] as [number, number, number], rot: -0.22 },
          { pos: [0.02, 0.54, -0.02] as [number, number, number], rot: -0.08 },
        ].map((b, idx) => (
          <group key={`cblk_${idx}`} position={b.pos} rotation={[0, b.rot, 0]}>
            <mesh geometry={blockGeo} material={blockMat} castShadow receiveShadow />
            <mesh geometry={blockGeo} material={outlineMat} scale={[1.07, 1.07, 1.07]} />
            <lineSegments geometry={blockEdgesGeo} material={edgeMat} />
          </group>
        ))}
      </group>
    </group>
  );
}

// Unused helper export reference guard
void _upAxis;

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
    </group>
  );
}

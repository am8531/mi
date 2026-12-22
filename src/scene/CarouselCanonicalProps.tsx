import { useEffect, useMemo, useRef } from 'react';
import { useFrame, type ThreeEvent } from '@react-three/fiber';
import * as THREE from 'three';
import { Reflector } from 'three/examples/jsm/objects/Reflector.js';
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
  carouselLiveRef,
  carouselStore,
  useCarouselStore,
  type CarouselViewerFlower,
} from '../store/carouselStore';
import { useWorldStore, worldStore } from '../store/worldStore';
import { worldEditStore } from '../store/worldEditStore';
import { soundEngine } from '../audio/soundEngine';

const NOOP_RAYCAST: THREE.Object3D['raycast'] = () => {};

function setHover(active: boolean, label?: string) {
  if (typeof document === 'undefined') return;
  if (active && (worldStore.getState().drawMode || worldEditStore.isEditMode())) return;
  document.body.style.cursor = active ? 'pointer' : 'auto';
  worldStore.setHoveredLabel(active && label ? label : null);
}

// ============================================================================
// 1. Ep 8 Octagonal Carousel Gazebo + Ep 4 Slatted Bench + Ep 6 Mini Carousel
// ============================================================================

function CarouselGazeboBenchAndMusicBox() {
  const carouselSpinning = useWorldStore((s) => s.carouselSpinning);
  const carouselWinding = useWorldStore((s) => s.carouselWinding);
  const carouselEnergy = useWorldStore((s) => s.carouselEnergy);

  const rotorRef = useRef<THREE.Group>(null);
  const horseRefs = useRef<(THREE.Group | null)[]>([]);
  const spinAngleRef = useRef(0);

  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);

  const mats = useMemo(() => {
    const whiteHalf = createCarouselHalftoneMaterial({
      color: '#f2f2ef',
      shadeFactor: 0.84,
      halftoneStrength: 0.48,
      dotScale: 5.0,
    });
    const benchHalf = createCarouselHalftoneMaterial({
      color: '#e5e5e2',
      shadeFactor: 0.8,
      halftoneStrength: 0.54,
      dotScale: 4.8,
    });
    const redStripe = createCarouselHalftoneMaterial({
      color: '#c93a32',
      shadeFactor: 0.82,
      halftoneStrength: 0.35,
      dotScale: 5.2,
    });
    const creamStripe = createCarouselHalftoneMaterial({
      color: '#f8f6ef',
      shadeFactor: 0.86,
      halftoneStrength: 0.32,
      dotScale: 5.2,
    });
    const woodBase = createCarouselHalftoneMaterial({
      color: '#9e754c',
      shadeFactor: 0.8,
      halftoneStrength: 0.38,
      dotScale: 5.0,
    });
    const brass = createCarouselHalftoneMaterial({
      color: '#d8b45c',
      shadeFactor: 0.82,
      halftoneStrength: 0.3,
      dotScale: 5.0,
    });
    const horse = createCarouselHalftoneMaterial({
      color: '#f6f3ec',
      shadeFactor: 0.84,
      halftoneStrength: 0.35,
      dotScale: 5.0,
    });
    return { whiteHalf, benchHalf, redStripe, creamStripe, woodBase, brass, horse };
  }, []);

  useEffect(() => {
    return () => {
      Object.values(mats).forEach((m) => m.dispose());
    };
  }, [mats]);

  const pillars = useMemo(
    () =>
      Array.from({ length: 8 }, (_, i) => {
        const ang = (i / 8) * Math.PI * 2 + Math.PI / 8;
        return { x: Math.cos(ang) * 1.92, z: Math.sin(ang) * 1.92 };
      }),
    [],
  );

  // Iconic Ep 8–12 circular white pom-pom discs ringing the octagonal eaves
  const pomPoms = useMemo(
    () =>
      Array.from({ length: 16 }, (_, i) => {
        const ang = (i / 16) * Math.PI * 2;
        return {
          x: Math.cos(ang) * 2.28,
          z: Math.sin(ang) * 2.28,
          rotY: -ang + Math.PI / 2,
        };
      }),
    [],
  );

  const wedges = useMemo(() => Array.from({ length: 12 }, (_, i) => i), []);
  const horses = useMemo(() => [0, 1, 2, 3], []);

  useFrame(({ clock }, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    const t = clock.getElapsedTime();
    if (rotorRef.current) {
      const speed = carouselSpinning
        ? 0.45 + carouselEnergy * 1.85
        : carouselWinding
          ? 0.32
          : 0.14; // gentle ambient idle creep when resting
      spinAngleRef.current += dt * speed;
      rotorRef.current.rotation.y = spinAngleRef.current;
    }
    for (let i = 0; i < 4; i++) {
      const hg = horseRefs.current[i];
      if (!hg) continue;
      const amp = carouselSpinning ? 0.045 : 0.008;
      hg.position.y = 0.33 + Math.sin(t * 4.0 + i * Math.PI * 0.5) * amp;
    }
  });

  return (
    <group
      name="carousel_gazebo_nook"
      position={CAROUSEL_ANCHORS.gazebo}
      rotation={[0, 0.42, 0]}
    >
      {/* Signature soft circular ground shade under the octagonal pavilion */}
      <mesh position={[0, 0.009, 0]} rotation={[-Math.PI / 2, 0, 0]} raycast={NOOP_RAYCAST}>
        <circleGeometry args={[2.32, 36]} />
        <meshBasicMaterial color="#c8cbd0" transparent opacity={0.32} depthWrite={false} toneMapped={false} />
      </mesh>

      {/* 8 Slender White Halftone Pillars */}
      {pillars.map((p, idx) => (
        <group key={`gz_p_${idx}`} position={[p.x, 0, p.z]}>
          <mesh position={[0, 1.32, 0]} material={mats.whiteHalf} castShadow>
            <cylinderGeometry args={[0.058, 0.062, 2.64, 8]} />
          </mesh>
          <mesh position={[0, 1.32, 0]} scale={[1.28, 1.01, 1.28]} material={outlineMat}>
            <cylinderGeometry args={[0.058, 0.062, 2.64, 8]} />
          </mesh>
        </group>
      ))}

      {/* Upper Octagonal Eave Ring */}
      <mesh position={[0, 2.64, 0]} material={mats.whiteHalf}>
        <cylinderGeometry args={[2.16, 2.16, 0.09, 8]} />
      </mesh>
      <mesh position={[0, 2.64, 0]} scale={[1.02, 1.38, 1.02]} material={outlineMat}>
        <cylinderGeometry args={[2.16, 2.16, 0.09, 8]} />
      </mesh>

      {/* Faceted White Halftone Conical Roof */}
      <mesh position={[0, 3.12, 0]} material={mats.whiteHalf} castShadow>
        <coneGeometry args={[2.38, 0.96, 8]} />
      </mesh>
      <mesh position={[0, 3.12, 0]} scale={[1.022, 1.03, 1.022]} material={outlineMat}>
        <coneGeometry args={[2.38, 0.96, 8]} />
      </mesh>

      {/* Roof Finial Ball */}
      <mesh position={[0, 3.64, 0]} material={mats.whiteHalf}>
        <sphereGeometry args={[0.11, 10, 8]} />
      </mesh>
      <mesh position={[0, 3.64, 0]} scale={1.2} material={outlineMat}>
        <sphereGeometry args={[0.11, 10, 8]} />
      </mesh>

      {/* 16 Signature Circular White Pom-Pom Scallop Discs Along the Eaves */}
      {pomPoms.map((pm, idx) => (
        <group key={`gz_pom_${idx}`} position={[pm.x, 2.58, pm.z]} rotation={[0, pm.rotY, 0]}>
          <mesh rotation={[Math.PI / 2, 0, 0]} material={mats.whiteHalf}>
            <cylinderGeometry args={[0.18, 0.18, 0.05, 14]} />
          </mesh>
          <mesh rotation={[Math.PI / 2, 0, 0]} scale={[1.1, 1.4, 1.1]} material={outlineMat}>
            <cylinderGeometry args={[0.18, 0.18, 0.05, 14]} />
          </mesh>
        </group>
      ))}

      {/* Ep 4 Slatted Halftone Park Bench Centered Inside Gazebo */}
      <group
        position={[0, 0, -0.05]}
        onPointerOver={(e) => {
          e.stopPropagation();
          setHover(true, 'bench · invite yumi to sit');
        }}
        onPointerOut={() => setHover(false)}
        onClick={(e) => {
          if (worldStore.getState().drawMode || e.delta > 6) return;
          e.stopPropagation();
          soundEngine.unlock();
          worldStore.commandWalkTo(
            CAROUSEL_ANCHORS.benchSeat[0],
            CAROUSEL_ANCHORS.benchSeat[2],
            true,
          );
        }}
      >
        {[-0.17, 0.0, 0.17].map((zOff, i) => (
          <group key={`b_seat_${i}`} position={[0, 0.48, zOff]}>
            <mesh material={mats.benchHalf} castShadow receiveShadow>
              <boxGeometry args={[2.0, 0.065, 0.14]} />
            </mesh>
            <mesh material={outlineMat} scale={[1.015, 1.24, 1.14]}>
              <boxGeometry args={[2.0, 0.065, 0.14]} />
            </mesh>
          </group>
        ))}
        {[0.78, 0.98].map((yOff, i) => (
          <group key={`b_back_${i}`} position={[0, yOff, -0.25]} rotation={[0.12, 0, 0]}>
            <mesh material={mats.benchHalf} castShadow>
              <boxGeometry args={[2.0, 0.13, 0.055]} />
            </mesh>
            <mesh material={outlineMat} scale={[1.015, 1.14, 1.26]}>
              <boxGeometry args={[2.0, 0.13, 0.055]} />
            </mesh>
          </group>
        ))}
        {[-0.84, 0.84].map((xOff, i) => (
          <group key={`b_leg_${i}`} position={[xOff, 0, 0]}>
            <mesh position={[0, 0.24, 0.2]} material={mats.benchHalf} castShadow>
              <boxGeometry args={[0.075, 0.48, 0.075]} />
            </mesh>
            <mesh position={[0, 0.24, 0.2]} material={outlineMat} scale={[1.2, 1.03, 1.2]}>
              <boxGeometry args={[0.075, 0.48, 0.075]} />
            </mesh>
            <mesh position={[0, 0.56, -0.24]} material={mats.benchHalf} castShadow>
              <boxGeometry args={[0.075, 1.12, 0.075]} />
            </mesh>
            <mesh position={[0, 0.56, -0.24]} material={outlineMat} scale={[1.2, 1.02, 1.2]}>
              <boxGeometry args={[0.075, 1.12, 0.075]} />
            </mesh>
            <mesh position={[0, 0.46, 0]} material={mats.benchHalf}>
              <boxGeometry args={[0.07, 0.06, 0.52]} />
            </mesh>
            <mesh position={[0, 0.46, 0]} material={outlineMat} scale={[1.2, 1.22, 1.04]}>
              <boxGeometry args={[0.07, 0.06, 0.52]} />
            </mesh>
          </group>
        ))}
      </group>

      {/* Ep 6 Miniature Red-and-White Striped Carousel Music Box right beside the bench */}
      <group
        position={[1.05, 0, 0.92]}
        scale={0.86}
        onPointerOver={(e) => {
          e.stopPropagation();
          setHover(
            true,
            carouselSpinning ? 'carousel · spinning' : 'mini carousel · tap to wind',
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
        <mesh position={[0, 0.011, 0]} rotation={[-Math.PI / 2, 0, 0]}>
          <circleGeometry args={[0.56, 20]} />
          <meshBasicMaterial map={shadowTex} transparent opacity={0.38} depthWrite={false} />
        </mesh>
        <mesh position={[0, 0.08, 0]} material={mats.woodBase} castShadow>
          <cylinderGeometry args={[0.38, 0.42, 0.16, 16]} />
        </mesh>
        <mesh position={[0, 0.08, 0]} scale={[1.06, 1.14, 1.06]} material={outlineMat}>
          <cylinderGeometry args={[0.38, 0.42, 0.16, 16]} />
        </mesh>

        <group ref={rotorRef}>
          <mesh position={[0, 0.48, 0]} material={mats.brass}>
            <cylinderGeometry args={[0.036, 0.044, 0.68, 10]} />
          </mesh>
          <mesh position={[0, 0.48, 0]} scale={[1.35, 1.02, 1.35]} material={outlineMat}>
            <cylinderGeometry args={[0.036, 0.044, 0.68, 10]} />
          </mesh>
          {horses.map((idx) => {
            const ang = (idx / 4) * Math.PI * 2;
            return (
              <group
                key={`mc_h_${idx}`}
                position={[Math.cos(ang) * 0.24, 0, Math.sin(ang) * 0.24]}
                rotation={[0, -ang, 0]}
              >
                <mesh position={[0, 0.45, 0]} material={mats.brass}>
                  <cylinderGeometry args={[0.01, 0.01, 0.52, 6]} />
                </mesh>
                <group
                  ref={(el) => {
                    horseRefs.current[idx] = el;
                  }}
                  position={[0, 0.33, 0]}
                >
                  <mesh material={mats.horse}>
                    <boxGeometry args={[0.072, 0.072, 0.135]} />
                  </mesh>
                  <mesh scale={[1.2, 1.2, 1.15]} material={outlineMat}>
                    <boxGeometry args={[0.072, 0.072, 0.135]} />
                  </mesh>
                  <mesh position={[0, 0.04, 0]} material={mats.redStripe}>
                    <boxGeometry args={[0.076, 0.02, 0.055]} />
                  </mesh>
                </group>
              </group>
            );
          })}
          {/* 12 Alternating Crimson-Red & Cream Conical Wedges */}
          <group position={[0, 0.72, 0]}>
            {wedges.map((i) => {
              const thetaStart = (i / 12) * Math.PI * 2;
              const thetaLength = (Math.PI * 2) / 12 + 0.01;
              return (
                <mesh
                  key={`mc_w_${i}`}
                  position={[0, 0.14, 0]}
                  material={i % 2 === 0 ? mats.redStripe : mats.creamStripe}
                >
                  <coneGeometry args={[0.45, 0.28, 2, 1, false, thetaStart, thetaLength]} />
                </mesh>
              );
            })}
            <mesh position={[0, 0.14, 0]} scale={[1.05, 1.06, 1.05]} material={outlineMat}>
              <coneGeometry args={[0.45, 0.28, 12]} />
            </mesh>
            <mesh position={[0, 0.3, 0]} material={mats.brass}>
              <sphereGeometry args={[0.048, 8, 6]} />
            </mesh>
            <mesh position={[0, 0.3, 0]} scale={1.28} material={outlineMat}>
              <sphereGeometry args={[0.048, 8, 6]} />
            </mesh>
          </group>
        </group>
      </group>
    </group>
  );
}

// ============================================================================
// 2. Ep 9 4-Plot Crayon-Scribble Viewer Flower Garden ("planted by ...")
// ============================================================================

const labelTexCache = new Map<string, THREE.CanvasTexture>();
function getPlantedByTexture(name: string): THREE.CanvasTexture {
  const cached = labelTexCache.get(name);
  if (cached) return cached;
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 48;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, 256, 48);
    ctx.font = '500 20px "IBM Plex Mono", ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.lineWidth = 4;
    ctx.strokeStyle = 'rgba(250, 249, 244, 0.92)';
    const label = `planted by ${name}`;
    ctx.strokeText(label, 128, 24);
    ctx.fillStyle = '#3b3944';
    ctx.fillText(label, 128, 24);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  labelTexCache.set(name, tex);
  return tex;
}

const GARDEN_PLOT_OFFSETS: readonly [number, number][] = [
  [-0.78, -0.78],
  [0.78, -0.78],
  [-0.78, 0.78],
  [0.78, 0.78],
];

function CrayonFlowerSprite({ flower }: { flower: CarouselViewerFlower }) {
  const flowerTex = useMemo(
    () => getCrayonFlowerTexture(flower.style, flower.colorHex),
    [flower.style, flower.colorHex],
  );
  const labelTex = useMemo(() => getPlantedByTexture(flower.plantedBy), [flower.plantedBy]);
  const [px, pz] = GARDEN_PLOT_OFFSETS[flower.plotIndex % 4];
  const x = px + flower.offsetX;
  const z = pz + flower.offsetZ;
  const h = 1.08 * flower.scale;
  const w = 0.86 * flower.scale;

  return (
    <group position={[x, 0.04, z]}>
      <sprite position={[0, h * 0.5, 0]} scale={[w, h, 1]}>
        <spriteMaterial map={flowerTex} transparent alphaTest={0.05} toneMapped={false} />
      </sprite>
      <sprite position={[0, 0.14, 0.08]} scale={[1.15, 0.22, 1]} raycast={NOOP_RAYCAST}>
        <spriteMaterial map={labelTex} transparent opacity={0.86} depthWrite={false} toneMapped={false} />
      </sprite>
    </group>
  );
}

function CarouselCrayonGarden() {
  const viewerFlowers = useCarouselStore().viewerFlowers;
  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);

  const plotMat = useMemo(
    () =>
      createCarouselHalftoneMaterial({
        color: '#e6e7e4',
        shadeFactor: 0.86,
        halftoneStrength: 0.42,
        dotScale: 5.0,
      }),
    [],
  );

  useEffect(() => () => plotMat.dispose(), [plotMat]);

  return (
    <group
      name="carousel_crayon_garden"
      position={CAROUSEL_ANCHORS.garden}
      rotation={[0, 0.22, 0]}
      onPointerOver={(e) => {
        e.stopPropagation();
        setHover(true, 'flower garden · tap to plant a crayon flower');
      }}
      onPointerOut={() => setHover(false)}
      onClick={(e) => {
        if (worldStore.getState().drawMode || e.delta > 6) return;
        e.stopPropagation();
        soundEngine.unlock();
        carouselStore.plantViewerFlower('you');
        worldStore.bloomFlowerGarden('user');
      }}
    >
      {/* 2x2 Flat Light-Gray Halftone Rectangular Garden Plots (Ep 9) */}
      {GARDEN_PLOT_OFFSETS.map(([px, pz], idx) => (
        <group key={`gplot_${idx}`} position={[px, 0.02, pz]}>
          <mesh material={plotMat} receiveShadow>
            <boxGeometry args={[1.34, 0.04, 1.34]} />
          </mesh>
          <mesh material={outlineMat} scale={[1.03, 1.45, 1.03]}>
            <boxGeometry args={[1.34, 0.04, 1.34]} />
          </mesh>
        </group>
      ))}

      {/* Mixed-media 2D black-ink + crayon-scribble viewer flowers */}
      {viewerFlowers.map((fl) => (
        <CrayonFlowerSprite key={fl.id} flower={fl} />
      ))}
    </group>
  );
}

// ============================================================================
// 3. Ep 10–12 Ko-fi Supporter Monolith Stone Plaque (Black Spiral + Rainbow Names)
// ============================================================================

function CarouselKofiMonolith() {
  const supporters = useCarouselStore().kofiSupporters;
  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);

  const { slabGeo, slabMat, frontTex } = useMemo(() => {
    // Tall faceted stone slab with beveled top shoulders
    const shape = new THREE.Shape();
    shape.moveTo(-0.56, 0);
    shape.lineTo(0.56, 0);
    shape.lineTo(0.54, 1.98);
    shape.lineTo(0.36, 2.22);
    shape.lineTo(-0.36, 2.22);
    shape.lineTo(-0.54, 1.98);
    shape.closePath();

    const geo = new THREE.ExtrudeGeometry(shape, {
      depth: 0.22,
      bevelEnabled: false,
    });
    geo.translate(0, 0, -0.11);
    geo.computeVertexNormals();

    const mat = createCarouselHalftoneMaterial({
      color: '#e2e3e0',
      shadeFactor: 0.8,
      halftoneStrength: 0.5,
      dotScale: 4.8,
    });

    const c = document.createElement('canvas');
    c.width = 512;
    c.height = 1024;
    const ctx = c.getContext('2d');
    if (ctx) {
      ctx.clearRect(0, 0, 512, 1024);

      // Iconic black spiral emblem at top (Ep 12 / Short "Question")
      ctx.strokeStyle = CAROUSEL_INK;
      ctx.lineWidth = 10;
      ctx.lineCap = 'round';
      ctx.beginPath();
      for (let i = 0; i < 42; i++) {
        const a = i * 0.34;
        const r = 4 + i * 1.12;
        const sx = 256 + Math.cos(a) * r;
        const sy = 148 + Math.sin(a) * r;
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.stroke();

      // Crisp "Ko-fi" title
      ctx.fillStyle = '#33313a';
      ctx.font = '600 44px "DM Sans", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Ko-fi', 256, 258);

      // Rainbow pastel supporter names (exact Ep 10–12 monolith vibe)
      const rainbow = ['#7a96cc', '#d6746b', '#5ea686', '#c88d4b', '#9877c4', '#5c9cb8', '#c97498'];
      ctx.font = '500 32px "IBM Plex Mono", ui-monospace, monospace';
      supporters.forEach((name, idx) => {
        ctx.fillStyle = rainbow[idx % rainbow.length];
        ctx.fillText(name, 256, 365 + idx * 72);
      });
    }
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.needsUpdate = true;

    return { slabGeo: geo, slabMat: mat, frontTex: tex };
  }, [supporters]);

  useEffect(() => {
    return () => {
      slabGeo.dispose();
      slabMat.dispose();
      frontTex.dispose();
    };
  }, [slabGeo, slabMat, frontTex]);

  return (
    <group
      name="carousel_kofi_monolith"
      position={CAROUSEL_ANCHORS.kofiMonolith}
      rotation={[0, 0.55, 0]}
    >
      <mesh geometry={slabGeo} material={slabMat} castShadow receiveShadow />
      <mesh geometry={slabGeo} material={outlineMat} scale={[1.045, 1.022, 1.18]} />
      <mesh position={[0, 1.1, 0.118]}>
        <planeGeometry args={[1.04, 2.08]} />
        <meshBasicMaterial map={frontTex} transparent toneMapped={false} />
      </mesh>
    </group>
  );
}

// ============================================================================
// 4. Ep 6 Interactive Ground Ink 3x3 Tic-Tac-Toe + Ep 5 Persistent Easel
// ============================================================================

function CarouselEaselAndTicTacToe() {
  const ticTacToe = useCarouselStore().ticTacToe;
  const easelDataUrl = useWorldStore((s) => s.easelDataUrl);
  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);
  const defaultPaintingTex = useMemo(() => getYumiAbstractPaintingTexture(), []);

  const customEaselTex = useMemo(() => {
    if (!easelDataUrl) return null;
    const img = new Image();
    const tex = new THREE.Texture(img);
    tex.colorSpace = THREE.SRGBColorSpace;
    img.onload = () => {
      tex.needsUpdate = true;
    };
    img.src = easelDataUrl;
    return tex;
  }, [easelDataUrl]);

  useEffect(() => () => customEaselTex?.dispose(), [customEaselTex]);

  const woodMat = useMemo(
    () =>
      createCarouselHalftoneMaterial({
        color: '#dfdfd9',
        shadeFactor: 0.78,
        halftoneStrength: 0.52,
        dotScale: 4.8,
      }),
    [],
  );

  useEffect(() => () => woodMat.dispose(), [woodMat]);

  // Dynamic hand-drawn black-ink 3x3 tic-tac-toe canvas right on the disc ground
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

      // Slightly wobbly hand-drawn 3x3 grid lines
      const drawLine = (x1: number, y1: number, x2: number, y2: number) => {
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.quadraticCurveTo((x1 + x2) * 0.5 + 3, (y1 + y2) * 0.5 - 3, x2, y2);
        ctx.stroke();
      };
      drawLine(176, 26, 172, 486);
      drawLine(338, 22, 342, 488);
      drawLine(24, 174, 488, 178);
      drawLine(28, 338, 486, 334);

      // Draw X and O marks
      ctx.lineWidth = 10;
      for (let i = 0; i < 9; i++) {
        const mark = ticTacToe.board[i];
        if (!mark) continue;
        const col = i % 3;
        const row = Math.floor(i / 3);
        const cx = 92 + col * 164;
        const cy = 92 + row * 164;
        if (mark === 'X') {
          drawLine(cx - 40, cy - 38, cx + 42, cy + 40);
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

      {/* Ep 5 Minimalist 3-Legged Halftone Easel holding Yumi's abstract ink painting */}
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
        {/* Front 2 legs */}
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
        {/* Rear support leg */}
        <group position={[0, 0.78, -0.34]} rotation={[0.38, 0, 0]}>
          <mesh material={woodMat} castShadow>
            <boxGeometry args={[0.055, 1.66, 0.055]} />
          </mesh>
          <mesh material={outlineMat} scale={[1.28, 1.02, 1.28]}>
            <boxGeometry args={[0.055, 1.66, 0.055]} />
          </mesh>
        </group>
        {/* Canvas ledge */}
        <mesh position={[0, 0.78, 0.14]} material={woodMat}>
          <boxGeometry args={[1.08, 0.055, 0.1]} />
        </mesh>
        <mesh position={[0, 0.78, 0.14]} material={outlineMat} scale={[1.04, 1.32, 1.24]}>
          <boxGeometry args={[1.08, 0.055, 0.1]} />
        </mesh>
        {/* Canvas board + Yumi's Ep 5 persistent abstract black-ink sketch */}
        <group position={[0, 1.28, 0.11]} rotation={[-0.1, 0, 0]}>
          <mesh material={woodMat} castShadow>
            <boxGeometry args={[0.96, 0.96, 0.042]} />
          </mesh>
          <mesh material={outlineMat} scale={[1.04, 1.04, 1.45]}>
            <boxGeometry args={[0.96, 0.96, 0.042]} />
          </mesh>
          {/* Pure white paper backing + Yumi's Ep 5 ink painting (or transparent user sketch overlay) */}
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
// 5. Ep 12 White Halftone Tiered Pine Tree with Pinned Square Viewer Notes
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
      const zig = Math.sin(ang * 7.0) > 0 ? 1.14 : 0.84;
      pos.setXYZ(i, x * zig, y + (zig > 1 ? -0.05 : 0.04), z * zig);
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
    ctx.lineWidth = 8;
    ctx.strokeRect(4, 4, 248, 184);
    // Faint notebook lines
    ctx.strokeStyle = 'rgba(30, 29, 32, 0.14)';
    ctx.lineWidth = 2;
    for (let y = 52; y <= 148; y += 32) {
      ctx.beginPath();
      ctx.moveTo(22, y);
      ctx.lineTo(234, y);
      ctx.stroke();
    }
    ctx.fillStyle = '#2c2b34';
    ctx.font = 'italic 600 24px "IBM Plex Mono", ui-monospace, monospace';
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

  const { pineMat, trunkMat, tierGeos } = useMemo(() => {
    const pMat = createCarouselHalftoneMaterial({
      color: '#f1f2ef',
      shadeFactor: 0.82,
      halftoneStrength: 0.52,
      dotScale: 4.8,
    });
    const tMat = createCarouselHalftoneMaterial({
      color: '#d4d5d2',
      shadeFactor: 0.78,
      halftoneStrength: 0.55,
      dotScale: 4.6,
    });
    const tiers = [
      buildJaggedPineConeGeo(1.42, 1.18),
      buildJaggedPineConeGeo(1.16, 1.08),
      buildJaggedPineConeGeo(0.88, 0.98),
      buildJaggedPineConeGeo(0.58, 0.86),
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
    { pos: [-0.76, 0.88, 0.88], rot: [-0.52, -0.56, 0.08] },
    { pos: [0.68, 0.96, 0.92], rot: [-0.52, 0.5, -0.07] },
    { pos: [-0.52, 1.62, 0.76], rot: [-0.54, -0.44, -0.05] },
    { pos: [0.56, 1.68, 0.72], rot: [-0.54, 0.48, 0.06] },
    { pos: [0.02, 2.26, 0.64], rot: [-0.56, 0.03, -0.04] },
    { pos: [-0.62, 1.0, -0.94], rot: [0.52, Math.PI + 0.44, 0.05] },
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
      {/* Trunk */}
      <mesh position={[0, 0.34, 0]} material={trunkMat} castShadow>
        <cylinderGeometry args={[0.16, 0.22, 0.68, 8]} />
      </mesh>
      <mesh position={[0, 0.34, 0]} scale={[1.18, 1.02, 1.18]} material={outlineMat}>
        <cylinderGeometry args={[0.16, 0.22, 0.68, 8]} />
      </mesh>

      {/* 4 Jagged White Halftone Pine Tiers */}
      {[0.96, 1.58, 2.18, 2.74].map((yPos, idx) => (
        <group key={`ptier_${idx}`} position={[0, yPos, 0]} rotation={[0, idx * 0.45, 0]}>
          <mesh geometry={tierGeos[idx]} material={pineMat} castShadow receiveShadow />
          <mesh geometry={tierGeos[idx]} material={outlineMat} scale={[1.032, 1.032, 1.032]} />
        </group>
      ))}

      {/* Pinned Square Viewer Name Notes (Ep 12 "Tomorrow") */}
      {notePlacements.map((np, idx) => {
        const handle = treeNotes[idx % treeNotes.length];
        const tex = getPinnedNoteTexture(handle);
        return (
          <mesh key={`tnote_${idx}`} position={np.pos} rotation={np.rot} renderOrder={2}>
            <planeGeometry args={[0.38, 0.28]} />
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
// 6. Ep 11 Tall Standing Full-Length Planar Reflection Mirror (Live Reflection!)
// ============================================================================

const MIRROR_TEST_LINES = [
  "that's not me.",
  "no it's not. it's copying.",
  'why does it move when i move?',
  '...it looks tired.',
] as const;

function CarouselStandingMirror() {
  const mirrorMountRef = useRef<THREE.Group>(null);
  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);

  const frameMat = useMemo(
    () =>
      createCarouselHalftoneMaterial({
        color: '#e0e1de',
        shadeFactor: 0.78,
        halftoneStrength: 0.48,
        dotScale: 4.8,
      }),
    [],
  );

  // Real-time planar mirror via Three.js Reflector (full S25 Ultra visual fidelity!)
  useEffect(() => {
    const mount = mirrorMountRef.current;
    if (!mount) return;
    const mirrorGeo = new THREE.PlaneGeometry(1.06, 2.02);
    const reflector = new Reflector(mirrorGeo, {
      clipBias: 0.006,
      textureWidth: 512,
      textureHeight: 1024,
      color: 0xe6edf4,
      multisample: 0,
      shader: {
        name: 'CarouselMirrorShader',
        uniforms: {
          color: { value: null },
          tDiffuse: { value: null },
          textureMatrix: { value: null },
        },
        vertexShader: /* glsl */ `
          uniform mat4 textureMatrix;
          varying vec4 vUv;
          varying vec2 vLocalUv;
          void main() {
            vUv = textureMatrix * vec4(position, 1.0);
            vLocalUv = uv;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
          }
        `,
        fragmentShader: /* glsl */ `
          uniform vec3 color;
          uniform sampler2D tDiffuse;
          varying vec4 vUv;
          varying vec2 vLocalUv;
          void main() {
            vec4 refl = texture2DProj(tDiffuse, vUv);
            // Crisp silvery glass tint + subtle diagonal comic specular streak (Ep 11)
            vec3 glass = mix(refl.rgb, color, 0.16);
            float streak = smoothstep(0.05, 0.0, abs((vLocalUv.x + vLocalUv.y * 0.55) - 0.85));
            glass += vec3(0.14) * streak;
            gl_FragColor = vec4(glass, 1.0);
            #include <tonemapping_fragment>
            #include <colorspace_fragment>
          }
        `,
      },
    });
    // Placed strictly in front of the frame & BackSide outline (z = 0.056 > 0.0375 * 1.14 = 0.043)
    reflector.position.set(0, 1.12, 0.056);
    mount.add(reflector);
    return () => {
      mount.remove(reflector);
      mirrorGeo.dispose();
      reflector.dispose();
    };
  }, []);

  useEffect(() => () => frameMat.dispose(), [frameMat]);

  return (
    <group
      name="carousel_standing_mirror"
      position={CAROUSEL_ANCHORS.mirror}
      rotation={[0, -0.78, 0]}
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
          CAROUSEL_ANCHORS.mirror[2] + 0.55,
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
      {/* Live Planar Reflector Mount */}
      <group ref={mirrorMountRef} />

      {/* Tall Rectangular Halftone Frame */}
      <mesh position={[0, 1.12, 0]} material={frameMat} castShadow receiveShadow>
        <boxGeometry args={[1.18, 2.14, 0.075]} />
      </mesh>
      <mesh position={[0, 1.12, 0]} scale={[1.045, 1.022, 1.14]} material={outlineMat}>
        <boxGeometry args={[1.18, 2.14, 0.075]} />
      </mesh>

      {/* Subtle Back Stand Support */}
      <group position={[0, 0.72, -0.34]} rotation={[0.38, 0, 0]}>
        <mesh material={frameMat}>
          <boxGeometry args={[0.12, 1.54, 0.055]} />
        </mesh>
        <mesh material={outlineMat} scale={[1.25, 1.02, 1.4]}>
          <boxGeometry args={[0.12, 1.54, 0.055]} />
        </mesh>
      </group>
    </group>
  );
}

// ============================================================================
// 7. Ep 10–12 Glowing Amber Lantern (Live PointLight + Global Shader Uniform)
// ============================================================================

function CarouselAmberLantern() {
  const lit = useWorldStore((s) => s.portableLanternLit);
  const carried = useWorldStore((s) => s.portableLanternCarried);
  const lightRef = useRef<THREE.PointLight>(null);
  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);

  const frameMat = useMemo(
    () =>
      createCarouselHalftoneMaterial({
        color: '#34323b',
        shadeFactor: 0.75,
        halftoneStrength: 0.25,
      }),
    [],
  );

  useEffect(() => () => frameMat.dispose(), [frameMat]);

  useFrame(({ clock }) => {
    const t = clock.getElapsedTime();
    const flicker = 0.94 + Math.sin(t * 4.5) * 0.06 + Math.cos(t * 7.3) * 0.03;
    if (carried) {
      const [hx, hy, hz] = worldStore.anim.handPerchWorldPos;
      carouselLiveRef.lanternPos[0] = hx;
      carouselLiveRef.lanternPos[1] = Math.max(0.28, hy - 0.15);
      carouselLiveRef.lanternPos[2] = hz;
    } else {
      carouselLiveRef.lanternPos[0] = CAROUSEL_ANCHORS.lantern[0];
      carouselLiveRef.lanternPos[1] = 0.24;
      carouselLiveRef.lanternPos[2] = CAROUSEL_ANCHORS.lantern[2];
    }
    carouselLiveRef.lanternIntensity = lit ? flicker : 0;

    if (lightRef.current) {
      lightRef.current.intensity = lit && !carried ? 2.15 * flicker : 0;
    }
  });

  if (carried) return null;

  return (
    <group
      name="carousel_amber_lantern"
      position={CAROUSEL_ANCHORS.lantern}
      onPointerOver={(e) => {
        e.stopPropagation();
        setHover(true, 'warm lantern · tap for yumi to carry');
      }}
      onPointerOut={() => setHover(false)}
      onClick={(e) => {
        if (worldStore.getState().drawMode || e.delta > 6) return;
        e.stopPropagation();
        soundEngine.unlock();
        worldStore.togglePortableLantern('toggle_carry');
      }}
    >
      <mesh position={[0, 0.035, 0]} material={frameMat}>
        <boxGeometry args={[0.24, 0.07, 0.24]} />
      </mesh>
      <mesh position={[0, 0.035, 0]} scale={[1.12, 1.3, 1.12]} material={outlineMat}>
        <boxGeometry args={[0.24, 0.07, 0.24]} />
      </mesh>
      <mesh position={[0, 0.2, 0]}>
        <boxGeometry args={[0.2, 0.26, 0.2]} />
        <meshBasicMaterial color={lit ? CAROUSEL_LANTERN_AMBER : '#b8b4aa'} toneMapped={false} />
      </mesh>
      <mesh position={[0, 0.2, 0]} scale={[1.12, 1.08, 1.12]} material={outlineMat}>
        <boxGeometry args={[0.2, 0.26, 0.2]} />
      </mesh>
      <mesh position={[0, 0.37, 0]} material={frameMat}>
        <coneGeometry args={[0.17, 0.11, 4]} />
      </mesh>
      <mesh position={[0, 0.37, 0]} scale={[1.14, 1.18, 1.14]} material={outlineMat}>
        <coneGeometry args={[0.17, 0.11, 4]} />
      </mesh>
      <mesh position={[0, 0.44, 0]} material={frameMat}>
        <torusGeometry args={[0.07, 0.012, 6, 12, Math.PI]} />
      </mesh>
      <pointLight
        ref={lightRef}
        position={[0, 0.24, 0]}
        color={CAROUSEL_LANTERN_AMBER}
        intensity={2.15}
        distance={6.2}
        decay={1.7}
      />
    </group>
  );
}

// ============================================================================
// 8. Ep 3–12 Tall Halftone Mailbox on Post (Opens Tilted Handwritten !mail Card)
// ============================================================================

function CarouselMailbox() {
  const activeMailCard = useCarouselStore().activeMailCard;
  const flagRef = useRef<THREE.Group>(null);
  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);

  const bodyMat = useMemo(
    () =>
      createCarouselHalftoneMaterial({
        color: '#e5e5e2',
        shadeFactor: 0.78,
        halftoneStrength: 0.54,
        dotScale: 4.8,
      }),
    [],
  );
  const flagMat = useMemo(
    () =>
      createCarouselHalftoneMaterial({
        color: '#5a3048',
        shadeFactor: 0.8,
        halftoneStrength: 0.35,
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
    const dt = Math.min(rawDelta, 0.08);
    if (flagRef.current) {
      const targetRot = activeMailCard ? -1.35 : 0;
      flagRef.current.rotation.x = THREE.MathUtils.damp(
        flagRef.current.rotation.x,
        targetRot,
        8,
        dt,
      );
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
        soundEngine.playMailboxLatch();
        if (carouselStore.getSnapshot().activeMailCard) {
          carouselStore.openMailCard(null);
          worldStore.anim.heldProp = 'none';
        } else {
          const card = carouselStore.openLatestMail();
          worldStore.anim.heldProp = 'letter';
          worldStore.anim.lookTarget = [
            CAROUSEL_ANCHORS.mailbox[0],
            1.1,
            CAROUSEL_ANCHORS.mailbox[2],
          ];
          worldStore.speakReaction({
            text: `...a letter from ${card.author.toLowerCase()}.`,
            mood: 'curious',
            gesture: 'tilt',
            durationMs: 4000,
          });
        }
      }}
    >
      <mesh position={[0, 0.56, 0]} material={bodyMat} castShadow>
        <boxGeometry args={[0.1, 1.12, 0.1]} />
      </mesh>
      <mesh position={[0, 0.56, 0]} scale={[1.26, 1.02, 1.26]} material={outlineMat}>
        <boxGeometry args={[0.1, 1.12, 0.1]} />
      </mesh>

      <group position={[0, 1.22, 0]}>
        <mesh material={bodyMat} castShadow>
          <boxGeometry args={[0.34, 0.24, 0.54]} />
        </mesh>
        <mesh scale={[1.09, 1.1, 1.06]} material={outlineMat}>
          <boxGeometry args={[0.34, 0.24, 0.54]} />
        </mesh>
        <mesh position={[0, 0.12, 0]} rotation={[Math.PI / 2, 0, 0]} material={bodyMat} castShadow>
          <cylinderGeometry args={[0.17, 0.17, 0.54, 16, 1, false, 0, Math.PI]} />
        </mesh>
        <mesh
          position={[0, 0.12, 0]}
          rotation={[Math.PI / 2, 0, 0]}
          scale={[1.09, 1.06, 1.09]}
          material={outlineMat}
        >
          <cylinderGeometry args={[0.17, 0.17, 0.54, 16, 1, false, 0, Math.PI]} />
        </mesh>

        {/* Side Mail Flag */}
        <group ref={flagRef} position={[0.2, 0.04, 0.08]}>
          <mesh position={[0, 0.13, 0]} material={flagMat}>
            <boxGeometry args={[0.025, 0.26, 0.028]} />
          </mesh>
          <mesh position={[0, 0.23, 0.06]} material={flagMat}>
            <boxGeometry args={[0.028, 0.085, 0.11]} />
          </mesh>
        </group>
      </group>
    </group>
  );
}

// ============================================================================
// 9. Ep 10 & Short "Cheater" 3 Halftone Shell-Game Cups + Ep 1 Ball + Ep 2 Blocks
// ============================================================================

function CarouselShellCupsBallAndBlocks() {
  const shellGame = useCarouselStore().shellGame;
  const cupRefs = useRef<(THREE.Group | null)[]>([null, null, null]);
  const ballRef = useRef<THREE.Group>(null);
  const shuffleStartRef = useRef(0);
  const prevShuffleSeqRef = useRef(shellGame.shuffleSeq);
  const outlineMat = useMemo(() => getCarouselOutlineMaterial(), []);

  const { cupMat, ballMat, blockMat, cupGeo, blockGeo, blockEdgesGeo, edgeMat } = useMemo(() => {
    const cMat = createCarouselHalftoneMaterial({
      color: '#e9eae6',
      shadeFactor: 0.78,
      halftoneStrength: 0.52,
      dotScale: 4.8,
    });
    const bMat = createCarouselHalftoneMaterial({
      color: '#f5f5f2',
      shadeFactor: 0.76,
      halftoneStrength: 0.58,
      dotScale: 4.5,
    });
    const kMat = createCarouselHalftoneMaterial({
      color: '#e2e2de',
      shadeFactor: 0.76,
      halftoneStrength: 0.58,
      dotScale: 4.6,
    });
    const cGeo = new THREE.CylinderGeometry(0.22, 0.32, 0.44, 16);
    cGeo.translate(0, 0.22, 0);
    const kGeo = new THREE.BoxGeometry(0.36, 0.36, 0.36);
    const kEdges = new THREE.EdgesGeometry(kGeo);
    const eMat = new THREE.LineBasicMaterial({ color: CAROUSEL_INK, toneMapped: false });
    return {
      cupMat: cMat,
      ballMat: bMat,
      blockMat: kMat,
      cupGeo: cGeo,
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
      cupGeo.dispose();
      blockGeo.dispose();
      blockEdgesGeo.dispose();
      edgeMat.dispose();
    };
  }, [cupMat, ballMat, blockMat, cupGeo, blockGeo, blockEdgesGeo, edgeMat]);

  useFrame(({ clock }, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    const t = clock.getElapsedTime();

    if (shellGame.shuffleSeq !== prevShuffleSeqRef.current) {
      prevShuffleSeqRef.current = shellGame.shuffleSeq;
      shuffleStartRef.current = t;
    }

    const baseX = [-0.88, 0, 0.88];
    const isShuffling = shellGame.phase === 'shuffling';
    const elapsed = t - shuffleStartRef.current;

    if (isShuffling && elapsed >= 1.5) {
      carouselStore.finishShellShuffle();
    }

    for (let i = 0; i < 3; i++) {
      const grp = cupRefs.current[i];
      if (!grp) continue;
      let tx = baseX[i];
      let tz = 0;
      let ty = 0;

      if (isShuffling) {
        const phase = Math.min(1, elapsed / 1.5);
        const wave = Math.sin(phase * Math.PI * 3 + i * 2.1);
        tx = baseX[i] + wave * 0.42;
        tz = Math.cos(phase * Math.PI * 3 + i * 2.1) * 0.34;
        ty = Math.abs(Math.sin(phase * Math.PI * 3 + i)) * 0.06;
      } else if (shellGame.phase === 'revealed' && shellGame.liftedCupIndex === i) {
        ty = shellGame.lastResult === 'yumi_cheated' ? 0.56 : 0.44;
      }

      grp.position.x = THREE.MathUtils.damp(grp.position.x, tx, 11, dt);
      grp.position.y = THREE.MathUtils.damp(grp.position.y, ty, 10, dt);
      grp.position.z = THREE.MathUtils.damp(grp.position.z, tz, 11, dt);
    }

    // Position the white halftone ball either beside the cups (idle) or tucked under the winning cup!
    if (ballRef.current) {
      const hiddenUnderCup =
        shellGame.phase === 'shuffling' ||
        shellGame.phase === 'picking' ||
        shellGame.phase === 'revealed';
      const targetX = hiddenUnderCup ? baseX[shellGame.ballCupIndex] : 0.92;
      const targetZ = hiddenUnderCup ? 0 : 0.68;
      ballRef.current.position.x = THREE.MathUtils.damp(ballRef.current.position.x, targetX, 10, dt);
      ballRef.current.position.z = THREE.MathUtils.damp(ballRef.current.position.z, targetZ, 10, dt);
      ballRef.current.visible =
        shellGame.phase !== 'shuffling' && shellGame.phase !== 'picking';
    }
  });

  const handleCupTap = (cupIndex: number, e: ThreeEvent<MouseEvent>) => {
    if (worldStore.getState().drawMode || e.delta > 6) return;
    e.stopPropagation();
    soundEngine.unlock();
    soundEngine.playPaperPop();

    const sg = carouselStore.getSnapshot().shellGame;
    if (sg.phase === 'idle' || sg.phase === 'revealed') {
      carouselStore.startShellGame();
      worldStore.anim.lookTarget = [
        CAROUSEL_ANCHORS.shellCups[0],
        0.35,
        CAROUSEL_ANCHORS.shellCups[2],
      ];
      worldStore.speakReaction({
        text: 'which one is it under?',
        mood: 'curious',
        gesture: 'tilt',
        durationMs: 3200,
      });
      return;
    }

    if (sg.phase === 'picking') {
      // 25% playful "Cheater" Short reaction where Yumi smugly floats the cup!
      const yumiCheats = cupIndex !== sg.ballCupIndex && Math.random() < 0.25;
      const res = carouselStore.pickShellCup(cupIndex, yumiCheats);
      if (res === 'yumi_cheated') {
        worldStore.speakReaction({
          text: 'that one.',
          mood: 'smug',
          gesture: 'tilt',
          durationMs: 3600,
        });
      } else if (res === 'won') {
        worldStore.speakReaction({
          text: 'you found it.',
          mood: 'happy',
          gesture: 'hop',
          hearts: true,
          durationMs: 3600,
        });
      } else {
        worldStore.speakReaction({
          text: '...empty.',
          mood: 'smug',
          gesture: 'tilt',
          durationMs: 3400,
        });
      }
    }
  };

  return (
    <group name="carousel_cups_ball_blocks">
      {/* 3 Upside-Down Halftone Shell-Game Cups + White Halftone Ball */}
      <group position={CAROUSEL_ANCHORS.shellCups} rotation={[0, -0.35, 0]}>
        {[0, 1, 2].map((idx) => (
          <group
            key={`scup_${idx}`}
            ref={(el) => {
              cupRefs.current[idx] = el;
            }}
            position={[(idx - 1) * 0.88, 0, 0]}
            onPointerOver={(e) => {
              e.stopPropagation();
              setHover(
                true,
                shellGame.phase === 'picking'
                  ? 'cup · tap to lift'
                  : 'shell game cups · tap to shuffle',
              );
            }}
            onPointerOut={() => setHover(false)}
            onClick={(e) => handleCupTap(idx, e)}
          >
            <mesh geometry={cupGeo} material={cupMat} castShadow receiveShadow />
            <mesh geometry={cupGeo} material={outlineMat} scale={[1.06, 1.04, 1.06]} />
          </group>
        ))}

        {/* Ep 1 White Halftone Sphere Ball */}
        <group
          ref={ballRef}
          position={[0.92, 0.2, 0.68]}
          onPointerOver={(e) => {
            e.stopPropagation();
            setHover(true, 'white ball · tap to roll');
          }}
          onPointerOut={() => setHover(false)}
          onClick={(e) => {
            if (worldStore.getState().drawMode || e.delta > 6) return;
            e.stopPropagation();
            soundEngine.unlock();
            soundEngine.playBallKick();
            worldStore.speakReaction({
              text: "it's rolling.",
              mood: 'curious',
              gesture: 'hop',
              durationMs: 2800,
            });
          }}
        >
          <mesh material={ballMat} castShadow>
            <sphereGeometry args={[0.2, 18, 14]} />
          </mesh>
          <mesh scale={1.08} material={outlineMat}>
            <sphereGeometry args={[0.2, 18, 14]} />
          </mesh>
        </group>
      </group>

      {/* Ep 2 Stacked Halftone Cubes */}
      <group
        position={CAROUSEL_ANCHORS.blocks}
        onPointerOver={(e) => {
          e.stopPropagation();
          setHover(true, 'halftone blocks · tap');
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
          { pos: [0.42, 0.18, 0.12] as [number, number, number], rot: -0.22 },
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

// ============================================================================
// 10. Master Canonical Project Carousel World Props Group
// ============================================================================

export function CarouselCanonicalProps() {
  const era = useCarouselStore().era;
  // In Ep 7 "Pure White Void", all world props vanish so Yumi stands alone ("there's nothing here.")
  if (era === 'white_void') return null;

  return (
    <group name="project_carousel_canonical_props">
      <CarouselGazeboBenchAndMusicBox />
      <CarouselCrayonGarden />
      <CarouselKofiMonolith />
      <CarouselEaselAndTicTacToe />
      <CarouselHalftonePineTree />
      <CarouselStandingMirror />
      <CarouselAmberLantern />
      <CarouselMailbox />
      <CarouselShellCupsBallAndBlocks />
    </group>
  );
}

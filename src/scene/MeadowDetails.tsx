import { useEffect, useMemo, useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import { miConfigRef, type PerimeterFenceStyle, type SkyThemePreset } from '../config/miTuneConfig';
import { worldEditStore } from '../store/worldEditStore';
import { worldStore } from '../store/worldStore';
import { sampleCircadianVisuals } from '../utils/circadian';
import { resolveEffectiveCircadianHour } from './gazeAndFocusMath';
import { getInkOutlineMaterial, getToonGradientMap } from './StudioMaterials';
import {
  WORLD_SPACE_DEFAULTS,
  computeFenceLayout,
  generateMeadowDetailInstances,
  resolveVisibleFoliageCount,
  type AvoidFootprint,
} from './worldSpaceMath';

const MAX_GRASS = 240;
const MAX_FLOWERS = 140;
const MAX_STONES = 64;
const MAX_FENCE_POSTS = WORLD_SPACE_DEFAULTS.FENCE_MAX_POSTS;
const MAX_FENCE_RAILS = WORLD_SPACE_DEFAULTS.FENCE_MAX_POSTS;

const WILDFLOWER_PALETTE = [
  '#f2a3b5', // blush rose
  '#f6d776', // buttercup yellow
  '#9fbce8', // periwinkle
  '#fbf4df', // warm cream
  '#cfb1e6', // soft lilac
];

// Pre-allocated scratch helpers outside useFrame (zero per-frame allocations)
const _dummy = new THREE.Object3D();
const _color = new THREE.Color();
const _hillTint = new THREE.Color();

/**
 * Merges a list of simple non-indexed BufferGeometries (position + normal) into one geometry
 * so each meadow detail category renders in 1 single InstancedMesh draw call.
 */
function mergeSimpleGeometries(geometries: THREE.BufferGeometry[]): THREE.BufferGeometry {
  let totalVerts = 0;
  const nonIndexed = geometries.map((g) => {
    const ni = g.index ? g.toNonIndexed() : g.clone();
    ni.computeVertexNormals();
    totalVerts += ni.attributes.position.count;
    return ni;
  });

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);

  let offset = 0;
  for (const g of nonIndexed) {
    const posAttr = g.attributes.position as THREE.BufferAttribute;
    const normAttr = g.attributes.normal as THREE.BufferAttribute;
    positions.set(posAttr.array as Float32Array, offset * 3);
    normals.set(normAttr.array as Float32Array, offset * 3);
    offset += posAttr.count;
    g.dispose();
  }

  const merged = new THREE.BufferGeometry();
  merged.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  merged.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  merged.computeBoundingSphere();
  return merged;
}

/** Hand-drawn 3-blade sketchbook ink grass tuft geometry */
function buildGrassTuftGeometry(): THREE.BufferGeometry {
  const blades: THREE.BufferGeometry[] = [];
  const specs = [
    { h: 0.24, w: 0.022, leanX: -0.055, leanZ: 0.01, rotY: -0.25 },
    { h: 0.31, w: 0.025, leanX: 0.008, leanZ: -0.015, rotY: 0.12 },
    { h: 0.22, w: 0.021, leanX: 0.06, leanZ: 0.018, rotY: 0.42 },
  ];

  for (const s of specs) {
    const geo = new THREE.BufferGeometry();
    const hw = s.w * 0.5;
    // Slightly bent 2-segment tapered grass blade (double-sided)
    const midY = s.h * 0.52;
    const midX = s.leanX * 0.35;
    const midZ = s.leanZ * 0.35;
    const verts = new Float32Array([
      // Lower quad (2 triangles)
      -hw, 0, 0,
      hw, 0, 0,
      midX + hw * 0.6, midY, midZ,

      -hw, 0, 0,
      midX + hw * 0.6, midY, midZ,
      midX - hw * 0.6, midY, midZ,

      // Upper pointed tip
      midX - hw * 0.6, midY, midZ,
      midX + hw * 0.6, midY, midZ,
      s.leanX, s.h, s.leanZ,
    ]);
    geo.setAttribute('position', new THREE.BufferAttribute(verts, 3));
    geo.rotateY(s.rotY);
    blades.push(geo);
  }
  const merged = mergeSimpleGeometries(blades);
  blades.forEach((g) => g.dispose());
  return merged;
}

/** Tiny pastel wildflower 5-petal blossom cap geometry (centered at top of stem) */
function buildWildflowerHeadGeometry(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  for (let i = 0; i < 5; i++) {
    const a = (i / 5) * Math.PI * 2;
    const petal = new THREE.CircleGeometry(0.036, 6);
    petal.rotateX(-Math.PI / 2 + 0.22);
    petal.rotateY(a);
    petal.translate(Math.cos(a) * 0.032, 0.175, Math.sin(a) * 0.032);
    parts.push(petal);
  }
  const center = new THREE.SphereGeometry(0.022, 6, 5);
  center.scale(1, 0.65, 1);
  center.translate(0, 0.184, 0);
  parts.push(center);

  const merged = mergeSimpleGeometries(parts);
  parts.forEach((g) => g.dispose());
  return merged;
}

/** Slender ink-sage flower stem + tiny leaves */
function buildWildflowerStemGeometry(): THREE.BufferGeometry {
  const stem = new THREE.CylinderGeometry(0.008, 0.011, 0.18, 5);
  stem.translate(0, 0.09, 0);
  const leafA = new THREE.ConeGeometry(0.02, 0.06, 4);
  leafA.rotateZ(-0.85);
  leafA.translate(0.026, 0.065, 0);
  const leafB = new THREE.ConeGeometry(0.018, 0.055, 4);
  leafB.rotateZ(0.82);
  leafB.rotateY(0.7);
  leafB.translate(-0.024, 0.085, 0.01);

  const merged = mergeSimpleGeometries([stem, leafA, leafB]);
  stem.dispose();
  leafA.dispose();
  leafB.dispose();
  return merged;
}

/** Single picket fence post with hand-drawn pointed top cap */
function buildFencePostGeometry(): THREE.BufferGeometry {
  const body = new THREE.BoxGeometry(0.115, 0.88, 0.085);
  body.translate(0, 0.44, 0);
  const cap = new THREE.ConeGeometry(0.078, 0.16, 4);
  cap.rotateY(Math.PI / 4);
  cap.translate(0, 0.96, 0);
  const merged = mergeSimpleGeometries([body, cap]);
  body.dispose();
  cap.dispose();
  return merged;
}

/** Unit-length dual horizontal fence rails (upper & lower bars) stretched along X per segment */
function buildFenceRailsGeometry(): THREE.BufferGeometry {
  const lower = new THREE.BoxGeometry(1.0, 0.068, 0.048);
  lower.translate(0, 0.34, 0);
  const upper = new THREE.BoxGeometry(1.0, 0.072, 0.048);
  upper.translate(0, 0.68, 0);
  const merged = mergeSimpleGeometries([lower, upper]);
  lower.dispose();
  upper.dispose();
  return merged;
}

/** Matching inverted-hull outline geometry inflated around each rail's own center (prevents Y-offset thickening on upper rail) */
function buildFenceRailsOutlineGeometry(): THREE.BufferGeometry {
  const lower = new THREE.BoxGeometry(1.006, 0.092, 0.074);
  lower.translate(0, 0.34, 0);
  const upper = new THREE.BoxGeometry(1.006, 0.096, 0.074);
  upper.translate(0, 0.68, 0);
  const merged = mergeSimpleGeometries([lower, upper]);
  lower.dispose();
  upper.dispose();
  return merged;
}

/** Collect live prop footprints so meadow grass/flowers/stones never clip under props */
function collectLivePropAvoidFootprints(): AvoidFootprint[] {
  const snap = worldEditStore.getSnapshot();
  const out: AvoidFootprint[] = [];
  for (const [id, t] of Object.entries(snap.builtIn)) {
    if (t.hidden || id === 'fence') continue;
    const baseR =
      id === 'bench' || id === 'gazebo'
        ? 1.55
        : id === 'puddle' || id === 'easel' || id === 'tree'
          ? 1.25
          : 0.95;
    out.push({ x: t.x, z: t.z, radius: baseR * Math.max(0.7, t.scale) });
  }
  const dynProps = worldStore.getState().props;
  for (let i = 0; i < dynProps.length; i++) {
    const p = dynProps[i];
    out.push({ x: p.position[0], z: p.position[2], radius: 0.8 });
  }
  return out;
}

/**
 * 60 FPS Living Sketchbook Meadow Details using THREE.InstancedMesh (1 draw call per category):
 * - Hand-drawn ink grass tufts
 * - Tiny pastel wildflowers with per-instance colors
 * - Subtle flat sketchbook stepping stones
 * Recomputes matrices ONLY when clearingRadius or layoutRevision changes; updates `.count` live from foliageDensity.
 */
export function LivingMeadowFoliage() {
  const grassRef = useRef<THREE.InstancedMesh>(null);
  const flowerHeadRef = useRef<THREE.InstancedMesh>(null);
  const flowerStemRef = useRef<THREE.InstancedMesh>(null);
  const stoneRef = useRef<THREE.InstancedMesh>(null);

  const lastRadiusRef = useRef<number>(-1);
  const lastLayoutRevRef = useRef<number>(-1);
  const lastPropCountRef = useRef<number>(-1);
  const lastDensityRef = useRef<number>(-1);
  const availCountsRef = useRef({ grass: 0, flowers: 0, stones: 0 });

  const resources = useMemo(() => {
    const gradientMap = getToonGradientMap();
    const grassGeo = buildGrassTuftGeometry();
    const grassMat = new THREE.MeshToonMaterial({
      color: '#4f5d54',
      gradientMap,
      side: THREE.DoubleSide,
    });

    const flowerHeadGeo = buildWildflowerHeadGeometry();
    const flowerHeadMat = new THREE.MeshToonMaterial({
      color: '#ffffff',
      gradientMap,
      side: THREE.DoubleSide,
    });

    const flowerStemGeo = buildWildflowerStemGeometry();
    const flowerStemMat = new THREE.MeshToonMaterial({
      color: '#5a6e5b',
      gradientMap,
      side: THREE.DoubleSide,
    });

    const stoneGeo = new THREE.CylinderGeometry(0.88, 1.0, 0.024, 7);
    stoneGeo.translate(0, 0.012, 0);
    const stoneMat = new THREE.MeshToonMaterial({
      color: '#e5e1d7',
      gradientMap,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });

    return {
      grassGeo,
      grassMat,
      flowerHeadGeo,
      flowerHeadMat,
      flowerStemGeo,
      flowerStemMat,
      stoneGeo,
      stoneMat,
    };
  }, []);

  useEffect(() => {
    return () => {
      resources.grassGeo.dispose();
      resources.grassMat.dispose();
      resources.flowerHeadGeo.dispose();
      resources.flowerHeadMat.dispose();
      resources.flowerStemGeo.dispose();
      resources.flowerStemMat.dispose();
      resources.stoneGeo.dispose();
      resources.stoneMat.dispose();
    };
  }, [resources]);

  useFrame(() => {
    const grassMesh = grassRef.current;
    const headMesh = flowerHeadRef.current;
    const stemMesh = flowerStemRef.current;
    const stoneMesh = stoneRef.current;
    if (!grassMesh || !headMesh || !stemMesh || !stoneMesh) return;

    const wCfg = miConfigRef.current.world;
    const radius = wCfg.clearingRadius;
    const density = wCfg.foliageDensity;
    const layoutRev = worldEditStore.getSnapshot().layoutRevision;
    const propCount = worldStore.getState().props.length;

    const needsRebuild =
      Math.abs(radius - lastRadiusRef.current) > 0.12 ||
      layoutRev !== lastLayoutRevRef.current ||
      propCount !== lastPropCountRef.current;

    if (needsRebuild) {
      lastRadiusRef.current = radius;
      lastLayoutRevRef.current = layoutRev;
      lastPropCountRef.current = propCount;
      lastDensityRef.current = -1; // force count sync

      const avoid = collectLivePropAvoidFootprints();
      const layout = generateMeadowDetailInstances(
        radius,
        avoid,
        MAX_GRASS,
        MAX_FLOWERS,
        MAX_STONES,
      );

      availCountsRef.current.grass = layout.grass.length;
      availCountsRef.current.flowers = layout.flowers.length;
      availCountsRef.current.stones = layout.stones.length;

      for (let i = 0; i < layout.grass.length; i++) {
        const g = layout.grass[i];
        _dummy.position.set(g.x, 0.002, g.z);
        _dummy.rotation.set(0, g.rotY, 0);
        _dummy.scale.set(g.scale, g.scale, g.scale);
        _dummy.updateMatrix();
        grassMesh.setMatrixAt(i, _dummy.matrix);
      }
      grassMesh.instanceMatrix.needsUpdate = true;

      for (let i = 0; i < layout.flowers.length; i++) {
        const f = layout.flowers[i];
        _dummy.position.set(f.x, 0.002, f.z);
        _dummy.rotation.set(0, f.rotY, 0);
        _dummy.scale.set(f.scale, f.scale, f.scale);
        _dummy.updateMatrix();
        headMesh.setMatrixAt(i, _dummy.matrix);
        stemMesh.setMatrixAt(i, _dummy.matrix);
        _color.set(WILDFLOWER_PALETTE[f.colorIndex % WILDFLOWER_PALETTE.length]);
        headMesh.setColorAt(i, _color);
      }
      headMesh.instanceMatrix.needsUpdate = true;
      stemMesh.instanceMatrix.needsUpdate = true;
      if (headMesh.instanceColor) headMesh.instanceColor.needsUpdate = true;

      for (let i = 0; i < layout.stones.length; i++) {
        const st = layout.stones[i];
        _dummy.position.set(st.x, 0.004, st.z);
        _dummy.rotation.set(0, st.rotY, 0);
        _dummy.scale.set(st.scaleX, 1, st.scaleZ);
        _dummy.updateMatrix();
        stoneMesh.setMatrixAt(i, _dummy.matrix);
      }
      stoneMesh.instanceMatrix.needsUpdate = true;
    }

    if (density !== lastDensityRef.current) {
      lastDensityRef.current = density;
      grassMesh.count = resolveVisibleFoliageCount(density, availCountsRef.current.grass);
      const flCount = resolveVisibleFoliageCount(density, availCountsRef.current.flowers);
      headMesh.count = flCount;
      stemMesh.count = flCount;
      stoneMesh.count = resolveVisibleFoliageCount(density, availCountsRef.current.stones);
    }
  });

  return (
    <group name="living_meadow_foliage">
      <instancedMesh
        ref={grassRef}
        args={[resources.grassGeo, resources.grassMat, MAX_GRASS]}
        frustumCulled={false}
        receiveShadow
      />
      <instancedMesh
        ref={flowerStemRef}
        args={[resources.flowerStemGeo, resources.flowerStemMat, MAX_FLOWERS]}
        frustumCulled={false}
      />
      <instancedMesh
        ref={flowerHeadRef}
        args={[resources.flowerHeadGeo, resources.flowerHeadMat, MAX_FLOWERS]}
        frustumCulled={false}
      />
      <instancedMesh
        ref={stoneRef}
        args={[resources.stoneGeo, resources.stoneMat, MAX_STONES]}
        frustumCulled={false}
        receiveShadow
      />
    </group>
  );
}

/**
 * Dynamic Perimeter Sketchbook Fence anchored smoothly along `clearingRadius * 0.88`.
 * Supports `partial_back`, `full_ring`, and `open_horizon` with pre-allocated InstancedMesh pools
 * (zero geometry rebuilds when dragging Space Radius slider!).
 */
export function DynamicPerimeterFence() {
  const postRef = useRef<THREE.InstancedMesh>(null);
  const postOutlineRef = useRef<THREE.InstancedMesh>(null);
  const railRef = useRef<THREE.InstancedMesh>(null);
  const railOutlineRef = useRef<THREE.InstancedMesh>(null);

  const lastRadiusRef = useRef<number>(-1);
  const lastStyleRef = useRef<PerimeterFenceStyle | null>(null);

  const resources = useMemo(() => {
    const gradientMap = getToonGradientMap();
    const outlineMat = getInkOutlineMaterial();
    const postGeo = buildFencePostGeometry();
    const railGeo = buildFenceRailsGeometry();
    const railOutlineGeo = buildFenceRailsOutlineGeometry();
    const woodMat = new THREE.MeshToonMaterial({
      color: '#f2efe7',
      gradientMap,
    });
    return { postGeo, railGeo, railOutlineGeo, woodMat, outlineMat };
  }, []);

  useEffect(() => {
    return () => {
      resources.postGeo.dispose();
      resources.railGeo.dispose();
      resources.railOutlineGeo.dispose();
      resources.woodMat.dispose();
    };
  }, [resources]);

  useFrame(() => {
    const postMesh = postRef.current;
    const postOut = postOutlineRef.current;
    const railMesh = railRef.current;
    const railOut = railOutlineRef.current;
    if (!postMesh || !postOut || !railMesh || !railOut) return;

    const wCfg = miConfigRef.current.world;
    const radius = wCfg.clearingRadius;
    const style = wCfg.fenceStyle;

    if (
      Math.abs(radius - lastRadiusRef.current) <= 0.05 &&
      style === lastStyleRef.current
    ) {
      return;
    }

    lastRadiusRef.current = radius;
    lastStyleRef.current = style;

    const layout = computeFenceLayout(radius, style);

    for (let i = 0; i < layout.posts.length; i++) {
      const p = layout.posts[i];
      _dummy.position.set(p.x, 0, p.z);
      _dummy.rotation.set(0, p.rotY, p.leanZ);
      _dummy.scale.set(1, p.heightScale, 1);
      _dummy.updateMatrix();
      postMesh.setMatrixAt(i, _dummy.matrix);

      _dummy.scale.set(1.16, p.heightScale * 1.03, 1.18);
      _dummy.updateMatrix();
      postOut.setMatrixAt(i, _dummy.matrix);
    }
    postMesh.count = layout.posts.length;
    postOut.count = layout.posts.length;
    postMesh.instanceMatrix.needsUpdate = true;
    postOut.instanceMatrix.needsUpdate = true;

    for (let i = 0; i < layout.rails.length; i++) {
      const r = layout.rails[i];
      _dummy.position.set(r.x, 0, r.z);
      _dummy.rotation.set(0, r.rotY, 0);
      _dummy.scale.set(r.length, 1, 1);
      _dummy.updateMatrix();
      railMesh.setMatrixAt(i, _dummy.matrix);
      railOut.setMatrixAt(i, _dummy.matrix);
    }
    railMesh.count = layout.rails.length;
    railOut.count = layout.rails.length;
    railMesh.instanceMatrix.needsUpdate = true;
    railOut.instanceMatrix.needsUpdate = true;
  });

  return (
    <group name="dynamic_perimeter_fence">
      <instancedMesh
        ref={postRef}
        args={[resources.postGeo, resources.woodMat, MAX_FENCE_POSTS]}
        frustumCulled={false}
        castShadow
        receiveShadow
      />
      <instancedMesh
        ref={postOutlineRef}
        args={[resources.postGeo, resources.outlineMat, MAX_FENCE_POSTS]}
        frustumCulled={false}
      />
      <instancedMesh
        ref={railRef}
        args={[resources.railGeo, resources.woodMat, MAX_FENCE_RAILS]}
        frustumCulled={false}
        castShadow
        receiveShadow
      />
      <instancedMesh
        ref={railOutlineRef}
        args={[resources.railOutlineGeo, resources.outlineMat, MAX_FENCE_RAILS]}
        frustumCulled={false}
      />
    </group>
  );
}

const HORIZON_HILLS = [
  { angle: -Math.PI * 0.92, distMult: 1.24, width: 1.05, height: 1.9, depth: 0.72 },
  { angle: -Math.PI * 0.74, distMult: 1.28, width: 1.35, height: 2.55, depth: 0.8 },
  { angle: -Math.PI * 0.56, distMult: 1.34, width: 1.6, height: 3.1, depth: 0.9 },
  { angle: -Math.PI * 0.36, distMult: 1.26, width: 1.25, height: 2.25, depth: 0.78 },
  { angle: -Math.PI * 0.16, distMult: 1.22, width: 1.1, height: 1.75, depth: 0.7 },
  { angle: Math.PI * 0.06, distMult: 1.28, width: 1.15, height: 1.65, depth: 0.68 },
  { angle: Math.PI * 0.82, distMult: 1.3, width: 1.3, height: 2.1, depth: 0.75 },
  { angle: Math.PI * 1.02, distMult: 1.24, width: 1.15, height: 1.85, depth: 0.7 },
] as const;

function resolveHorizonColor(preset: SkyThemePreset, isNight: boolean, out: THREE.Color): void {
  if (preset === 'night' || isNight) {
    out.set('#2c3348');
  } else if (preset === 'overcast') {
    out.set('#ced3dd');
  } else if (preset === 'dream') {
    out.set('#ded4ec');
  } else {
    out.set('#dde1e9');
  }
}

/**
 * Soft, low-contrast distant sketchbook paper hills floating gently outside `clearingRadius * 1.18`
 * so wide/vast meadows feel airy, deep, and grounded without obscuring the main island.
 */
export function DistantHorizonSilhouettes() {
  const rootRef = useRef<THREE.Group>(null);

  const resources = useMemo(() => {
    // Soft rolling paper hill silhouette shape
    const shape = new THREE.Shape();
    shape.moveTo(-4.8, 0);
    shape.quadraticCurveTo(-2.6, 2.2, 0, 2.55);
    shape.quadraticCurveTo(2.7, 2.1, 4.8, 0);
    shape.closePath();

    const hillGeo = new THREE.ShapeGeometry(shape, 14);
    const edgesGeo = new THREE.EdgesGeometry(hillGeo, 25);
    const hillMat = new THREE.MeshBasicMaterial({
      color: '#dde1e9',
      transparent: true,
      opacity: 0.72,
      side: THREE.DoubleSide,
      depthWrite: false,
      fog: true,
    });
    const hillLineMat = new THREE.LineBasicMaterial({
      color: '#bcc2cf',
      transparent: true,
      opacity: 0.42,
      fog: true,
    });
    return { hillGeo, edgesGeo, hillMat, hillLineMat };
  }, []);

  useEffect(() => {
    return () => {
      resources.hillGeo.dispose();
      resources.edgesGeo.dispose();
      resources.hillMat.dispose();
      resources.hillLineMat.dispose();
    };
  }, [resources]);

  useFrame(() => {
    const grp = rootRef.current;
    if (!grp) return;
    const wCfg = miConfigRef.current.world;
    const scale = Math.max(0.65, wCfg.clearingRadius / 13.0);
    // Smoothly scale the entire distant hill ring (zero geometry rebuilds!)
    grp.scale.set(scale, Math.max(0.75, Math.pow(scale, 0.72)), scale);

    const hour = resolveEffectiveCircadianHour(
      worldStore.anim.circadianHour,
      worldStore.getState().settings.sunHeight,
    );
    const vis = sampleCircadianVisuals(hour);
    resolveHorizonColor(wCfg.skyPreset, vis.isNight, _hillTint);
    resources.hillMat.color.lerp(_hillTint, 0.08);
    resources.hillLineMat.color.copy(resources.hillMat.color).multiplyScalar(0.84);
  });

  return (
    <group ref={rootRef} name="distant_horizon_silhouettes" position={[0, -0.55, 0]}>
      {HORIZON_HILLS.map((h, i) => {
        const r = 13.0 * h.distMult;
        const x = Math.cos(h.angle) * r;
        const z = Math.sin(h.angle) * r;
        const faceCenterRotY = -h.angle - Math.PI / 2;
        return (
          <group
            key={i}
            position={[x, 0, z]}
            rotation={[0, faceCenterRotY, 0]}
            scale={[h.width, h.height * 0.55, h.depth]}
          >
            <mesh geometry={resources.hillGeo} material={resources.hillMat} />
            <lineSegments geometry={resources.edgesGeo} material={resources.hillLineMat} />
          </group>
        );
      })}
    </group>
  );
}

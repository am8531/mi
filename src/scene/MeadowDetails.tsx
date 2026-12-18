import { useEffect, useMemo, useRef } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import * as THREE from 'three';
import {
  miConfigRef,
  type PerimeterFenceStyle,
  type SkyThemePreset,
} from '../config/miTuneConfig';
import { userAvatarState } from '../character/userAvatarState';
import { worldEditStore } from '../store/worldEditStore';
import { worldStore } from '../store/worldStore';
import { sampleCircadianVisuals } from '../utils/circadian';
import {
  FOOTSTEP_PUFF_POOL_SIZE,
  MEADOW_GRASS_MAX_BLADES,
  MEADOW_WILDFLOWER_MAX_TUFTS,
  SKETCHBOOK_WILDFLOWER_COLORS,
  buildCurvedGrassBladeGeometry,
  buildMergedWildflowerGeometry,
  createMeadowGrassMaterial,
  createWildflowerMaterial,
  footstepPuffBus,
  generateMeadowGrassLayout,
  generateWildflowerClusterLayout,
  resolveMeadowAtmospherePalette,
  resolveMeadowGrassBladeCount,
  resolveMeadowWildflowerCount,
  type MeadowFoliageShaderUniforms,
  type MeadowGrassDensity,
} from '../world/miMeadowPolish';
import { resolveEffectiveCircadianHour } from './gazeAndFocusMath';
import { getInkOutlineMaterial, getToonGradientMap } from './StudioMaterials';
import {
  WORLD_SPACE_DEFAULTS,
  computeFenceLayout,
  generateMeadowDetailInstances,
  resolveVisibleFoliageCount,
  type AvoidFootprint,
} from './worldSpaceMath';

const NOOP_RAYCAST: THREE.Object3D['raycast'] = () => {};

const MAX_STONES = 64;
const MAX_FENCE_POSTS = WORLD_SPACE_DEFAULTS.FENCE_MAX_POSTS;
const MAX_FENCE_RAILS = WORLD_SPACE_DEFAULTS.FENCE_MAX_POSTS;
const SUN_MOTE_COUNT = 28;

// Pre-allocated scratch helpers outside useFrame (zero per-frame allocations)
const _dummy = new THREE.Object3D();
const _color = new THREE.Color();
const _hillTint = new THREE.Color();
const _targetRoot = new THREE.Color();
const _targetTip = new THREE.Color();
const _targetSkyTint = new THREE.Color();
const _targetMoteCol = new THREE.Color();
const _puffPaperCol = new THREE.Color('#f4efe3');
const _puffGrassCol = new THREE.Color('#c9d8bc');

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

/** Matching inverted-hull outline geometry inflated around each rail's own center */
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
      id === 'bench' || id === 'gazebo' || id === 'picnic'
        ? 1.65
        : id === 'puddle' || id === 'easel' || id === 'tree'
          ? 1.3
          : 0.98;
    out.push({ x: t.x, z: t.z, radius: baseR * Math.max(0.7, t.scale) });
  }
  const dynProps = worldStore.getState().props;
  for (let i = 0; i < dynProps.length; i++) {
    const p = dynProps[i];
    out.push({ x: p.position[0], z: p.position[2], radius: 0.82 });
  }
  return out;
}

/**
 * 60 FPS GPU-Animated Living Sketchbook Meadow Details (3 draw calls total):
 * - 1 draw call: Up to 1,800 curved low-poly grass blades with rolling GPU wind waves
 *   and live 0.85m character parting around Mi and the User Avatar.
 * - 1 draw call: Up to 96 clustered pastel wildflowers synced to the exact same GPU wind shader.
 * - 1 draw call: Subtle flat sketchbook stepping stones.
 * Zero per-frame allocations and zero CPU matrix churn during animation.
 */
export function LivingMeadowFoliage() {
  const { scene } = useThree();
  const grassRef = useRef<THREE.InstancedMesh>(null);
  const flowerRef = useRef<THREE.InstancedMesh>(null);
  const stoneRef = useRef<THREE.InstancedMesh>(null);

  const lastRadiusRef = useRef<number>(-1);
  const lastLayoutRevRef = useRef<number>(-1);
  const lastPropCountRef = useRef<number>(-1);
  const lastDensityRef = useRef<number>(-1);
  const lastGrassPresetRef = useRef<MeadowGrassDensity | null>(null);
  const availCountsRef = useRef({ grass: 0, flowers: 0, stones: 0 });

  const resources = useMemo(() => {
    const gradientMap = getToonGradientMap();

    const sharedUniforms: MeadowFoliageShaderUniforms = {
      uTime: { value: 0 },
      uWindStrength: { value: 1.0 },
      uMiPos: { value: new THREE.Vector3(0, 0, 0) },
      uAvatarPos: { value: new THREE.Vector3(0, 0, 0) },
      uAvatarActive: { value: 0 },
      uRootColor: { value: new THREE.Color('#6b8e6d') },
      uTipColor: { value: new THREE.Color('#d0dcb8') },
      uSkyTint: { value: new THREE.Color('#ffffff') },
      uFogColor: { value: new THREE.Color('#f1f2f5') },
      uFogDensity: { value: 0.015 },
    };

    const grassGeo = buildCurvedGrassBladeGeometry();
    const grassShifts = new Float32Array(MEADOW_GRASS_MAX_BLADES);
    grassGeo.setAttribute('aColorShift', new THREE.InstancedBufferAttribute(grassShifts, 1));
    const grassMat = createMeadowGrassMaterial(sharedUniforms);

    const flowerGeo = buildMergedWildflowerGeometry();
    const flowerColors = new Float32Array(MEADOW_WILDFLOWER_MAX_TUFTS * 3);
    flowerGeo.setAttribute('aFlowerColor', new THREE.InstancedBufferAttribute(flowerColors, 3));
    const flowerMat = createWildflowerMaterial(sharedUniforms);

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
      sharedUniforms,
      grassGeo,
      grassShifts,
      grassMat,
      flowerGeo,
      flowerColors,
      flowerMat,
      stoneGeo,
      stoneMat,
    };
  }, []);

  useEffect(() => {
    return () => {
      resources.grassGeo.dispose();
      resources.grassMat.dispose();
      resources.flowerGeo.dispose();
      resources.flowerMat.dispose();
      resources.stoneGeo.dispose();
      resources.stoneMat.dispose();
    };
  }, [resources]);

  useFrame(({ clock }, rawDelta) => {
    const grassMesh = grassRef.current;
    const flowerMesh = flowerRef.current;
    const stoneMesh = stoneRef.current;
    if (!grassMesh || !flowerMesh || !stoneMesh) return;

    const dt = Math.min(rawDelta, 0.08);
    const wCfg = miConfigRef.current.world;
    const radius = wCfg.clearingRadius;
    const density = wCfg.foliageDensity;
    const grassPreset = wCfg.meadowGrassDensity;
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
      lastDensityRef.current = -1;
      lastGrassPresetRef.current = null;

      const avoid = collectLivePropAvoidFootprints();
      const grassLayout = generateMeadowGrassLayout(radius, MEADOW_GRASS_MAX_BLADES, avoid);
      const flowerLayout = generateWildflowerClusterLayout(
        radius,
        MEADOW_WILDFLOWER_MAX_TUFTS,
        avoid,
      );
      const stoneLayout = generateMeadowDetailInstances(radius, avoid, 0, 0, MAX_STONES);

      availCountsRef.current.grass = grassLayout.length;
      availCountsRef.current.flowers = flowerLayout.length;
      availCountsRef.current.stones = stoneLayout.stones.length;

      for (let i = 0; i < grassLayout.length; i++) {
        const g = grassLayout[i];
        _dummy.position.set(g.x, 0.001, g.z);
        _dummy.rotation.set(g.lean, g.rotY, 0);
        _dummy.scale.set(g.scaleX, g.scaleY, g.scaleX);
        _dummy.updateMatrix();
        grassMesh.setMatrixAt(i, _dummy.matrix);
        resources.grassShifts[i] = g.colorShift;
      }
      grassMesh.instanceMatrix.needsUpdate = true;
      (resources.grassGeo.getAttribute('aColorShift') as THREE.InstancedBufferAttribute).needsUpdate =
        true;

      for (let i = 0; i < flowerLayout.length; i++) {
        const f = flowerLayout[i];
        _dummy.position.set(f.x, 0.002, f.z);
        _dummy.rotation.set(0, f.rotY, 0);
        _dummy.scale.set(f.scale, f.scale, f.scale);
        _dummy.updateMatrix();
        flowerMesh.setMatrixAt(i, _dummy.matrix);
        _color.set(
          SKETCHBOOK_WILDFLOWER_COLORS[f.paletteIndex % SKETCHBOOK_WILDFLOWER_COLORS.length],
        );
        resources.flowerColors[i * 3] = _color.r;
        resources.flowerColors[i * 3 + 1] = _color.g;
        resources.flowerColors[i * 3 + 2] = _color.b;
      }
      flowerMesh.instanceMatrix.needsUpdate = true;
      (
        resources.flowerGeo.getAttribute('aFlowerColor') as THREE.InstancedBufferAttribute
      ).needsUpdate = true;

      for (let i = 0; i < stoneLayout.stones.length; i++) {
        const st = stoneLayout.stones[i];
        _dummy.position.set(st.x, 0.004, st.z);
        _dummy.rotation.set(0, st.rotY, 0);
        _dummy.scale.set(st.scaleX, 1, st.scaleZ);
        _dummy.updateMatrix();
        stoneMesh.setMatrixAt(i, _dummy.matrix);
      }
      stoneMesh.instanceMatrix.needsUpdate = true;
    }

    if (density !== lastDensityRef.current || grassPreset !== lastGrassPresetRef.current) {
      lastDensityRef.current = density;
      lastGrassPresetRef.current = grassPreset;
      const foliageFactor = density <= 0 ? 0 : Math.min(1, density / 55);
      const targetGrass = Math.round(resolveMeadowGrassBladeCount(grassPreset) * foliageFactor);
      const targetFlowers = Math.round(resolveMeadowWildflowerCount(grassPreset) * foliageFactor);
      grassMesh.count = Math.min(availCountsRef.current.grass, targetGrass);
      flowerMesh.count = Math.min(availCountsRef.current.flowers, targetFlowers);
      stoneMesh.count = resolveVisibleFoliageCount(density, availCountsRef.current.stones);
    }

    // Zero-allocation GPU shader uniform updates every frame
    const u = resources.sharedUniforms;
    u.uTime.value = clock.getElapsedTime();

    const weather = worldStore.getState().settings.weather;
    const targetWind = weather === 'drizzle' ? 1.35 : weather === 'petals' ? 1.2 : 1.0;
    u.uWindStrength.value += (targetWind - u.uWindStrength.value) * Math.min(1, dt * 4);

    const miPos = worldStore.anim.position;
    u.uMiPos.value.set(miPos[0], 0, miPos[2]);
    u.uAvatarPos.value.set(userAvatarState.x, 0, userAvatarState.z);
    u.uAvatarActive.value =
      miConfigRef.current.avatar.avatarEnabled && userAvatarState.active ? 1.0 : 0.0;

    const effectiveHour = resolveEffectiveCircadianHour(
      worldStore.anim.circadianHour,
      worldStore.getState().settings.sunHeight,
    );
    const pal = resolveMeadowAtmospherePalette(effectiveHour, wCfg.skyPreset);
    const colAlpha = Math.min(1, dt * 5.0);
    _targetRoot.set(pal.rootHex);
    _targetTip.set(pal.tipHex);
    _targetSkyTint.set(pal.skyTintHex);
    u.uRootColor.value.lerp(_targetRoot, colAlpha);
    u.uTipColor.value.lerp(_targetTip, colAlpha);
    u.uSkyTint.value.lerp(_targetSkyTint, colAlpha);

    if (scene.fog && scene.fog instanceof THREE.FogExp2) {
      u.uFogColor.value.copy(scene.fog.color);
      u.uFogDensity.value = scene.fog.density;
    }
  });

  return (
    <group name="living_meadow_foliage">
      <instancedMesh
        ref={grassRef}
        args={[resources.grassGeo, resources.grassMat, MEADOW_GRASS_MAX_BLADES]}
        frustumCulled={false}
        raycast={NOOP_RAYCAST}
      />
      <instancedMesh
        ref={flowerRef}
        args={[resources.flowerGeo, resources.flowerMat, MEADOW_WILDFLOWER_MAX_TUFTS]}
        frustumCulled={false}
        raycast={NOOP_RAYCAST}
      />
      <instancedMesh
        ref={stoneRef}
        args={[resources.stoneGeo, resources.stoneMat, MAX_STONES]}
        frustumCulled={false}
        receiveShadow
        raycast={NOOP_RAYCAST}
      />
    </group>
  );
}

/**
 * Pooled Footstep Dust / Grass Puffs (max 12 instances, 1 draw call, zero GC).
 * Emits tiny soft paper-dust / sage-grass puffs when Mi or the User Avatar trots
 * or kicks the bouncy ball.
 */
export function FootstepDustPuffs() {
  const meshRef = useRef<THREE.InstancedMesh>(null);

  const resources = useMemo(() => {
    const geo = new THREE.IcosahedronGeometry(1.0, 1);
    const mat = new THREE.MeshBasicMaterial({
      color: '#ffffff',
      transparent: true,
      opacity: 0.58,
      depthWrite: false,
      toneMapped: false,
    });
    return { geo, mat };
  }, []);

  useEffect(() => {
    return () => {
      resources.geo.dispose();
      resources.mat.dispose();
    };
  }, [resources]);

  useFrame((_, rawDelta) => {
    const mesh = meshRef.current;
    if (!mesh) return;
    const dt = Math.min(rawDelta, 0.08);
    footstepPuffBus.step(dt);

    let activeAny = false;
    const slots = footstepPuffBus.slots;
    for (let i = 0; i < slots.length; i++) {
      const s = slots[i];
      if (!s.active) {
        _dummy.position.set(0, -10, 0);
        _dummy.scale.setScalar(0.0001);
        _dummy.updateMatrix();
        mesh.setMatrixAt(i, _dummy.matrix);
        continue;
      }
      activeAny = true;
      const t = Math.min(1, s.age / s.maxAge);
      // Quick soft puff expansion followed by gentle fade-out shrink
      const envelope = t < 0.28 ? t / 0.28 : Math.max(0, 1 - (t - 0.28) / 0.72);
      const sc = Math.max(0.0001, s.baseScale * (0.45 + 0.95 * Math.sin(t * Math.PI * 0.82)) * envelope);
      _dummy.position.set(s.x, s.y, s.z);
      _dummy.rotation.set(t * 1.4, i * 0.9 + t, 0);
      _dummy.scale.set(sc * 1.15, sc * 0.75, sc * 1.15);
      _dummy.updateMatrix();
      mesh.setMatrixAt(i, _dummy.matrix);
      mesh.setColorAt(i, s.isGrassTint ? _puffGrassCol : _puffPaperCol);
    }
    mesh.visible = activeAny;
    if (activeAny) {
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    }
  });

  return (
    <instancedMesh
      ref={meshRef}
      name="footstep_dust_puffs"
      args={[resources.geo, resources.mat, FOOTSTEP_PUFF_POOL_SIZE]}
      frustumCulled={false}
      raycast={NOOP_RAYCAST}
    />
  );
}

interface SunMoteSeed {
  angle: number;
  radialRatio: number;
  baseY: number;
  phase: number;
  speed: number;
  size: number;
}

/**
 * Soft, non-intrusive ambient sun-mote / starlight flecks drifting gently through the meadow
 * (1 single InstancedMesh draw call, zero allocations, synced to circadian sky palette).
 */
export function AmbientSunMotes() {
  const meshRef = useRef<THREE.InstancedMesh>(null);

  const { geo, mat, seeds } = useMemo(() => {
    const geometry = new THREE.PlaneGeometry(0.09, 0.09);
    const material = new THREE.MeshBasicMaterial({
      color: '#fff5d8',
      transparent: true,
      opacity: 0.28,
      depthWrite: false,
      side: THREE.DoubleSide,
      toneMapped: false,
    });
    const list: SunMoteSeed[] = [];
    for (let i = 0; i < SUN_MOTE_COUNT; i++) {
      const h = (i * 2654435761) >>> 0;
      list.push({
        angle: ((h % 3600) / 3600) * Math.PI * 2,
        radialRatio: 0.12 + (((h >>> 8) % 1000) / 1000) * 0.72,
        baseY: 0.55 + (((h >>> 14) % 1000) / 1000) * 2.8,
        phase: (((h >>> 20) % 1000) / 1000) * Math.PI * 2,
        speed: 0.22 + (((h >>> 4) % 100) / 100) * 0.28,
        size: 0.6 + (((h >>> 11) % 100) / 100) * 0.85,
      });
    }
    return { geo: geometry, mat: material, seeds: list };
  }, []);

  useEffect(() => {
    return () => {
      geo.dispose();
      mat.dispose();
    };
  }, [geo, mat]);

  useFrame(({ clock, camera }, rawDelta) => {
    const mesh = meshRef.current;
    if (!mesh) return;
    const wCfg = miConfigRef.current.world;
    if (!wCfg.floatingDustEnabled) {
      mesh.visible = false;
      return;
    }
    mesh.visible = true;

    const dt = Math.min(rawDelta, 0.08);
    const t = clock.getElapsedTime();
    const radius = Math.min(24, wCfg.clearingRadius * 0.75);
    const effectiveHour = resolveEffectiveCircadianHour(
      worldStore.anim.circadianHour,
      worldStore.getState().settings.sunHeight,
    );
    const pal = resolveMeadowAtmospherePalette(effectiveHour, wCfg.skyPreset);
    _targetMoteCol.set(pal.sunMoteHex);
    mat.color.lerp(_targetMoteCol, Math.min(1, dt * 4));
    mat.opacity += (pal.sunMoteOpacity - mat.opacity) * Math.min(1, dt * 4);

    for (let i = 0; i < seeds.length; i++) {
      const s = seeds[i];
      const a = s.angle + t * 0.03 * s.speed;
      const r = radius * s.radialRatio + Math.sin(t * 0.25 + s.phase) * 0.65;
      const x = Math.cos(a) * r;
      const z = Math.sin(a) * r;
      const y = s.baseY + Math.sin(t * s.speed + s.phase) * 0.34;
      const twinkle = 0.65 + 0.35 * Math.sin(t * 1.4 * s.speed + s.phase * 2.1);
      _dummy.position.set(x, y, z);
      _dummy.quaternion.copy(camera.quaternion);
      _dummy.scale.setScalar(s.size * twinkle);
      _dummy.updateMatrix();
      mesh.setMatrixAt(i, _dummy.matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
  });

  return (
    <instancedMesh
      ref={meshRef}
      name="ambient_sun_motes"
      args={[geo, mat, SUN_MOTE_COUNT]}
      frustumCulled={false}
      raycast={NOOP_RAYCAST}
    />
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

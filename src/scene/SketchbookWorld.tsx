import { useEffect, useMemo, useRef, useState } from 'react';
import { Canvas, useFrame, useThree, type ThreeEvent } from '@react-three/fiber';
import * as THREE from 'three';
import { ChibiCharacter } from './ChibiCharacter';
import { UserAvatar } from './UserAvatar';
import { setAvatarWalkTarget, userAvatarState } from '../character/userAvatarState';
import { FloorCanvas } from './FloorCanvas';
import { EaselProp } from './EaselProp';
import { InteractiveProps } from './InteractiveProps';
import {
  FlowerGardenPatch,
  OctagonalLanternGazebo,
  PerchingOrigamiButterflies,
  PortableWarmLantern,
  StackablePhysicsBlocks,
  WindUpCarouselMusicBox,
} from './ProjectCarouselProps';
import {
  CozyPicnicBlanket,
  MeadowChimesStand,
  PaperPinwheelPatch,
  StargazingTelescope,
  ToyBlocksCluster,
} from './MeadowPlayProps';
import { CameraRig } from './CameraRig';
import {
  ESPRESSO_INK,
  getHalftonePaperTexture,
  getInkOutlineMaterial,
  getSketchCloudTexture,
  getSketchMoonTexture,
  getSketchSunBoilFrames,
  getSoftContactShadowTexture,
  getToonGradientMap,
  isSoftwareWebGL,
} from './StudioMaterials';
import { clampToIsland, ISLAND_RADIUS, LANDMARKS } from '../utils/navigation';
import { sampleAperiodicWave } from '../utils/organicMotion';
import { sampleCircadianVisuals } from '../utils/circadian';
import {
  computeDistantSkyArcPosition,
  getSunGlowHaloTexture,
} from '../world/miWorldTime';
import { createTripleTapDetector } from '../utils/tripleTapDetector';
import { useWorldStore, worldStore } from '../store/worldStore';
import { miBrainRuntime } from '../brain/miBrainRuntime';
import { miWorldModel } from '../brain/miWorldModel';
import { actionRunner } from '../ai/actionRunner';
import { soundEngine } from '../audio/soundEngine';
import {
  resolveFocusVignetteOpacity,
  resolveFogExp2Density,
  stepDampedSpring1D,
  stepDampedSpring3D,
} from './cameraFocusMath';
import {
  getCachedPropBounds,
  registerPropObjectBounds,
  unregisterPropObjectBounds,
} from './propBoundsRegistry';
import { miFirstPersonVision, useFirstPersonVision } from '../brain/miFirstPersonVision';
import {
  fillParabolicSightlinePoints,
  resolveEffectiveCircadianHour,
  resolveFocusIndicatorState,
  resolveLanternGlowFactor,
  type FocusIndicatorResolved,
} from './gazeAndFocusMath';
import type { GardenWeather, TimeOfDay } from '../types';
import { EditableWorldProp, WorldEditSceneController } from './EditableWorldProp';
import { useWorldEditStore, worldEditStore } from '../store/worldEditStore';
import { miConfigRef, useMiTuneConfig } from '../config/miTuneConfig';
import {
  AmbientSunMotes,
  DistantHorizonSilhouettes,
  DynamicPerimeterFence,
  FootstepDustPuffs,
  LivingMeadowFoliage,
} from './MeadowDetails';
import {
  computeAdaptiveFogDensity,
  computeGroundUvRepeat,
  computeShadowCameraFar,
  computeShadowFrustumHalfSize,
} from './worldSpaceMath';
import { dampSpring, getWarmPaperGroundTexture } from '../world/miMeadowPolish';
import {
  getEffectiveButterflyCount,
  isButterflyObject,
  isObjectActuallyVisible,
  pickSkyTapWhisper,
} from './raycastVisibility';
import {
  CAROUSEL_DISC_RADIUS,
  carouselLiveRef,
  useCarouselStore,
} from '../store/carouselStore';
import {
  CAROUSEL_DAYLIGHT_VOID,
  CAROUSEL_TWILIGHT_SKY,
  CAROUSEL_WINTER_SKY,
} from './carouselMaterials';
import {
  CarouselAtmosphere,
  CarouselFloatingDisc,
  CarouselMonochromeRocksAndSpikes,
  CarouselSketchySun,
  CarouselSnowAndFootprints,
} from './CarouselWorldEnvironment';
import { CarouselCanonicalProps } from './CarouselCanonicalProps';

const NOOP_RAYCAST: THREE.Object3D['raycast'] = () => {};

function setHoverCursor(active: boolean, label?: string) {
  if (typeof document === 'undefined') return;
  if (active && (worldStore.getState().drawMode || worldEditStore.isEditMode())) return;
  document.body.style.cursor = active ? 'pointer' : 'auto';
  worldStore.setHoveredLabel(active && label ? label : null);
}

/**
 * Software-WebGL frame pacer:
 * On GPU devices, R3F uses native 60fps `frameloop="always"`.
 * On CPU software WebGL (SwiftShader/llvmpipe), R3F uses `frameloop="demand"`
 * and waits for GL fence completion + 90ms before invalidating the next frame.
 */
function SoftwareWebGLPacer({
  enabled,
  intervalMs = 90,
}: {
  enabled: boolean;
  intervalMs?: number;
}) {
  const { gl, invalidate } = useThree();

  useEffect(() => {
    if (!enabled) return;
    let alive = true;
    let timerId = 0;

    const scheduleNext = () => {
      if (!alive) return;
      const ctx = gl.getContext() as WebGL2RenderingContext | null;
      if (ctx && typeof ctx.fenceSync === 'function') {
        const sync = ctx.fenceSync(ctx.SYNC_GPU_COMMANDS_COMPLETE, 0);
        ctx.flush();
        const poll = () => {
          if (!alive) {
            if (sync) ctx.deleteSync(sync);
            return;
          }
          const status = sync
            ? ctx.getSyncParameter(sync, ctx.SYNC_STATUS)
            : ctx.SIGNALED;
          if (status === ctx.UNSIGNALED) {
            timerId = window.setTimeout(poll, 8);
          } else {
            if (sync) ctx.deleteSync(sync);
            timerId = window.setTimeout(() => {
              if (!alive) return;
              invalidate();
              scheduleNext();
            }, intervalMs);
          }
        };
        timerId = window.setTimeout(poll, 8);
      } else {
        timerId = window.setTimeout(() => {
          if (!alive) return;
          invalidate();
          scheduleNext();
        }, Math.max(120, intervalMs));
      }
    };

    invalidate();
    scheduleNext();

    return () => {
      alive = false;
      clearTimeout(timerId);
    };
  }, [enabled, intervalMs, gl, invalidate]);

  return null;
}

/**
 * Synchronizes live camera FOV and passive window pointer NDC for eye tracking.
 */
function LiveRendererControls() {
  const { camera } = useThree();
  const cameraFov = useWorldStore((s) => s.settings.cameraFov);

  useEffect(() => {
    if (camera instanceof THREE.PerspectiveCamera) {
      camera.fov = cameraFov;
      camera.updateProjectionMatrix();
    }
  }, [camera, cameraFov]);

  useEffect(() => {
    const onMove = (e: PointerEvent) => {
      if (window.innerWidth <= 0 || window.innerHeight <= 0) return;
      const nx = (e.clientX / window.innerWidth) * 2 - 1;
      const ny = -(e.clientY / window.innerHeight) * 2 + 1;
      worldStore.pointerNdc[0] = nx;
      worldStore.pointerNdc[1] = ny;
    };
    window.addEventListener('pointermove', onMove, { passive: true });
    return () => window.removeEventListener('pointermove', onMove);
  }, []);

  return null;
}

/**
 * Lightweight 60fps sensory bridge (zero allocations, zero React setState):
 * Measures camera proximity, stare alignment, stare duration, orbit angular speed,
 * and pointer proximity to Mi for Mi's Embodied Neural Network.
 */
function CameraSensoryBridge() {
  const { camera } = useThree();
  const prevCamDir = useRef(new THREE.Vector3(0, 0, -1));
  const curCamDir = useRef(new THREE.Vector3());
  const toMiVec = useRef(new THREE.Vector3());
  const miProj = useRef(new THREE.Vector3());

  useFrame((_, rawDelta) => {
    const dt = Math.max(0.008, Math.min(rawDelta, 0.1));
    const anim = worldStore.anim;
    const [mx, , mz] = anim.position;

    // 1. Camera-to-Mi distance (zoom proximity)
    toMiVec.current.set(mx - camera.position.x, 1.05 - camera.position.y, mz - camera.position.z);
    const dist = toMiVec.current.length();
    anim.cameraProximity = dist;

    // 2. Dot product between camera forward ray and vector-to-Mi (is user staring straight at her?)
    camera.getWorldDirection(curCamDir.current);
    if (dist > 0.01) {
      toMiVec.current.divideScalar(dist);
      const dot = THREE.MathUtils.clamp(curCamDir.current.dot(toMiVec.current), -1, 1);
      anim.cameraStareDot = dot;
      if (dot > 0.86 && dist < 7.2) {
        anim.cameraStareDuration = Math.min(10, anim.cameraStareDuration + dt);
      } else {
        anim.cameraStareDuration = Math.max(0, anim.cameraStareDuration - dt * 1.4);
      }
    }

    // 3. Camera orbit stays rock-steady with zero dizzy/shake sensing
    anim.cameraAngularSpeed = 0;
    prevCamDir.current.copy(curCamDir.current);

    // 4. Pointer hover distance to Mi in NDC
    miProj.current.set(mx, 1.15, mz).project(camera);
    const [px, py] = worldStore.pointerNdc;
    anim.pointerNdcX = px;
    anim.pointerNdcY = py;
    const ndcDist = Math.hypot(px - miProj.current.x, py - miProj.current.y);
    anim.pointerDistToMi = THREE.MathUtils.clamp(ndcDist * 0.65, 0, 1);
  });

  return null;
}

/**
 * Continuous 24-hour circadian lighting, sky background, and fog synced seamlessly in useFrame.
 */
function AtmosphereLighting({ shadowsEnabled }: { shadowsEnabled: boolean }) {
  const { scene } = useThree();
  const initial = useMemo(() => sampleCircadianVisuals(worldStore.anim.circadianHour), []);
  const sunRef = useRef<THREE.DirectionalLight>(null);
  const hemiRef = useRef<THREE.HemisphereLight>(null);
  const rimRef = useRef<THREE.DirectionalLight>(null);

  const bgCol = useMemo(() => new THREE.Color(initial.skyColor), [initial.skyColor]);
  const tmpSunCol = useMemo(() => new THREE.Color(), []);
  const tmpHemiSky = useMemo(() => new THREE.Color(), []);
  const tmpHemiGnd = useMemo(() => new THREE.Color(), []);
  const tmpRimCol = useMemo(() => new THREE.Color(), []);
  const tmpFogCol = useMemo(() => new THREE.Color(), []);
  const tmpBgCol = useMemo(() => new THREE.Color(), []);
  const inkOutlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const tmpInkLight = useMemo(() => new THREE.Color('#787584'), []);
  const tmpInkDark = useMemo(() => new THREE.Color('#141318'), []);
  const lastShadowRadiusRef = useRef<number>(-1);
  const shadowFocusRef = useRef({ x: 0, z: 0, vx: { value: 0 }, vz: { value: 0 } });

  useEffect(() => {
    scene.background = bgCol;
  }, [scene, bgCol]);

  useFrame((_, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    const alpha = isSoftwareWebGL() ? 0.65 : 1 - Math.exp(-6.5 * dt);
    const stSettings = worldStore.getState().settings;
    const worldCfg = miConfigRef.current.world;
    const manualSunHeight = stSettings.sunHeight;
    const exposure = THREE.MathUtils.clamp(stSettings.exposure || 1.0, 0.85, 1.35);
    const skyBrightness = 0.88 + (exposure - 0.85) * 0.24;
    const effectiveHour = resolveEffectiveCircadianHour(
      worldStore.anim.circadianHour,
      manualSunHeight,
    );
    const v = sampleCircadianVisuals(effectiveHour);

    // Apply Sky Preset tinting cleanly while preserving circadian daylight baseline
    tmpBgCol.set(v.skyColor).multiplyScalar(skyBrightness);
    tmpFogCol.set(v.fogColor).multiplyScalar(skyBrightness);
    let presetSunMult = 1.0;
    let presetAmbientMult = 1.0;
    if (worldCfg.skyPreset === 'overcast') {
      tmpBgCol.lerp(tmpHemiGnd.set('#d9dde2'), 0.65);
      tmpFogCol.lerp(tmpHemiGnd.set('#d5dae0'), 0.65);
      presetSunMult = 0.72;
      presetAmbientMult = 1.15;
    } else if (worldCfg.skyPreset === 'night') {
      tmpBgCol.set('#1c2033');
      tmpFogCol.set('#1f2438');
      presetSunMult = 0.45;
      presetAmbientMult = 0.62;
    } else if (worldCfg.skyPreset === 'dream') {
      tmpBgCol.set('#f3eaf4');
      tmpFogCol.set('#efe6f2');
      presetSunMult = 0.92;
      presetAmbientMult = 1.08;
    }

    tmpBgCol.r = Math.min(1, tmpBgCol.r);
    tmpBgCol.g = Math.min(1, tmpBgCol.g);
    tmpBgCol.b = Math.min(1, tmpBgCol.b);
    if (scene.background instanceof THREE.Color) {
      scene.background.lerp(tmpBgCol, alpha);
    }

    // Live ink outline darkness tuning (zero GC)
    const inkDarkT = THREE.MathUtils.clamp((worldCfg.inkOutlineDarkness - 0.2) / 0.8, 0, 1);
    inkOutlineMat.color.copy(tmpInkLight).lerp(tmpInkDark, inkDarkT);

    if (sunRef.current) {
      tmpSunCol.set(v.sunColor);
      if (worldCfg.skyPreset === 'night') tmpSunCol.set('#b9c9ff');
      else if (worldCfg.skyPreset === 'dream') tmpSunCol.set('#ffe4f0');
      sunRef.current.color.lerp(tmpSunCol, alpha);
      sunRef.current.intensity = THREE.MathUtils.lerp(
        sunRef.current.intensity,
        v.sunIntensity * exposure * worldCfg.directionalLightIntensity * presetSunMult,
        alpha,
      );
      const skyArc = computeDistantSkyArcPosition(
        effectiveHour,
        worldCfg.clearingRadius,
        manualSunHeight,
      );
      const useMoonDir = skyArc.sunOpacity <= 0.05 && skyArc.moonOpacity > 0.05;
      const lightDir = useMoonDir ? skyArc.moonLightDir : skyArc.sunLightDir;
      const sunDistScale = Math.max(1.0, Math.min(1.85, worldCfg.clearingRadius / 13.0));
      const lightReach = 14.5 * sunDistScale;
      const sunLightX = lightDir[0] * lightReach;
      const sunLightY = Math.max(6.4, lightDir[1] * lightReach * 1.45);
      // Keep directional light slightly forward-elevated so characters & meadow props catch warm modeling
      const sunLightZ = Math.abs(lightDir[2]) * lightReach * 0.65;

      // Track the active meadow focal center (Mi or Mi+Avatar midpoint) so crisp shadows
      // follow characters smoothly across the 30m Vast Meadow without shadow-map swimming.
      const miPos = worldStore.anim.position;
      const hasAvatar = miConfigRef.current.avatar.avatarEnabled && userAvatarState.active;
      const goalFocusX = hasAvatar ? (miPos[0] + userAvatarState.x) * 0.5 : miPos[0];
      const goalFocusZ = hasAvatar ? (miPos[2] + userAvatarState.z) * 0.5 : miPos[2];
      const sf = shadowFocusRef.current;
      sf.x = dampSpring(sf.x, goalFocusX, sf.vx, 0.35, dt);
      sf.z = dampSpring(sf.z, goalFocusZ, sf.vz, 0.35, dt);

      sunRef.current.position.set(sf.x + sunLightX, sunLightY, sf.z + sunLightZ);
      sunRef.current.target.position.set(sf.x, 0, sf.z);
      sunRef.current.target.updateMatrixWorld();

      // Dynamically resize tight orthographic shadow frustum ONLY when clearingRadius changes
      if (Math.abs(worldCfg.clearingRadius - lastShadowRadiusRef.current) > 0.1) {
        lastShadowRadiusRef.current = worldCfg.clearingRadius;
        const half = Math.min(16.5, computeShadowFrustumHalfSize(worldCfg.clearingRadius));
        const cam = sunRef.current.shadow.camera;
        cam.left = -half;
        cam.right = half;
        cam.top = half;
        cam.bottom = -half;
        cam.far = computeShadowCameraFar(worldCfg.clearingRadius);
        cam.updateProjectionMatrix();
      }
    }
    if (hemiRef.current) {
      tmpHemiSky.set(v.hemiSky);
      tmpHemiGnd.set(v.hemiGround);
      if (worldCfg.skyPreset === 'night') {
        tmpHemiSky.set('#6474a8');
        tmpHemiGnd.set('#272b3e');
      } else if (worldCfg.skyPreset === 'dream') {
        tmpHemiSky.set('#f9e7f5');
        tmpHemiGnd.set('#dfd7ec');
      }
      hemiRef.current.color.lerp(tmpHemiSky, alpha);
      hemiRef.current.groundColor.lerp(tmpHemiGnd, alpha);
      hemiRef.current.intensity = THREE.MathUtils.lerp(
        hemiRef.current.intensity,
        v.hemiIntensity * exposure * worldCfg.ambientLightIntensity * presetAmbientMult,
        alpha,
      );
    }
    if (rimRef.current) {
      tmpRimCol.set(v.rimColor);
      rimRef.current.color.lerp(tmpRimCol, alpha);
      rimRef.current.intensity = THREE.MathUtils.lerp(
        rimRef.current.intensity,
        v.rimIntensity * exposure * worldCfg.directionalLightIntensity,
        alpha,
      );
    }
    if (scene.fog && scene.fog instanceof THREE.FogExp2) {
      // Blend fog softly toward live background color for seamless horizon melting across all sky phases
      tmpFogCol.lerp(tmpBgCol, 0.35);
      tmpFogCol.r = Math.min(1, tmpFogCol.r);
      tmpFogCol.g = Math.min(1, tmpFogCol.g);
      tmpFogCol.b = Math.min(1, tmpFogCol.b);
      scene.fog.color.lerp(tmpFogCol, alpha);
      const baseDensity = resolveFogExp2Density({
        isNight: v.isNight || worldCfg.skyPreset === 'night',
        weatherMode: stSettings.weather,
      });
      const rawDensity =
        Math.abs(worldCfg.fogDensity - 0.021) > 0.0005 ? worldCfg.fogDensity : baseDensity;
      const adaptiveDensity = computeAdaptiveFogDensity(rawDensity, worldCfg.clearingRadius);
      scene.fog.density = THREE.MathUtils.lerp(scene.fog.density, adaptiveDensity, alpha);
    }
  });

  return (
    <>
      <fogExp2 attach="fog" args={[initial.fogColor, 0.014]} />
      <hemisphereLight
        ref={hemiRef}
        args={[initial.hemiSky, initial.hemiGround, initial.hemiIntensity]}
      />
      <directionalLight
        ref={sunRef}
        position={[6, 12, 8]}
        intensity={initial.sunIntensity}
        color={initial.sunColor}
        castShadow={shadowsEnabled}
        shadow-mapSize={[1024, 1024]}
        shadow-radius={3.5}
        shadow-camera-left={-15}
        shadow-camera-right={15}
        shadow-camera-top={15}
        shadow-camera-bottom={-15}
        shadow-camera-near={1}
        shadow-camera-far={48}
        shadow-bias={-0.0004}
        shadow-normalBias={0.018}
      />
      <directionalLight
        ref={rimRef}
        position={[-8, 6, -8]}
        intensity={initial.rimIntensity}
        color={initial.rimColor}
      />
    </>
  );
}

/**
 * Continuous 24-hour sky sun, soft atmospheric halo & crescent moon arcing gracefully
 * along a distant sky dome (>= 90m, well beyond the 30m meadow horizon, fence & trees).
 */
function SketchyInkSunAndMoon() {
  const treeShakeSeq = useWorldStore((s) => s.treeShakeSeq);
  const sunGlowRef = useRef<THREE.Sprite>(null);
  const sunRef = useRef<THREE.Sprite>(null);
  const moonRef = useRef<THREE.Sprite>(null);
  const sunFrames = useMemo(() => getSketchSunBoilFrames(), []);
  const sunGlowTex = useMemo(() => getSunGlowHaloTexture(), []);
  const moonTex = useMemo(() => getSketchMoonTexture(), []);
  const pulseRef = useRef(0);
  const prevSeqRef = useRef(treeShakeSeq);
  const lastBoilFrameRef = useRef(0);

  useFrame(({ clock }, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    const t = clock.getElapsedTime();
    if (treeShakeSeq !== prevSeqRef.current) {
      prevSeqRef.current = treeShakeSeq;
      pulseRef.current = 1.0;
    }
    pulseRef.current = Math.max(0, pulseRef.current - dt * 1.4);

    const manualSunHeight = worldStore.getState().settings.sunHeight;
    const effectiveHour =
      manualSunHeight !== null ? 6.5 + manualSunHeight * 6.5 : worldStore.anim.circadianHour;
    const clearingRadius = miConfigRef.current.world.clearingRadius;
    const skyPreset = miConfigRef.current.world.skyPreset;
    const skyArc = computeDistantSkyArcPosition(effectiveHour, clearingRadius, manualSunHeight);

    const driftScale = skyArc.skyRadius / 90.0;
    const driftY = sampleAperiodicWave(t * 0.45, 1.3) * 0.42 * driftScale;
    const driftX = sampleAperiodicWave(t * 0.34, 4.1) * 0.32 * driftScale;
    // 6 FPS hand-drawn line boil frame stepping for the wobbly sky sun rays
    const boilFrame = Math.floor(t * 6) % sunFrames.length;

    const effectiveSunOpacity = skyPreset === 'night' ? 0 : skyArc.sunOpacity;
    const effectiveMoonOpacity =
      skyPreset === 'night' ? Math.max(0.88, skyArc.moonOpacity) : skyArc.moonOpacity;

    const sunX = skyArc.sunPos[0] + driftX;
    const sunY = skyArc.sunPos[1] + driftY;
    const sunZ = skyArc.sunPos[2];

    if (sunGlowRef.current) {
      const showGlow = effectiveSunOpacity > 0.02;
      sunGlowRef.current.visible = showGlow;
      if (showGlow) {
        // Place halo slightly behind the sun disk on the distant sky dome
        sunGlowRef.current.position.set(sunX, sunY, sunZ - 0.8);
        const haloPulse = 1 + Math.sin(t * 0.85) * 0.03 + Math.sin(pulseRef.current * Math.PI) * 0.14;
        const glowSc = skyArc.sunGlowScale * haloPulse;
        sunGlowRef.current.scale.set(glowSc, glowSc, 1);
        sunGlowRef.current.material.opacity = effectiveSunOpacity * 0.62;
      }
    }

    if (sunRef.current) {
      const showSun = effectiveSunOpacity > 0.02;
      sunRef.current.visible = showSun;
      if (showSun) {
        sunRef.current.position.set(sunX, sunY, sunZ);
        const sc = skyArc.sunScale * (1 + Math.sin(pulseRef.current * Math.PI) * 0.14);
        sunRef.current.scale.set(sc, sc, 1);
        if (boilFrame !== lastBoilFrameRef.current) {
          lastBoilFrameRef.current = boilFrame;
          sunRef.current.material.map = sunFrames[boilFrame];
          sunRef.current.material.needsUpdate = true;
        }
        sunRef.current.material.rotation =
          sampleAperiodicWave(t * 0.35, 2.7) * 0.14 +
          (boilFrame - 1) * 0.025 +
          pulseRef.current * 0.4;
        sunRef.current.material.opacity = effectiveSunOpacity * 0.96;
      }
    }

    if (moonRef.current) {
      const showMoon = effectiveMoonOpacity > 0.02;
      moonRef.current.visible = showMoon;
      if (showMoon) {
        moonRef.current.position.set(
          skyArc.moonPos[0] - driftX,
          skyArc.moonPos[1] + driftY,
          skyArc.moonPos[2],
        );
        moonRef.current.scale.set(skyArc.moonScale, skyArc.moonScale, 1);
        moonRef.current.material.opacity = effectiveMoonOpacity * 0.94;
      }
    }
  });

  return (
    <group>
      <sprite
        ref={sunGlowRef}
        position={[-16, 26, -86]}
        scale={[32, 32, 1]}
        renderOrder={-3}
        raycast={NOOP_RAYCAST}
      >
        <spriteMaterial
          map={sunGlowTex}
          transparent
          fog={false}
          depthWrite={false}
          color="#fff3d6"
          toneMapped={false}
        />
      </sprite>
      <sprite
        ref={sunRef}
        position={[-16, 26, -85]}
        scale={[13, 13, 1]}
        renderOrder={-2}
        onPointerOver={(e) => {
          e.stopPropagation();
          setHoverCursor(true, 'paper sun · tap');
        }}
        onPointerOut={() => setHoverCursor(false)}
        onClick={(e) => {
          if (worldEditStore.isEditMode()) return;
          if (worldStore.getState().drawMode || e.delta > 6) return;
          e.stopPropagation();
          soundEngine.unlock();
          worldStore.shakeBlossomTree();
        }}
      >
        <spriteMaterial
          map={sunFrames[0]}
          transparent
          fog={false}
          depthWrite={false}
          color="#ffffff"
          toneMapped={false}
        />
      </sprite>
      <sprite
        ref={moonRef}
        position={[18, 28, -86]}
        scale={[10.6, 10.6, 1]}
        renderOrder={-2}
        visible={false}
      >
        <spriteMaterial
          map={moonTex}
          transparent
          fog={false}
          depthWrite={false}
          color="#eef1ff"
          toneMapped={false}
        />
      </sprite>
    </group>
  );
}

/**
 * Subtle dark-ink expanding ring when tapping the blank white paper ground (no walk!).
 */
function WalkRippleIndicator() {
  const walkRipple = useWorldStore((s) => s.walkRipple);
  const meshRef = useRef<THREE.Mesh>(null);
  const matRef = useRef<THREE.MeshBasicMaterial>(null);
  const ageRef = useRef(2);
  const prevSeqRef = useRef(0);

  useFrame((_, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    if (walkRipple && walkRipple.seq !== prevSeqRef.current) {
      prevSeqRef.current = walkRipple.seq;
      ageRef.current = 0;
    }
    if (!meshRef.current || !matRef.current || !walkRipple) return;

    if (ageRef.current < 1.0) {
      ageRef.current += dt;
      const p = Math.min(1, ageRef.current / 1.0);
      meshRef.current.visible = true;
      meshRef.current.position.set(walkRipple.x, 0.025, walkRipple.z);
      meshRef.current.scale.setScalar(0.32 + p * 1.05);
      matRef.current.opacity = (1 - p) * 0.55;
    } else {
      meshRef.current.visible = false;
    }
  });

  return (
    <mesh
      ref={meshRef}
      raycast={NOOP_RAYCAST}
      userData={{ isVisualHelper: true }}
      rotation={[-Math.PI / 2, 0, 0]}
      visible={false}
      renderOrder={4}
    >
      <ringGeometry args={[0.24, 0.29, 28]} />
      <meshBasicMaterial
        ref={matRef}
        color={ESPRESSO_INK}
        transparent
        opacity={0.5}
        depthWrite={false}
        toneMapped={false}
      />
    </mesh>
  );
}

/**
 * Stark hand-drawn circular paper island tinted smoothly by the 24-hour circadian cycle.
 * Tapping open paper registers a tactile `floor_tap` cue so Mi's neural policy can trot over!
 */
function FloatingPaperIsland() {
  const warmPaperTex = useMemo(() => getWarmPaperGroundTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const islandRootRef = useRef<THREE.Group>(null);
  const floorMatRef = useRef<THREE.MeshLambertMaterial>(null);
  const underMatRef = useRef<THREE.MeshBasicMaterial>(null);
  const tmpCol = useMemo(() => new THREE.Color(), []);
  const tmpEmissive = useMemo(() => new THREE.Color(), []);
  const tmpDreamCol = useMemo(() => new THREE.Color('#f7eef8'), []);
  const lastUvRadiusRef = useRef<number>(-1);

  useFrame((_, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    const alpha = isSoftwareWebGL() ? 0.65 : 1 - Math.exp(-6.5 * dt);
    const stSettings = worldStore.getState().settings;
    const worldCfg = miConfigRef.current.world;
    if (islandRootRef.current) {
      const targetScale = THREE.MathUtils.clamp(worldCfg.clearingRadius / ISLAND_RADIUS, 0.45, 3.0);
      const cur = islandRootRef.current.scale.x;
      const next = cur + (targetScale - cur) * Math.min(1, dt * 8);
      islandRootRef.current.scale.set(next, 1, next);
    }
    if (Math.abs(worldCfg.clearingRadius - lastUvRadiusRef.current) > 0.2) {
      lastUvRadiusRef.current = worldCfg.clearingRadius;
      const uvRep = computeGroundUvRepeat(worldCfg.clearingRadius) * 1.15;
      warmPaperTex.repeat.set(uvRep, uvRep);
    }
    const effectiveHour = resolveEffectiveCircadianHour(
      worldStore.anim.circadianHour,
      stSettings.sunHeight,
    );
    const exposure = THREE.MathUtils.clamp(stSettings.exposure || 1.0, 0.85, 1.35);
    const paperBrightness = 0.88 + (exposure - 0.85) * 0.2;
    const v = sampleCircadianVisuals(effectiveHour);
    if (floorMatRef.current) {
      const isNightLike = v.isNight || worldCfg.skyPreset === 'night';
      tmpCol.set(v.paperTint).multiplyScalar(paperBrightness);
      if (worldCfg.skyPreset === 'night') tmpCol.multiplyScalar(0.62);
      else if (worldCfg.skyPreset === 'dream') tmpCol.lerp(tmpDreamCol, 0.25);
      tmpCol.r = Math.min(1, tmpCol.r);
      tmpCol.g = Math.min(1, tmpCol.g);
      tmpCol.b = Math.min(1, tmpCol.b);
      floorMatRef.current.color.lerp(tmpCol, alpha);
      // Soft self-lit warm paper floor lift keeps shadows crisp and soft without muddying paper white
      tmpEmissive.copy(tmpCol);
      floorMatRef.current.emissive.lerp(tmpEmissive, alpha);
      const targetEmissive = isNightLike ? 0.16 : 0.42;
      floorMatRef.current.emissiveIntensity +=
        (targetEmissive - floorMatRef.current.emissiveIntensity) * alpha;
    }
    if (underMatRef.current) {
      tmpCol.set(v.undersideTint);
      underMatRef.current.color.lerp(tmpCol, alpha);
    }
  });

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
    // When Walk With Mi avatar mode is active, tapping empty ground walks the user's avatar
    // smoothly to that spot with a delicate fading ink ring instead of triggering a ground poke.
    if (miConfigRef.current.avatar.avatarEnabled && userAvatarState.active) {
      const clamped = setAvatarWalkTarget(
        e.point.x,
        e.point.z,
        miConfigRef.current.world.clearingRadius,
      );
      worldStore.triggerWalkRipple(clamped.x, clamped.z);
      soundEngine.playPaperPop();
      return;
    }
    if (st.cameraFocus === 'easel' || st.cameraFocus === 'floor' || st.cameraFocus === 'focus') {
      worldStore.setCameraFocus('auto');
      worldStore.setAutoCameraTarget(null);
    }
    worldStore.pokeGround(e.point.x, e.point.z);
    miBrainRuntime.recordTouchGesture('floor_tap', {
      worldPos: [e.point.x, 0, e.point.z],
    });
  };

  return (
    <group ref={islandRootRef}>
      {/* Warm cold-press watercolor paper circular floor flush at y = 0 with soft shadow reception */}
      <mesh
        position={[0, 0.0, 0]}
        rotation={[-Math.PI / 2, 0, 0]}
        receiveShadow
        onClick={handleGroundClick}
      >
        <circleGeometry args={[ISLAND_RADIUS, 72]} />
        <meshLambertMaterial
          ref={floorMatRef}
          map={warmPaperTex}
          color="#f6f3eb"
          emissive="#f6f3eb"
          emissiveIntensity={0.42}
          toneMapped={false}
        />
      </mesh>

      {/* Crisp black-ink horizon rim ring right around the paper circle */}
      <mesh position={[0, 0.008, 0]} rotation={[-Math.PI / 2, 0, 0]} raycast={NOOP_RAYCAST}>
        <ringGeometry args={[ISLAND_RADIUS - 0.06, ISLAND_RADIUS + 0.04, 72]} />
        <meshBasicMaterial color={ESPRESSO_INK} toneMapped={false} />
      </mesh>

      {/* Minimalist pale underside slab so low camera angles stay grounded */}
      <mesh position={[0, -0.22, 0]}>
        <cylinderGeometry args={[ISLAND_RADIUS - 0.03, ISLAND_RADIUS * 0.86, 0.42, 48]} />
        <meshBasicMaterial ref={underMatRef} color="#e6e4de" toneMapped={false} />
      </mesh>
      <mesh position={[0, -0.22, 0]} material={outlineMat} scale={[1.001, 1.02, 1.001]}>
        <cylinderGeometry args={[ISLAND_RADIUS - 0.03, ISLAND_RADIUS * 0.86, 0.42, 48]} />
      </mesh>
    </group>
  );
}

/**
 * Minimalist ink-outlined monochrome park bench with a tiny folded paper letter on the seat.
 */
function MinimalistInkBench() {
  const groupRef = useRef<THREE.Group>(null);
  const halftoneTex = useMemo(() => getHalftonePaperTexture(), []);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  const materials = useMemo(() => {
    const slat = new THREE.MeshToonMaterial({
      color: '#e8e6df',
      map: halftoneTex,
      gradientMap: toonGrad,
    });
    const iron = new THREE.MeshToonMaterial({
      color: '#c9c7c0',
      gradientMap: toonGrad,
    });
    const note = new THREE.MeshBasicMaterial({
      color: '#fdfcf9',
      toneMapped: false,
    });
    return { slat, iron, note };
  }, [halftoneTex, toonGrad]);

  useEffect(() => {
    registerPropObjectBounds('bench', groupRef.current, { minRadius: 0.9, maxRadius: 1.35 });
    return () => {
      unregisterPropObjectBounds('bench');
      materials.slat.dispose();
      materials.iron.dispose();
      materials.note.dispose();
    };
  }, [materials]);

  return (
    <group
      ref={groupRef}
      position={[4.75, 0, -3.9]}
      rotation={[0, -0.65, 0]}
      onPointerOver={(e) => {
        e.stopPropagation();
        setHoverCursor(true, 'bench · invite mi to sit');
      }}
      onPointerOut={() => setHoverCursor(false)}
      onClick={(e) => {
        if (worldEditStore.isEditMode()) return;
        if (worldStore.getState().drawMode || e.delta > 6) return;
        e.stopPropagation();
        soundEngine.unlock();
        if (miConfigRef.current.camera.tapToFocusEnabled) {
          worldStore.focusLandmark('bench', { inspected: true });
        }
        const bPos = worldEditStore.getEffectiveLandmarkXZ('bench');
        worldStore.commandWalkTo(bPos.x, bPos.z, true);
      }}
    >
      <mesh position={[0, 0.012, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <planeGeometry args={[2.5, 1.25]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.4} depthWrite={false} />
      </mesh>

      {/* Seat Slats + Ink Outlines */}
      {[-0.18, 0.0, 0.18].map((zOff, i) => (
        <group key={`seat_${i}`} position={[0, 0.48, zOff]}>
          <mesh material={materials.slat} castShadow receiveShadow>
            <boxGeometry args={[2.05, 0.065, 0.14]} />
          </mesh>
          <mesh material={outlineMat} scale={[1.012, 1.18, 1.11]}>
            <boxGeometry args={[2.05, 0.065, 0.14]} />
          </mesh>
        </group>
      ))}

      {/* Backrest Slats + Ink Outlines */}
      {[0.78, 0.98].map((yOff, i) => (
        <group key={`back_${i}`} position={[0, yOff, -0.26]} rotation={[0.14, 0, 0]}>
          <mesh material={materials.slat} castShadow>
            <boxGeometry args={[2.05, 0.13, 0.055]} />
          </mesh>
          <mesh material={outlineMat} scale={[1.012, 1.12, 1.2]}>
            <boxGeometry args={[2.05, 0.13, 0.055]} />
          </mesh>
        </group>
      ))}

      {/* Minimalist Side Legs + Armrests */}
      {[-0.86, 0.86].map((xOff, i) => (
        <group key={`leg_${i}`} position={[xOff, 0, 0]}>
          <mesh position={[0, 0.24, 0.22]} material={materials.iron} castShadow>
            <boxGeometry args={[0.075, 0.48, 0.075]} />
          </mesh>
          <mesh position={[0, 0.24, 0.22]} material={outlineMat} scale={[1.16, 1.03, 1.16]}>
            <boxGeometry args={[0.075, 0.48, 0.075]} />
          </mesh>

          <mesh position={[0, 0.56, -0.25]} material={materials.iron} castShadow>
            <boxGeometry args={[0.075, 1.12, 0.075]} />
          </mesh>
          <mesh position={[0, 0.56, -0.25]} material={outlineMat} scale={[1.16, 1.015, 1.16]}>
            <boxGeometry args={[0.075, 1.12, 0.075]} />
          </mesh>

          <mesh position={[0, 0.46, 0]} material={materials.iron}>
            <boxGeometry args={[0.07, 0.06, 0.54]} />
          </mesh>
          <mesh position={[0, 0.46, 0]} material={outlineMat} scale={[1.16, 1.18, 1.03]}>
            <boxGeometry args={[0.07, 0.06, 0.54]} />
          </mesh>
        </group>
      ))}

      {/* Tiny folded paper letter resting quietly on the right end of the bench */}
      <group position={[0.62, 0.525, 0.04]} rotation={[0, 0.28, 0]}>
        <mesh material={materials.note}>
          <boxGeometry args={[0.26, 0.018, 0.18]} />
        </mesh>
        <mesh material={outlineMat} scale={[1.07, 1.45, 1.08]}>
          <boxGeometry args={[0.26, 0.018, 0.18]} />
        </mesh>
      </group>
    </group>
  );
}

/**
 * Minimalist ink-outlined monochrome tin mailbox on the right side (opens on click!).
 */
function MinimalistInkMailbox() {
  const groupRef = useRef<THREE.Group>(null);
  const mailboxOpen = useWorldStore((s) => s.mailboxOpen);
  const letterCount = useWorldStore((s) => s.mailboxLetters.length);
  const doorRef = useRef<THREE.Group>(null);
  const flagRef = useRef<THREE.Group>(null);

  const halftoneTex = useMemo(() => getHalftonePaperTexture(), []);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  const materials = useMemo(() => {
    const body = new THREE.MeshToonMaterial({
      color: '#e4e2dc',
      map: halftoneTex,
      gradientMap: toonGrad,
    });
    const post = new THREE.MeshToonMaterial({
      color: '#d4d2cb',
      gradientMap: toonGrad,
    });
    const flag = new THREE.MeshToonMaterial({
      color: '#5a2f52',
      gradientMap: toonGrad,
    });
    const letter = new THREE.MeshBasicMaterial({
      color: '#fdfcf8',
      toneMapped: false,
    });
    return { body, post, flag, letter };
  }, [halftoneTex, toonGrad]);

  useEffect(() => {
    registerPropObjectBounds('mailbox', groupRef.current, { minRadius: 0.42, maxRadius: 0.72 });
    return () => {
      unregisterPropObjectBounds('mailbox');
      materials.body.dispose();
      materials.post.dispose();
      materials.flag.dispose();
      materials.letter.dispose();
    };
  }, [materials]);

  useFrame((_, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    if (doorRef.current) {
      doorRef.current.rotation.x = THREE.MathUtils.damp(
        doorRef.current.rotation.x,
        mailboxOpen ? 1.4 : 0,
        9,
        dt,
      );
    }
    if (flagRef.current) {
      const flagUp = letterCount > 0 && !mailboxOpen;
      flagRef.current.rotation.x = THREE.MathUtils.damp(
        flagRef.current.rotation.x,
        flagUp ? 0 : -1.3,
        8,
        dt,
      );
    }
  });

  return (
    <group
      ref={groupRef}
      position={[LANDMARKS.mailbox.x, 0, LANDMARKS.mailbox.z]}
      rotation={[0, -1.05, 0]}
      onPointerOver={(e) => {
        e.stopPropagation();
        setHoverCursor(
          true,
          mailboxOpen ? 'mailbox · tap to close' : `mailbox (${letterCount}) · tap`,
        );
      }}
      onPointerOut={() => setHoverCursor(false)}
      onClick={(e) => {
        if (worldEditStore.isEditMode()) return;
        if (worldStore.getState().drawMode || e.delta > 6) return;
        e.stopPropagation();
        soundEngine.unlock();
        worldStore.checkMailbox();
      }}
    >
      <mesh position={[0, 0.012, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[0.52, 20]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.4} depthWrite={false} />
      </mesh>

      {/* Post + Ink Outline */}
      <mesh position={[0, 0.52, 0]} material={materials.post} castShadow>
        <boxGeometry args={[0.095, 1.04, 0.095]} />
      </mesh>
      <mesh position={[0, 0.52, 0]} material={outlineMat} scale={[1.25, 1.02, 1.25]}>
        <boxGeometry args={[0.095, 1.04, 0.095]} />
      </mesh>

      {/* Rounded Tin Box + Ink Outline */}
      <group position={[0, 1.12, 0]}>
        <mesh material={materials.body} castShadow>
          <boxGeometry args={[0.32, 0.22, 0.52]} />
        </mesh>
        <mesh material={outlineMat} scale={[1.08, 1.1, 1.05]}>
          <boxGeometry args={[0.32, 0.22, 0.52]} />
        </mesh>

        <mesh position={[0, 0.11, 0]} rotation={[Math.PI / 2, 0, 0]} material={materials.body} castShadow>
          <cylinderGeometry args={[0.16, 0.16, 0.52, 16, 1, false, 0, Math.PI]} />
        </mesh>
        <mesh
          position={[0, 0.11, 0]}
          rotation={[Math.PI / 2, 0, 0]}
          material={outlineMat}
          scale={[1.08, 1.05, 1.08]}
        >
          <cylinderGeometry args={[0.16, 0.16, 0.52, 16, 1, false, 0, Math.PI]} />
        </mesh>

        {/* Hinged Front Flap */}
        <group ref={doorRef} position={[0, -0.1, 0.265]}>
          <mesh position={[0, 0.15, 0]} material={materials.body}>
            <boxGeometry args={[0.3, 0.3, 0.028]} />
          </mesh>
          <mesh position={[0, 0.15, 0]} material={outlineMat} scale={[1.08, 1.08, 1.6]}>
            <boxGeometry args={[0.3, 0.3, 0.028]} />
          </mesh>
        </group>

        {/* Peeking paper letters when open */}
        {mailboxOpen && letterCount > 0 && (
          <group position={[0, 0.0, 0.24]} rotation={[0.12, 0.1, 0.06]}>
            <mesh material={materials.letter}>
              <boxGeometry args={[0.21, 0.03, 0.24]} />
            </mesh>
            <mesh material={outlineMat} scale={[1.08, 1.6, 1.08]}>
              <boxGeometry args={[0.21, 0.03, 0.24]} />
            </mesh>
          </group>
        )}

        {/* Muted Plum Signal Flag */}
        <group ref={flagRef} position={[0.18, 0.04, 0.08]}>
          <mesh position={[0, 0.12, 0]} material={materials.flag}>
            <boxGeometry args={[0.022, 0.24, 0.024]} />
          </mesh>
          <mesh position={[0, 0.21, 0.055]} material={materials.flag}>
            <boxGeometry args={[0.024, 0.075, 0.1]} />
          </mesh>
        </group>
      </group>
    </group>
  );
}

/**
 * Iconic cluster of small halftone-gray stacked blocks (right side of the void, beside the gray ball — Video 1).
 */
function StackedGrayBlocks() {
  const halftoneTex = useMemo(() => getHalftonePaperTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  const mat = useMemo(
    () =>
      new THREE.MeshToonMaterial({
        color: '#dfddd6',
        map: halftoneTex,
        gradientMap: toonGrad,
      }),
    [halftoneTex, toonGrad],
  );

  useEffect(() => () => mat.dispose(), [mat]);

  const blocks: { pos: [number, number, number]; size: [number, number, number]; rot: number }[] = [
    { pos: [0, 0.16, 0], size: [0.36, 0.32, 0.36], rot: 0.22 },
    { pos: [0.42, 0.12, 0.16], size: [0.28, 0.24, 0.28], rot: -0.35 },
    { pos: [0.06, 0.44, -0.02], size: [0.24, 0.24, 0.24], rot: -0.18 },
  ];

  return (
    <group
      position={[2.95, 0, -2.15]}
      onPointerOver={(e) => {
        e.stopPropagation();
        setHoverCursor(true, 'stacked blocks · tap');
      }}
      onPointerOut={() => setHoverCursor(false)}
      onClick={(e) => {
        if (worldEditStore.isEditMode()) return;
        if (worldStore.getState().drawMode || e.delta > 6) return;
        e.stopPropagation();
        soundEngine.unlock();
        const pos = worldEditStore.getEffectiveLandmarkXZ('blocks');
        worldStore.boopToadstool(pos.x, pos.z);
      }}
    >
      {blocks.map((b, i) => (
        <group key={`blk_${i}`} position={b.pos} rotation={[0, b.rot, 0]}>
          <mesh material={mat} castShadow receiveShadow>
            <boxGeometry args={b.size} />
          </mesh>
          <mesh material={outlineMat} scale={[1.07, 1.07, 1.07]}>
            <boxGeometry args={b.size} />
          </mesh>
        </group>
      ))}
    </group>
  );
}

/**
 * Sparse smooth halftone-gray faceted stones & tiny hand-drawn black-ink grass tufts
 * matching the quiet minimalist paper floor from both videos.
 */
function MinimalistStonesAndGrass() {
  const halftoneTex = useMemo(() => getHalftonePaperTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);
  const stoneRefs = useRef<(THREE.Group | null)[]>([]);
  const lastStoneRadiusRef = useRef<number>(-1);

  const stoneMat = useMemo(
    () =>
      new THREE.MeshToonMaterial({
        color: '#dcdad3',
        map: halftoneTex,
        gradientMap: toonGrad,
      }),
    [halftoneTex, toonGrad],
  );

  useEffect(() => {
    return () => {
      stoneMat.dispose();
    };
  }, [stoneMat]);

  const stones = useMemo(
    (): { pos: [number, number, number]; scale: [number, number, number]; rot: number }[] => [
      { pos: [-6.8, 0.36, -4.2], scale: [1.15, 0.68, 0.95], rot: 0.4 },
      { pos: [-7.6, 0.3, 2.4], scale: [0.95, 0.58, 0.88], rot: 1.5 },
      { pos: [6.9, 0.34, 3.1], scale: [1.05, 0.62, 0.92], rot: -0.7 },
    ],
    [],
  );

  // Keep decorative edge boulders gracefully near the perimeter as clearingRadius expands
  useFrame(() => {
    const r = miConfigRef.current.world.clearingRadius;
    if (Math.abs(r - lastStoneRadiusRef.current) <= 0.08) return;
    lastStoneRadiusRef.current = r;
    const mult = Math.max(0.68, (r * 0.78) / 8.0);
    for (let i = 0; i < stones.length; i++) {
      const grp = stoneRefs.current[i];
      if (!grp) continue;
      const base = stones[i].pos;
      grp.position.set(base[0] * mult, base[1], base[2] * mult);
    }
  });

  return (
    <group>
      {stones.map((st, idx) => (
        <group
          key={`stone_${idx}`}
          ref={(el) => {
            stoneRefs.current[idx] = el;
          }}
          position={st.pos}
          rotation={[0, st.rot, 0]}
          scale={st.scale}
          onPointerOver={(e) => {
            e.stopPropagation();
            setHoverCursor(true, 'smooth stone · tap');
          }}
          onPointerOut={() => setHoverCursor(false)}
          onClick={(e) => {
            if (worldEditStore.isEditMode()) return;
            if (worldStore.getState().drawMode || e.delta > 6) return;
            e.stopPropagation();
            soundEngine.unlock();
            const gPos = stoneRefs.current[idx]?.position;
            worldStore.boopToadstool(gPos ? gPos.x : st.pos[0], gPos ? gPos.z : st.pos[2]);
          }}
        >
          <mesh material={stoneMat} castShadow receiveShadow>
            <dodecahedronGeometry args={[0.72, 1]} />
          </mesh>
          <mesh material={outlineMat} scale={[1.055, 1.07, 1.055]}>
            <dodecahedronGeometry args={[0.72, 1]} />
          </mesh>
        </group>
      ))}
    </group>
  );
}

/**
 * Quiet melancholic atmospheric flecks: faint paper dust (`breeze`), pale drifting paper confetti (`petals`),
 * or quiet dark-ink slanted rain streaks (`drizzle`).
 */
function QuietAtmosphericParticles({
  timeOfDay,
  weather,
  ambientLife,
}: {
  timeOfDay: TimeOfDay;
  weather: GardenWeather;
  ambientLife: boolean;
}) {
  const dustRef = useRef<THREE.InstancedMesh>(null);
  const rainRef = useRef<THREE.InstancedMesh>(null);
  const dummy = useMemo(() => new THREE.Object3D(), []);

  const dustSeeds = useMemo(
    () =>
      Array.from({ length: 24 }, (_, i) => ({
        x: ((i * 3.17) % 14) - 7,
        y: 0.4 + ((i * 1.91) % 4.5),
        z: ((i * 2.53) % 12) - 6,
        speed: 0.22 + (i % 5) * 0.06,
        phase: i * 1.37,
      })),
    [],
  );

  const rainSeeds = useMemo(
    () =>
      Array.from({ length: 42 }, (_, i) => ({
        x: ((i * 2.71) % 15) - 7.5,
        z: ((i * 3.43) % 13) - 6.5,
        speed: 5.2 + (i % 4) * 0.9,
        phase: (i * 0.19) % 1,
      })),
    [],
  );

  useFrame(({ clock }) => {
    const t = clock.getElapsedTime();

    if (dustRef.current) {
      // Respect live Floating Dust / Petals toggle from miConfigRef
      const dustAllowed = miConfigRef.current.world.floatingDustEnabled;
      const visible = dustAllowed && (weather === 'petals' || (weather === 'breeze' && ambientLife));
      dustRef.current.visible = visible;
      if (visible) {
        const scaleBase = weather === 'petals' ? 1.55 : 0.72;
        dustSeeds.forEach((p, i) => {
          const y = ((p.y - t * p.speed * 0.45 + 6) % 5.0) + 0.15;
          const x = p.x + Math.sin(t * 0.65 + p.phase) * 0.45;
          const z = p.z + Math.cos(t * 0.55 + p.phase) * 0.35;
          dummy.position.set(x, y, z);
          dummy.rotation.set(t * 0.6 + p.phase, t * 0.45, p.phase);
          dummy.scale.setScalar(scaleBase);
          dummy.updateMatrix();
          dustRef.current!.setMatrixAt(i, dummy.matrix);
        });
        dustRef.current.instanceMatrix.needsUpdate = true;
      }
    }

    if (rainRef.current) {
      const isRain = weather === 'drizzle';
      rainRef.current.visible = isRain;
      if (isRain) {
        rainSeeds.forEach((r, i) => {
          const dropPhase = (t * r.speed * 0.2 + r.phase) % 1;
          const y = 6.2 - dropPhase * 6.2;
          dummy.position.set(r.x - dropPhase * 0.35, y, r.z);
          dummy.rotation.set(0, 0, -0.07);
          dummy.scale.set(1, 1, 1);
          dummy.updateMatrix();
          rainRef.current!.setMatrixAt(i, dummy.matrix);
        });
        rainRef.current.instanceMatrix.needsUpdate = true;
      }
    }
  });

  const particleColor = timeOfDay === 'twilight' ? '#c8cae0' : '#4a4854';

  return (
    <group>
      <instancedMesh
        ref={dustRef}
        args={[undefined, undefined, dustSeeds.length]}
        frustumCulled={false}
      >
        <planeGeometry args={[0.055, 0.055]} />
        <meshBasicMaterial
          color={particleColor}
          transparent
          opacity={weather === 'petals' ? 0.36 : 0.22}
          depthWrite={false}
          side={THREE.DoubleSide}
          toneMapped={false}
        />
      </instancedMesh>

      <instancedMesh
        ref={rainRef}
        args={[undefined, undefined, rainSeeds.length]}
        visible={weather === 'drizzle'}
        frustumCulled={false}
      >
        <cylinderGeometry args={[0.008, 0.008, 0.44, 4]} />
        <meshBasicMaterial
          color={timeOfDay === 'twilight' ? '#b8bcd6' : '#2c2b35'}
          transparent
          opacity={0.45}
          depthWrite={false}
          toneMapped={false}
        />
      </instancedMesh>
    </group>
  );
}

/**
 * Hand-drawn monochrome ink tree with puffy halftone foliage clouds and a swaying hanging wind chime.
 */
function SketchyInkTree() {
  const groupRef = useRef<THREE.Group>(null);
  const windChimeSeq = useWorldStore((s) => s.windChimeSeq);
  const canopyRef = useRef<THREE.Group>(null);
  const chimeRef = useRef<THREE.Group>(null);
  const shakeEnergyRef = useRef(0);

  const halftoneTex = useMemo(() => getHalftonePaperTexture(), []);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  useEffect(() => {
    registerPropObjectBounds('tree', groupRef.current, { minRadius: 0.95, maxRadius: 1.45 });
    return () => unregisterPropObjectBounds('tree');
  }, []);

  useEffect(() => {
    if (windChimeSeq > 0) {
      shakeEnergyRef.current = 1.0;
    }
  }, [windChimeSeq]);

  useFrame((state, rawDelta) => {
    const dt = Math.min(rawDelta, 0.05);
    const t = state.clock.elapsedTime;
    if (shakeEnergyRef.current > 0.005) {
      shakeEnergyRef.current = Math.max(0, shakeEnergyRef.current - dt * 1.15);
    }
    const burst = shakeEnergyRef.current;

    if (canopyRef.current) {
      const sway = sampleAperiodicWave(t * 0.55, 1.3) * 0.025 + Math.sin(t * 11) * burst * 0.065;
      canopyRef.current.rotation.z = sway;
      canopyRef.current.rotation.x = sampleAperiodicWave(t * 0.42, 4.1) * 0.018;
    }
    if (chimeRef.current) {
      chimeRef.current.rotation.z =
        sampleAperiodicWave(t * 1.1, 2.7) * 0.09 + Math.sin(t * 14) * burst * 0.38;
      chimeRef.current.rotation.x = Math.cos(t * 11) * burst * 0.16;
    }
  });

  const handleClick = (e: ThreeEvent<MouseEvent>) => {
    if (worldEditStore.isEditMode()) return;
    e.stopPropagation();
    if (worldStore.getState().drawMode) return;
    worldStore.ringWindChime();
  };

  return (
    <group
      ref={groupRef}
      position={[-3.35, 0, -5.55]}
      rotation={[0, 0.52, 0]}
      scale={0.76}
      onClick={handleClick}
      onPointerOver={(e) => {
        e.stopPropagation();
        setHoverCursor(true, 'Ring wind chime');
      }}
      onPointerOut={() => setHoverCursor(false)}
    >
      {/* Ground contact shadow */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.01, 0]}>
        <planeGeometry args={[3.4, 3.1]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.44} depthWrite={false} />
      </mesh>

      {/* Tapered slightly tilted ink-outlined trunk */}
      <group rotation={[0.04, 0, -0.05]}>
        <mesh position={[0, 1.18, 0]} castShadow receiveShadow>
          <cylinderGeometry args={[0.13, 0.25, 2.36, 10]} />
          <meshToonMaterial color="#d2d0cc" map={halftoneTex} gradientMap={toonGrad} />
        </mesh>
        <mesh position={[0, 1.18, 0]} scale={[1.1, 1.01, 1.1]} material={outlineMat}>
          <cylinderGeometry args={[0.13, 0.25, 2.36, 10]} />
        </mesh>

        {/* Left reaching branch */}
        <group position={[-0.1, 1.72, 0]} rotation={[0.06, 0, 0.72]}>
          <mesh position={[0, 0.45, 0]} castShadow>
            <cylinderGeometry args={[0.055, 0.1, 0.92, 8]} />
            <meshToonMaterial color="#d2d0cc" map={halftoneTex} gradientMap={toonGrad} />
          </mesh>
          <mesh position={[0, 0.45, 0]} scale={[1.16, 1.02, 1.16]} material={outlineMat}>
            <cylinderGeometry args={[0.055, 0.1, 0.92, 8]} />
          </mesh>
        </group>

        {/* Right reaching branch holding the wind chime */}
        <group position={[0.1, 1.85, 0.05]} rotation={[-0.08, 0, -0.82]}>
          <mesh position={[0, 0.56, 0]} castShadow>
            <cylinderGeometry args={[0.048, 0.092, 1.14, 8]} />
            <meshToonMaterial color="#d2d0cc" map={halftoneTex} gradientMap={toonGrad} />
          </mesh>
          <mesh position={[0, 0.56, 0]} scale={[1.16, 1.02, 1.16]} material={outlineMat}>
            <cylinderGeometry args={[0.048, 0.092, 1.14, 8]} />
          </mesh>
        </group>
      </group>

      {/* Puffy hand-drawn monochrome cloud foliage clusters */}
      <group ref={canopyRef} position={[0, 2.6, 0]}>
        {[
          { pos: [0, 0.34, 0] as [number, number, number], r: 0.94, col: '#f2f1ec' },
          { pos: [-0.74, 0.04, 0.14] as [number, number, number], r: 0.72, col: '#e7e6e1' },
          { pos: [0.68, 0.1, -0.1] as [number, number, number], r: 0.68, col: '#ecebe6' },
          { pos: [-0.12, -0.05, -0.58] as [number, number, number], r: 0.62, col: '#dfded9' },
        ].map((puff, idx) => (
          <group key={idx} position={puff.pos}>
            <mesh castShadow receiveShadow>
              <dodecahedronGeometry args={[puff.r, 1]} />
              <meshToonMaterial color={puff.col} map={halftoneTex} gradientMap={toonGrad} />
            </mesh>
            <mesh scale={1.038} material={outlineMat}>
              <dodecahedronGeometry args={[puff.r, 1]} />
            </mesh>
          </group>
        ))}
      </group>

      {/* Hanging wind chime suspended from right branch tip */}
      <group ref={chimeRef} position={[0.88, 2.28, 0.12]}>
        {/* Suspension cord */}
        <mesh position={[0, -0.1, 0]}>
          <cylinderGeometry args={[0.01, 0.01, 0.2, 6]} />
          <meshBasicMaterial color={ESPRESSO_INK} />
        </mesh>
        {/* Top wooden cap */}
        <mesh position={[0, -0.21, 0]}>
          <cylinderGeometry args={[0.14, 0.14, 0.04, 12]} />
          <meshToonMaterial color="#d9d7d1" gradientMap={toonGrad} />
        </mesh>
        <mesh position={[0, -0.21, 0]} scale={[1.15, 1.35, 1.15]} material={outlineMat}>
          <cylinderGeometry args={[0.14, 0.14, 0.04, 12]} />
        </mesh>
        {/* 3 delicate chime tubes */}
        {[
          { x: -0.065, z: 0.02, h: 0.28 },
          { x: 0.065, z: 0.02, h: 0.34 },
          { x: 0.0, z: -0.055, h: 0.24 },
        ].map((tube, idx) => (
          <group key={idx} position={[tube.x, -0.24 - tube.h * 0.5, tube.z]}>
            <mesh>
              <cylinderGeometry args={[0.017, 0.017, tube.h, 8]} />
              <meshToonMaterial color="#edece7" gradientMap={toonGrad} />
            </mesh>
            <mesh scale={[1.42, 1.04, 1.42]} material={outlineMat}>
              <cylinderGeometry args={[0.017, 0.017, tube.h, 8]} />
            </mesh>
          </group>
        ))}
        {/* Little paper wind-catcher strip */}
        <mesh position={[0, -0.68, 0]} rotation={[0, 0.2, 0]}>
          <boxGeometry args={[0.085, 0.18, 0.012]} />
          <meshToonMaterial color="#f8f7f3" gradientMap={toonGrad} />
        </mesh>
        <mesh position={[0, -0.68, 0]} rotation={[0, 0.2, 0]} scale={[1.2, 1.12, 2.2]} material={outlineMat}>
          <boxGeometry args={[0.085, 0.18, 0.012]} />
        </mesh>
      </group>
    </group>
  );
}

/**
 * Slender storybook ink-outlined gooseneck streetlamp with toggleable warm butter-cream glow.
 */
function InkStreetLamp() {
  const groupRef = useRef<THREE.Group>(null);
  const lanternBoosted = useWorldStore((s) => s.lanternBoosted);
  const lanternSwingRef = useRef<THREE.Group>(null);
  const glassMatRef = useRef<THREE.MeshStandardMaterial>(null);
  const lightRef = useRef<THREE.PointLight>(null);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  const neckGeo = useMemo(() => {
    const curve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0, 2.48, 0),
      new THREE.Vector3(0.02, 2.86, 0),
      new THREE.Vector3(0.28, 3.04, 0),
      new THREE.Vector3(0.54, 2.86, 0),
      new THREE.Vector3(0.58, 2.66, 0),
    ]);
    return new THREE.TubeGeometry(curve, 18, 0.042, 8, false);
  }, []);

  const neckOutlineGeo = useMemo(() => {
    const curve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0, 2.48, 0),
      new THREE.Vector3(0.02, 2.86, 0),
      new THREE.Vector3(0.28, 3.04, 0),
      new THREE.Vector3(0.54, 2.86, 0),
      new THREE.Vector3(0.58, 2.66, 0),
    ]);
    return new THREE.TubeGeometry(curve, 18, 0.056, 8, false);
  }, []);

  useEffect(() => {
    registerPropObjectBounds('lamp', groupRef.current, { minRadius: 0.5, maxRadius: 0.85 });
    return () => {
      unregisterPropObjectBounds('lamp');
      neckGeo.dispose();
      neckOutlineGeo.dispose();
    };
  }, [neckGeo, neckOutlineGeo]);

  useFrame((state) => {
    const t = state.clock.elapsedTime;
    if (lanternSwingRef.current) {
      lanternSwingRef.current.rotation.z = sampleAperiodicWave(t * 0.8, 7.2) * 0.045;
    }
    const stSettings = worldStore.getState().settings;
    const effectiveHour = resolveEffectiveCircadianHour(
      worldStore.anim.circadianHour,
      stSettings.sunHeight,
    );
    const v = sampleCircadianVisuals(effectiveHour);
    const glow = resolveLanternGlowFactor(
      stSettings.stringLights,
      lanternBoosted,
      v.lanternAutoGlow,
    );
    const glowBoost = miConfigRef.current.world.streetlampGlowIntensity;
    if (glassMatRef.current) {
      glassMatRef.current.emissiveIntensity = glow * glowBoost * 1.25;
      glassMatRef.current.color.set(glow > 0.25 ? '#fff2be' : '#f3f1ea');
    }
    if (lightRef.current) {
      lightRef.current.intensity = glow * glowBoost * (v.isNight ? 3.2 : 2.0);
    }
  });

  const handleClick = (e: ThreeEvent<MouseEvent>) => {
    if (worldEditStore.isEditMode()) return;
    e.stopPropagation();
    if (worldStore.getState().drawMode) return;
    worldStore.toggleLanternBoost();
  };

  return (
    <group
      ref={groupRef}
      position={[2.15, 0, -5.35]}
      rotation={[0, -0.65, 0]}
      onClick={handleClick}
      onPointerOver={(e) => {
        e.stopPropagation();
        setHoverCursor(true, lanternBoosted ? 'Dim streetlamp' : 'Light streetlamp');
      }}
      onPointerOut={() => setHoverCursor(false)}
    >
      {/* Contact shadow */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.01, 0]}>
        <planeGeometry args={[1.35, 1.35]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.42} depthWrite={false} />
      </mesh>

      {/* Fluted monochrome pedestal base */}
      <mesh position={[0, 0.14, 0]} castShadow>
        <cylinderGeometry args={[0.14, 0.24, 0.28, 8]} />
        <meshToonMaterial color="#c9c7c4" gradientMap={toonGrad} />
      </mesh>
      <mesh position={[0, 0.14, 0]} scale={[1.14, 1.08, 1.14]} material={outlineMat}>
        <cylinderGeometry args={[0.14, 0.24, 0.28, 8]} />
      </mesh>

      {/* Tapered lamppost shaft */}
      <mesh position={[0, 1.38, 0]} castShadow>
        <cylinderGeometry args={[0.044, 0.072, 2.24, 8]} />
        <meshToonMaterial color="#d4d2ce" gradientMap={toonGrad} />
      </mesh>
      <mesh position={[0, 1.38, 0]} scale={[1.32, 1.01, 1.32]} material={outlineMat}>
        <cylinderGeometry args={[0.044, 0.072, 2.24, 8]} />
      </mesh>

      {/* Decorative collar ring */}
      <mesh position={[0, 2.15, 0]}>
        <cylinderGeometry args={[0.09, 0.075, 0.08, 8]} />
        <meshToonMaterial color="#3c3a44" gradientMap={toonGrad} />
      </mesh>

      {/* Curved gooseneck top */}
      <mesh geometry={neckGeo} castShadow>
        <meshToonMaterial color="#d4d2ce" gradientMap={toonGrad} />
      </mesh>
      <mesh geometry={neckOutlineGeo} material={outlineMat} />

      {/* Hanging hexagonal lantern */}
      <group ref={lanternSwingRef} position={[0.58, 2.64, 0]}>
        {/* Peaked cap */}
        <mesh position={[0, -0.08, 0]}>
          <coneGeometry args={[0.22, 0.16, 6]} />
          <meshToonMaterial color="#45434f" gradientMap={toonGrad} />
        </mesh>
        <mesh position={[0, -0.08, 0]} scale={[1.14, 1.14, 1.14]} material={outlineMat}>
          <coneGeometry args={[0.22, 0.16, 6]} />
        </mesh>

        {/* Glass lantern body */}
        <mesh position={[0, -0.31, 0]}>
          <cylinderGeometry args={[0.15, 0.11, 0.32, 6]} />
          <meshStandardMaterial
            ref={glassMatRef}
            color="#f3f1ea"
            emissive="#ffd876"
            emissiveIntensity={0}
            roughness={0.5}
          />
        </mesh>
        <mesh position={[0, -0.31, 0]} scale={[1.15, 1.07, 1.15]} material={outlineMat}>
          <cylinderGeometry args={[0.15, 0.11, 0.32, 6]} />
        </mesh>

        {/* Bottom finial */}
        <mesh position={[0, -0.5, 0]}>
          <coneGeometry args={[0.1, 0.1, 6]} />
          <meshToonMaterial color="#45434f" gradientMap={toonGrad} />
        </mesh>

        <pointLight
          ref={lightRef}
          position={[0, -0.32, 0]}
          color="#ffe5a3"
          intensity={0}
          distance={7.4}
          decay={2}
        />
      </group>
    </group>
  );
}

/**
 * Hand-drawn pale blue-gray rain puddle with a tiny folded white origami paper boat bobbing gently on top.
 */
function RainPuddleAndPaperBoat() {
  const groupRef = useRef<THREE.Group>(null);
  const splashSeq = useWorldStore((s) => s.birdbathSplashSeq);
  const boatRef = useRef<THREE.Group>(null);
  const rippleRef = useRef<THREE.Mesh>(null);
  const ripple2Ref = useRef<THREE.Mesh>(null);
  const splashRef = useRef(0);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  const puddleGeo = useMemo(() => {
    const shape = new THREE.Shape();
    shape.moveTo(-0.85, 0.05);
    shape.bezierCurveTo(-0.92, 0.52, -0.25, 0.72, 0.32, 0.55);
    shape.bezierCurveTo(0.88, 0.38, 1.02, -0.18, 0.62, -0.52);
    shape.bezierCurveTo(0.18, -0.82, -0.55, -0.68, -0.85, -0.28);
    shape.bezierCurveTo(-0.95, -0.14, -0.88, -0.02, -0.85, 0.05);
    return new THREE.ShapeGeometry(shape, 20);
  }, []);

  useEffect(() => {
    registerPropObjectBounds('puddle', groupRef.current, { minRadius: 0.72, maxRadius: 1.05 });
    return () => {
      unregisterPropObjectBounds('puddle');
      puddleGeo.dispose();
    };
  }, [puddleGeo]);

  useEffect(() => {
    if (splashSeq > 0) {
      splashRef.current = 1.0;
    }
  }, [splashSeq]);

  useFrame((state, rawDelta) => {
    const dt = Math.min(rawDelta, 0.05);
    const t = state.clock.elapsedTime;
    if (splashRef.current > 0.005) {
      splashRef.current = Math.max(0, splashRef.current - dt * 0.95);
    }
    const burst = splashRef.current;

    if (boatRef.current) {
      const rockZ = sampleAperiodicWave(t * 1.35, 3.1) * 0.09 + Math.sin(t * 14) * burst * 0.3;
      const rockX = sampleAperiodicWave(t * 0.95, 8.4) * 0.06 + Math.cos(t * 11) * burst * 0.18;
      const bobY = 0.04 + sampleAperiodicWave(t * 1.1, 1.2) * 0.014 + burst * 0.045;
      boatRef.current.position.y = bobY;
      boatRef.current.rotation.z = rockZ;
      boatRef.current.rotation.x = rockX;
      boatRef.current.rotation.y = 0.55 + sampleAperiodicWave(t * 0.4, 5.5) * 0.14;
    }

    if (rippleRef.current) {
      const mat = rippleRef.current.material as THREE.MeshBasicMaterial;
      if (burst > 0.01) {
        rippleRef.current.visible = true;
        const p = 1 - burst;
        const s = 0.35 + p * 0.95;
        rippleRef.current.scale.set(s, s, 1);
        mat.opacity = burst * 0.58;
      } else {
        rippleRef.current.visible = false;
      }
    }

    if (ripple2Ref.current) {
      const mat2 = ripple2Ref.current.material as THREE.MeshBasicMaterial;
      const delayed = Math.min(1, Math.max(0, burst * 1.15 - 0.12));
      if (delayed > 0.01 && burst < 0.88) {
        ripple2Ref.current.visible = true;
        const p2 = 1 - delayed;
        const s2 = 0.28 + p2 * 0.82;
        ripple2Ref.current.scale.set(s2, s2, 1);
        mat2.opacity = delayed * 0.42;
      } else {
        ripple2Ref.current.visible = false;
      }
    }
  });

  const handleClick = (e: ThreeEvent<MouseEvent>) => {
    if (worldEditStore.isEditMode()) return;
    e.stopPropagation();
    if (worldStore.getState().drawMode) return;
    worldStore.onUserInterrupt?.('prop_tap');
    worldStore.splashBirdbath();
  };

  return (
    <group
      ref={groupRef}
      position={[-2.95, 0, 1.65]}
      onClick={handleClick}
      onPointerOver={(e) => {
        e.stopPropagation();
        setHoverCursor(true, 'Tap paper boat puddle');
      }}
      onPointerOut={() => setHoverCursor(false)}
    >
      {/* Outer dark-ink puddle contour */}
      <mesh
        geometry={puddleGeo}
        rotation={[-Math.PI / 2, 0, 0.25]}
        position={[0, 0.011, 0]}
        scale={[0.88, 0.88, 1]}
      >
        <meshBasicMaterial color={ESPRESSO_INK} depthWrite={false} />
      </mesh>
      {/* Inner cool pale paper-rain fill */}
      <mesh
        geometry={puddleGeo}
        rotation={[-Math.PI / 2, 0, 0.25]}
        position={[0, 0.014, 0]}
        scale={[0.84, 0.84, 1]}
      >
        <meshBasicMaterial color="#dfe4ea" depthWrite={false} />
      </mesh>
      {/* Subtle pale water sheen stroke */}
      <mesh rotation={[-Math.PI / 2, 0, 0.4]} position={[-0.2, 0.017, -0.12]}>
        <ringGeometry args={[0.12, 0.145, 16, 1, 0.3, 1.6]} />
        <meshBasicMaterial color="#ffffff" transparent opacity={0.7} depthWrite={false} />
      </mesh>

      {/* Expanding double ink ripple rings on tap or Mi boat play */}
      <mesh ref={rippleRef} rotation={[-Math.PI / 2, 0, 0]} position={[0.06, 0.019, 0.04]} visible={false}>
        <ringGeometry args={[0.38, 0.42, 24]} />
        <meshBasicMaterial color={ESPRESSO_INK} transparent opacity={0} depthWrite={false} />
      </mesh>
      <mesh ref={ripple2Ref} rotation={[-Math.PI / 2, 0, 0]} position={[0.06, 0.0195, 0.04]} visible={false}>
        <ringGeometry args={[0.34, 0.375, 24]} />
        <meshBasicMaterial color={ESPRESSO_INK} transparent opacity={0} depthWrite={false} />
      </mesh>

      {/* Folded white origami paper boat */}
      <group ref={boatRef} position={[0.06, 0.04, 0.04]} rotation={[0, 0.55, 0]} scale={1.18}>
        {/* Boat hull (inverted tapered box) */}
        <mesh position={[0, 0.055, 0]} castShadow>
          <cylinderGeometry args={[0.24, 0.13, 0.11, 4]} />
          <meshToonMaterial color="#faf9f5" gradientMap={toonGrad} />
        </mesh>
        <mesh position={[0, 0.055, 0]} scale={[1.1, 1.12, 1.1]} material={outlineMat}>
          <cylinderGeometry args={[0.24, 0.13, 0.11, 4]} />
        </mesh>
        {/* Center folded paper sail peak */}
        <mesh position={[0, 0.19, 0]} rotation={[0, Math.PI / 4, 0]} castShadow>
          <coneGeometry args={[0.14, 0.26, 4]} />
          <meshToonMaterial color="#f2f1ec" gradientMap={toonGrad} />
        </mesh>
        <mesh position={[0, 0.19, 0]} rotation={[0, Math.PI / 4, 0]} scale={[1.13, 1.08, 1.13]} material={outlineMat}>
          <coneGeometry args={[0.14, 0.26, 4]} />
        </mesh>
      </group>
    </group>
  );
}

/**
 * Tiny monochrome potted sprout beside the easel that grows & buds as you water/tap it (gardenBloomLevel 1..3).
 */
function TinyPottedSprout() {
  const groupRef = useRef<THREE.Group>(null);
  const bloomLevel = useWorldStore((s) => s.gardenBloomLevel);
  const sproutRef = useRef<THREE.Group>(null);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const halftoneTex = useMemo(() => getHalftonePaperTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  useEffect(() => {
    registerPropObjectBounds('sprout', groupRef.current, { minRadius: 0.42, maxRadius: 0.7 });
    return () => unregisterPropObjectBounds('sprout');
  }, []);

  useFrame((state) => {
    if (!sproutRef.current) return;
    const t = state.clock.elapsedTime;
    const targetScale = bloomLevel === 1 ? 0.78 : bloomLevel === 2 ? 1.02 : 1.24;
    sproutRef.current.scale.y += (targetScale - sproutRef.current.scale.y) * 0.1;
    sproutRef.current.scale.x += (targetScale - sproutRef.current.scale.x) * 0.1;
    sproutRef.current.scale.z += (targetScale - sproutRef.current.scale.z) * 0.1;
    sproutRef.current.rotation.z = sampleAperiodicWave(t * 1.15, 6.3) * 0.075;
  });

  const handleClick = (e: ThreeEvent<MouseEvent>) => {
    if (worldEditStore.isEditMode()) return;
    e.stopPropagation();
    if (worldStore.getState().drawMode) return;
    worldStore.waterGarden();
  };

  return (
    <group
      ref={groupRef}
      position={[-2.55, 0, -2.55]}
      onClick={handleClick}
      onPointerOver={(e) => {
        e.stopPropagation();
        setHoverCursor(true, 'Water tiny sprout');
      }}
      onPointerOut={() => setHoverCursor(false)}
    >
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.01, 0]}>
        <planeGeometry args={[0.92, 0.92]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.38} depthWrite={false} />
      </mesh>

      {/* Monochrome chunky pot */}
      <mesh position={[0, 0.17, 0]} castShadow receiveShadow>
        <cylinderGeometry args={[0.23, 0.16, 0.34, 12]} />
        <meshToonMaterial color="#d8d6d0" map={halftoneTex} gradientMap={toonGrad} />
      </mesh>
      <mesh position={[0, 0.17, 0]} scale={[1.1, 1.06, 1.1]} material={outlineMat}>
        <cylinderGeometry args={[0.23, 0.16, 0.34, 12]} />
      </mesh>
      {/* Pot lip */}
      <mesh position={[0, 0.34, 0]} castShadow>
        <cylinderGeometry args={[0.255, 0.245, 0.08, 12]} />
        <meshToonMaterial color="#e6e4de" gradientMap={toonGrad} />
      </mesh>
      <mesh position={[0, 0.34, 0]} scale={[1.09, 1.24, 1.09]} material={outlineMat}>
        <cylinderGeometry args={[0.255, 0.245, 0.08, 12]} />
      </mesh>
      {/* Dark soil surface */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.382, 0]}>
        <circleGeometry args={[0.21, 12]} />
        <meshBasicMaterial color="#4a4852" />
      </mesh>

      {/* Growing sprout */}
      <group ref={sproutRef} position={[0, 0.37, 0]}>
        {/* Stem */}
        <mesh position={[0, 0.17, 0]}>
          <cylinderGeometry args={[0.02, 0.026, 0.34, 6]} />
          <meshToonMaterial color="#8fa389" gradientMap={toonGrad} />
        </mesh>
        <mesh position={[0, 0.17, 0]} scale={[1.6, 1.04, 1.6]} material={outlineMat}>
          <cylinderGeometry args={[0.02, 0.026, 0.34, 6]} />
        </mesh>

        {/* Left leaf */}
        <group position={[-0.1, 0.26, 0]} rotation={[0.1, 0, 0.62]}>
          <mesh scale={[1.4, 0.55, 0.85]}>
            <sphereGeometry args={[0.08, 10, 8]} />
            <meshToonMaterial color="#9eb398" gradientMap={toonGrad} />
          </mesh>
          <mesh scale={[1.54, 0.72, 1.0]} material={outlineMat}>
            <sphereGeometry args={[0.08, 10, 8]} />
          </mesh>
        </group>

        {/* Right leaf */}
        <group position={[0.1, 0.29, 0.02]} rotation={[-0.1, 0.2, -0.58]}>
          <mesh scale={[1.35, 0.52, 0.82]}>
            <sphereGeometry args={[0.078, 10, 8]} />
            <meshToonMaterial color="#9eb398" gradientMap={toonGrad} />
          </mesh>
          <mesh scale={[1.5, 0.7, 0.98]} material={outlineMat}>
            <sphereGeometry args={[0.078, 10, 8]} />
          </mesh>
        </group>

        {/* Stage 2 extra leaf */}
        {bloomLevel >= 2 && (
          <group position={[0.02, 0.37, -0.08]} rotation={[-0.55, 0.4, 0.2]}>
            <mesh scale={[1.25, 0.5, 0.8]}>
              <sphereGeometry args={[0.072, 10, 8]} />
              <meshToonMaterial color="#a9bda3" gradientMap={toonGrad} />
            </mesh>
            <mesh scale={[1.4, 0.68, 0.96]} material={outlineMat}>
              <sphereGeometry args={[0.072, 10, 8]} />
            </mesh>
          </group>
        )}

        {/* Stage 3 tiny muted blossom bud */}
        {bloomLevel >= 3 && (
          <group position={[0, 0.41, 0]}>
            <mesh>
              <dodecahedronGeometry args={[0.082, 0]} />
              <meshToonMaterial color="#f2c4cf" gradientMap={toonGrad} />
            </mesh>
            <mesh scale={1.18} material={outlineMat}>
              <dodecahedronGeometry args={[0.082, 0]} />
            </mesh>
          </group>
        )}
      </group>
    </group>
  );
}

/**
 * Small tilted stack of monochrome sketchbooks and a chunky graphite pencil near the bench.
 */
function StackedStorybooksAndPencil() {
  const groupRef = useRef<THREE.Group>(null);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  useEffect(() => {
    registerPropObjectBounds('books', groupRef.current, { minRadius: 0.48, maxRadius: 0.78 });
    return () => unregisterPropObjectBounds('books');
  }, []);

  const handleClick = (e: ThreeEvent<MouseEvent>) => {
    if (worldEditStore.isEditMode()) return;
    e.stopPropagation();
    if (worldStore.getState().drawMode) return;
    worldStore.chimeFairyJar(0);
  };

  return (
    <group
      ref={groupRef}
      position={[2.95, 0, 1.55]}
      rotation={[0, -0.45, 0]}
      onClick={handleClick}
      onPointerOver={(e) => {
        e.stopPropagation();
        setHoverCursor(true, 'Flip stacked notebooks');
      }}
      onPointerOut={() => setHoverCursor(false)}
    >
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.01, 0]}>
        <planeGeometry args={[1.25, 1.15]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.38} depthWrite={false} />
      </mesh>

      {/* Bottom book */}
      <group position={[0, 0.06, 0]} rotation={[0, 0.08, 0]}>
        <mesh castShadow receiveShadow>
          <boxGeometry args={[0.68, 0.12, 0.5]} />
          <meshToonMaterial color="#d8d6d2" gradientMap={toonGrad} />
        </mesh>
        <mesh scale={[1.06, 1.18, 1.07]} material={outlineMat}>
          <boxGeometry args={[0.68, 0.12, 0.5]} />
        </mesh>
      </group>

      {/* Middle book */}
      <group position={[0.03, 0.175, -0.02]} rotation={[0, -0.22, 0]}>
        <mesh castShadow receiveShadow>
          <boxGeometry args={[0.6, 0.11, 0.44]} />
          <meshToonMaterial color="#f1f0eb" gradientMap={toonGrad} />
        </mesh>
        <mesh scale={[1.06, 1.18, 1.08]} material={outlineMat}>
          <boxGeometry args={[0.6, 0.11, 0.44]} />
        </mesh>
      </group>

      {/* Top small notebook with subtle muted-plum cover & bookmark ribbon */}
      <group position={[-0.02, 0.28, 0.02]} rotation={[0, 0.18, 0]}>
        <mesh castShadow receiveShadow>
          <boxGeometry args={[0.52, 0.1, 0.38]} />
          <meshToonMaterial color="#584763" gradientMap={toonGrad} />
        </mesh>
        <mesh scale={[1.07, 1.2, 1.09]} material={outlineMat}>
          <boxGeometry args={[0.52, 0.1, 0.38]} />
        </mesh>
        {/* Little bookmark ribbon */}
        <mesh position={[0.14, -0.01, 0.22]} rotation={[0.45, 0, 0]}>
          <boxGeometry args={[0.045, 0.12, 0.012]} />
          <meshBasicMaterial color="#e07c93" />
        </mesh>
      </group>

      {/* Short chunky graphite pencil resting across top book */}
      <group position={[0.02, 0.36, 0.02]} rotation={[0, -0.42, Math.PI / 2]}>
        <mesh castShadow>
          <cylinderGeometry args={[0.032, 0.032, 0.44, 6]} />
          <meshToonMaterial color="#ecebe5" gradientMap={toonGrad} />
        </mesh>
        <mesh scale={[1.35, 1.05, 1.35]} material={outlineMat}>
          <cylinderGeometry args={[0.032, 0.032, 0.44, 6]} />
        </mesh>
        {/* Sharpened pencil tip */}
        <mesh position={[0, 0.27, 0]}>
          <coneGeometry args={[0.032, 0.11, 6]} />
          <meshBasicMaterial color={ESPRESSO_INK} />
        </mesh>
      </group>
    </group>
  );
}

/**
 * Two gently drifting hand-drawn sketchbook paper clouds balancing the sketchy sun in the upper sky.
 */
function SketchyPaperClouds() {
  const cloudTex = useMemo(() => getSketchCloudTexture(), []);
  const leftRef = useRef<THREE.Sprite>(null);
  const rightRef = useRef<THREE.Sprite>(null);
  const tmpCol = useMemo(() => new THREE.Color(), []);

  useFrame((state) => {
    const t = state.clock.elapsedTime;
    const effectiveHour = resolveEffectiveCircadianHour(
      worldStore.anim.circadianHour,
      worldStore.getState().settings.sunHeight,
    );
    const v = sampleCircadianVisuals(effectiveHour);
    tmpCol.set(v.cloudTint);
    if (rightRef.current) {
      rightRef.current.position.x = 4.65 + Math.sin(t * 0.14) * 0.35;
      rightRef.current.position.y = 2.92 + Math.cos(t * 0.22) * 0.07;
      rightRef.current.material.color.copy(tmpCol);
      rightRef.current.material.opacity = v.cloudOpacity;
    }
    if (leftRef.current) {
      leftRef.current.position.x = -5.45 + Math.cos(t * 0.11 + 1.4) * 0.32;
      leftRef.current.position.y = 2.75 + Math.sin(t * 0.19) * 0.06;
      leftRef.current.material.color.copy(tmpCol);
      leftRef.current.material.opacity = v.cloudOpacity * 0.88;
    }
  });

  return (
    <group>
      <sprite ref={rightRef} position={[4.65, 2.92, -7.6]} scale={[2.2, 1.36, 1]}>
        <spriteMaterial
          map={cloudTex}
          color="#ffffff"
          transparent
          opacity={0.92}
          depthWrite={false}
          toneMapped={false}
        />
      </sprite>
      <sprite ref={leftRef} position={[-5.45, 2.75, -8.0]} scale={[1.85, 1.15, 1]}>
        <spriteMaterial
          map={cloudTex}
          color="#ffffff"
          transparent
          opacity={0.82}
          depthWrite={false}
          toneMapped={false}
        />
      </sprite>
    </group>
  );
}

/**
 * Hand-drawn expanding charcoal-ink triple-ring ripple spawned on 3D triple-tap inspect.
 * Pre-allocates geometry/materials once and animates with zero GC inside useFrame.
 */
function TripleRingInspectRipple() {
  const inspectRipple = useWorldStore((s) => s.inspectRipple);
  const groupRef = useRef<THREE.Group>(null);
  const ringRefs = useRef<Array<THREE.Mesh | null>>([null, null, null]);
  const matRefs = useRef<Array<THREE.MeshBasicMaterial | null>>([null, null, null]);
  const startTimeRef = useRef(-10);
  const prevSeqRef = useRef(0);
  const posRef = useRef<[number, number, number]>([0, 0.02, 0]);

  const ringGeo = useMemo(() => new THREE.RingGeometry(0.18, 0.225, 36), []);

  useEffect(() => {
    return () => {
      ringGeo.dispose();
    };
  }, [ringGeo]);

  useFrame((state) => {
    const t = state.clock.elapsedTime;
    if (inspectRipple && inspectRipple.seq !== prevSeqRef.current) {
      prevSeqRef.current = inspectRipple.seq;
      startTimeRef.current = t;
      posRef.current[0] = inspectRipple.x;
      posRef.current[1] = Math.max(0.02, Math.min(inspectRipple.y + 0.015, 0.14));
      posRef.current[2] = inspectRipple.z;
      if (groupRef.current) {
        groupRef.current.position.set(posRef.current[0], posRef.current[1], posRef.current[2]);
      }
    }

    const elapsed = t - startTimeRef.current;
    const totalDur = 1.4;
    const active = elapsed >= 0 && elapsed < totalDur;
    if (groupRef.current) {
      groupRef.current.visible = active;
    }
    if (!active) return;

    for (let i = 0; i < 3; i++) {
      const delay = i * 0.18;
      const ringDur = 0.98;
      const local = (elapsed - delay) / ringDur;
      const mesh = ringRefs.current[i];
      const mat = matRefs.current[i];
      if (!mesh || !mat) continue;
      if (local <= 0 || local >= 1) {
        mesh.visible = false;
        continue;
      }
      mesh.visible = true;
      const easeOut = 1 - Math.pow(1 - local, 2.2);
      const scale = 0.42 + easeOut * (2.6 + i * 0.42);
      mesh.scale.setScalar(scale);
      mat.opacity = (1 - local) * (0.72 - i * 0.12);
    }
  });

  return (
    <group ref={groupRef} visible={false} rotation={[-Math.PI / 2, 0, 0]} userData={{ isVisualHelper: true }}>
      {[0, 1, 2].map((idx) => (
        <mesh
          key={idx}
          geometry={ringGeo}
          raycast={NOOP_RAYCAST}
          userData={{ isVisualHelper: true }}
          ref={(el) => {
            ringRefs.current[idx] = el;
          }}
        >
          <meshBasicMaterial
            ref={(el) => {
              matRefs.current[idx] = el;
            }}
            color="#242329"
            transparent
            opacity={0}
            depthWrite={false}
            side={THREE.DoubleSide}
          />
        </mesh>
      ))}
    </group>
  );
}

// Pre-allocated scratch buffers for Sketchbook3DFocusIndicator (zero per-frame GC)
const SIGHTLINE_SEGMENTS = 24;
const _reticlePos = new THREE.Vector3(0, 0.012, 0);
const _reticleVel = new THREE.Vector3(0, 0, 0);
const _reticleTargetPos = new THREE.Vector3(0, 0.012, 0);
const _focusPosScratch: [number, number, number] = [0, 0, 0];
const _focusResolved: FocusIndicatorResolved = {
  visible: false,
  groundX: 0,
  groundZ: 0,
  targetX: 0,
  targetY: 0.5,
  targetZ: 0,
  radius: 0.28,
};

/**
 * Visible Sketchbook 3D Focus Indicator wired directly to the `3D Focus` toggle
 * (`miFirstPersonVision.isFocusLineEnabled()`):
 * - When `3D Focus` is OFF: strictly hides both the ground reticle and dashed ink sightline.
 * - When `3D Focus` is ON:
 *   1. Ground Focus Reticle (`y = 0.012`): crisp charcoal-indigo double-ring (`#27315A`,
 *      `opacity: 0.75`) with 4 rotating corner tick marks matching the focused prop's cached
 *      Box3 footprint radius (or `0.28` on a point/gaze target).
 *   2. Subtle Ink Sightline Arc: pre-allocated dashed indigo ink line (`#27315A`, `opacity: 0.42`)
 *      connecting Mi's live head gaze origin directly to `focusTargetWorld` with zero allocations.
 */
function Sketchbook3DFocusIndicator() {
  const reticleRootRef = useRef<THREE.Group>(null);
  const outerRingGroupRef = useRef<THREE.Group>(null);
  const innerMatRef = useRef<THREE.MeshBasicMaterial>(null);
  const outerMatRef = useRef<THREE.MeshBasicMaterial>(null);

  const scaleSpringRef = useRef({ value: 0.28, velocity: 0 });
  const opacitySpringRef = useRef({ value: 0, velocity: 0 });
  const lastTargetKeyRef = useRef<string | null>(null);
  const wasEnabledRef = useRef(false);

  const resources = useMemo(() => {
    const innerRing = new THREE.RingGeometry(0.84, 0.93, 56);
    const outerRing = new THREE.RingGeometry(1.0, 1.055, 56);
    const tick = new THREE.PlaneGeometry(0.18, 0.042);
    const tickMat = new THREE.MeshBasicMaterial({
      color: '#27315A',
      transparent: true,
      opacity: 0,
      depthWrite: false,
      toneMapped: false,
      side: THREE.DoubleSide,
    });

    // Pre-allocated dashed indigo ink sightline arc (25 vertices, updated in-place every frame)
    const sightlinePositions = new Float32Array((SIGHTLINE_SEGMENTS + 1) * 3);
    const sightlineGeo = new THREE.BufferGeometry();
    const sightlineAttr = new THREE.BufferAttribute(sightlinePositions, 3);
    sightlineAttr.setUsage(THREE.DynamicDrawUsage);
    sightlineGeo.setAttribute('position', sightlineAttr);
    const sightlineMat = new THREE.LineDashedMaterial({
      color: '#27315A',
      transparent: true,
      opacity: 0,
      dashSize: 0.16,
      gapSize: 0.1,
      depthWrite: false,
      toneMapped: false,
    });
    const sightlineObj = new THREE.Line(sightlineGeo, sightlineMat);
    sightlineObj.frustumCulled = false;
    sightlineObj.renderOrder = 5;
    sightlineObj.visible = false;
    sightlineObj.raycast = NOOP_RAYCAST;
    sightlineObj.userData.isVisualHelper = true;

    const dayColor = new THREE.Color('#27315A');
    const nightColor = new THREE.Color('#c8d4ff');
    const liveColor = new THREE.Color('#27315A');

    return {
      innerRing,
      outerRing,
      tick,
      tickMat,
      sightlinePositions,
      sightlineGeo,
      sightlineAttr,
      sightlineMat,
      sightlineObj,
      dayColor,
      nightColor,
      liveColor,
    };
  }, []);

  useEffect(() => {
    return () => {
      resources.innerRing.dispose();
      resources.outerRing.dispose();
      resources.tick.dispose();
      resources.tickMat.dispose();
      resources.sightlineGeo.dispose();
      resources.sightlineMat.dispose();
    };
  }, [resources]);

  const tickAngles = useMemo(
    () => [Math.PI * 0.25, Math.PI * 0.75, Math.PI * 1.25, Math.PI * 1.75],
    [],
  );

  useFrame((_, rawDelta) => {
    const reticleRoot = reticleRootRef.current;
    if (!reticleRoot) return;

    const camCfg = miConfigRef.current.camera;
    const show3DFocus = miFirstPersonVision.isFocusLineEnabled() && camCfg.focusReticleEnabled;
    const st = worldStore.getState();

    // Strictly hide both ground reticle and ink sightline when 3D Focus toggle is OFF or editing world
    if (!show3DFocus || st.drawMode || worldEditStore.isEditMode()) {
      reticleRoot.visible = false;
      resources.sightlineObj.visible = false;
      opacitySpringRef.current.value = 0;
      opacitySpringRef.current.velocity = 0;
      wasEnabledRef.current = false;
      return;
    }

    const dt = Math.min(Math.max(rawDelta, 0.001), 0.05);
    const anim = worldStore.anim;
    const target = anim.focusTarget;

    const isBlankCanvasTarget =
      (target?.id === 'floor_drawing' && !(worldStore.canvases.floor?.hasInk() ?? false)) ||
      (target?.id === 'easel_drawing' && !(worldStore.canvases.easel?.hasInk() ?? false));

    let focusPos: readonly [number, number, number] | null = null;
    let lookHeight = 0.45;
    let footprintRadius = 0.28;
    let isPointTarget = false;
    let targetKey = 'live_gaze';

    if (target && !isBlankCanvasTarget) {
      const cached = getCachedPropBounds(target.id);
      if (cached) {
        _focusPosScratch[0] = cached.groundCenter[0];
        _focusPosScratch[1] = cached.groundCenter[1];
        _focusPosScratch[2] = cached.groundCenter[2];
        lookHeight = cached.lookHeight;
        footprintRadius = cached.footprintRadius;
      } else {
        _focusPosScratch[0] = target.position[0];
        _focusPosScratch[1] = target.position[1];
        _focusPosScratch[2] = target.position[2];
        lookHeight = target.lookHeight;
        footprintRadius = target.footprintRadius;
      }
      isPointTarget = target.id.startsWith('point_');
      focusPos = _focusPosScratch;
      targetKey = target.id;
    }

    resolveFocusIndicatorState(
      {
        show3DFocus,
        drawMode: st.drawMode,
        focusTargetPos: focusPos,
        focusTargetLookHeight: lookHeight,
        focusTargetFootprintRadius: footprintRadius,
        isPointTarget,
        activeGazeWorldTarget: anim.hasActiveGazeWorldTarget ? anim.activeGazeWorldTarget : null,
      },
      _focusResolved,
    );

    if (!_focusResolved.visible) {
      reticleRoot.visible = false;
      resources.sightlineObj.visible = false;
      return;
    }

    _reticleTargetPos.set(_focusResolved.groundX, 0.012, _focusResolved.groundZ);

    // Snap immediately on fresh toggle-ON so the indicator appears cleanly on target
    if (!wasEnabledRef.current) {
      wasEnabledRef.current = true;
      lastTargetKeyRef.current = targetKey;
      _reticlePos.copy(_reticleTargetPos);
      _reticleVel.set(0, 0, 0);
      scaleSpringRef.current.value = _focusResolved.radius * 0.85;
      scaleSpringRef.current.velocity = 2.6;
      opacitySpringRef.current.value = 0.65;
      opacitySpringRef.current.velocity = 2.0;
    } else if (targetKey !== lastTargetKeyRef.current) {
      lastTargetKeyRef.current = targetKey;
      scaleSpringRef.current.velocity = 2.2;
    }

    stepDampedSpring3D(_reticlePos, _reticleVel, _reticleTargetPos, 38, 0.96, dt);
    reticleRoot.position.set(_reticlePos.x, 0.012, _reticlePos.z);

    const scaleVal = stepDampedSpring1D(
      scaleSpringRef.current,
      _focusResolved.radius,
      40,
      0.85,
      dt,
    );
    const opacityVal = Math.max(
      0,
      Math.min(1, stepDampedSpring1D(opacitySpringRef.current, 1, 32, 1.0, dt)),
    );

    // Crisp charcoal-indigo (#27315A) on daylight paper, gently lifted at dusk/night for contrast
    const nightBlend = THREE.MathUtils.clamp((0.52 - anim.ambientLightLevel) * 2.2, 0, 1);
    resources.liveColor.copy(resources.dayColor).lerp(resources.nightColor, nightBlend);

    reticleRoot.visible = opacityVal > 0.015;
    const reticleAlpha = opacityVal * THREE.MathUtils.clamp(camCfg.reticleOpacity, 0.1, 1.0);
    if (reticleRoot.visible) {
      reticleRoot.scale.set(scaleVal, scaleVal, 1);
      if (outerRingGroupRef.current) {
        outerRingGroupRef.current.rotation.z += dt * 0.42;
      }
      if (innerMatRef.current) {
        innerMatRef.current.color.copy(resources.liveColor);
        innerMatRef.current.opacity = reticleAlpha;
      }
      if (outerMatRef.current) {
        outerMatRef.current.color.copy(resources.liveColor);
        outerMatRef.current.opacity = reticleAlpha * 0.72;
      }
      resources.tickMat.color.copy(resources.liveColor);
      resources.tickMat.opacity = reticleAlpha;
    }

    // Update pre-allocated dashed indigo ink sightline arc from Mi's live head origin to focusTargetWorld
    const ox = anim.headGazeOrigin[0];
    const oy = anim.headGazeOrigin[1];
    const oz = anim.headGazeOrigin[2];
    const tx = _focusResolved.targetX;
    const ty = _focusResolved.targetY;
    const tz = _focusResolved.targetZ;
    const dist = Math.hypot(tx - ox, ty - oy, tz - oz);

    if (camCfg.sightlineArcEnabled && dist > 0.22 && opacityVal > 0.015) {
      fillParabolicSightlinePoints(
        ox,
        oy,
        oz,
        tx,
        ty,
        tz,
        resources.sightlinePositions,
        SIGHTLINE_SEGMENTS,
      );
      resources.sightlineAttr.needsUpdate = true;
      resources.sightlineObj.computeLineDistances();
      resources.sightlineMat.color.copy(resources.liveColor);
      resources.sightlineMat.opacity = reticleAlpha * 0.62;
      resources.sightlineObj.visible = true;
    } else {
      resources.sightlineObj.visible = false;
    }
  });

  return (
    <>
      <group
        ref={reticleRootRef}
        visible={false}
        userData={{ isVisualHelper: true }}
        rotation={[-Math.PI / 2, 0, 0]}
        position={[0, 0.012, 0]}
      >
        {/* Crisp hand-drawn charcoal-indigo ink inner ring */}
        <mesh geometry={resources.innerRing} renderOrder={5} raycast={NOOP_RAYCAST} userData={{ isVisualHelper: true }}>
          <meshBasicMaterial
            ref={innerMatRef}
            color="#27315A"
            transparent
            opacity={0}
            depthWrite={false}
            toneMapped={false}
            side={THREE.DoubleSide}
          />
        </mesh>
        {/* Outer indigo ring + 4 rotating corner tick marks */}
        <group ref={outerRingGroupRef}>
          <mesh geometry={resources.outerRing} renderOrder={5} raycast={NOOP_RAYCAST} userData={{ isVisualHelper: true }}>
            <meshBasicMaterial
              ref={outerMatRef}
              color="#27315A"
              transparent
              opacity={0}
              depthWrite={false}
              toneMapped={false}
              side={THREE.DoubleSide}
            />
          </mesh>
          {tickAngles.map((ang, i) => (
            <mesh
              key={`ftick_${i}`}
              geometry={resources.tick}
              material={resources.tickMat}
              raycast={NOOP_RAYCAST}
              userData={{ isVisualHelper: true }}
              position={[Math.cos(ang) * 1.12, Math.sin(ang) * 1.12, 0.001]}
              rotation={[0, 0, ang]}
              renderOrder={5}
            />
          ))}
        </group>
      </group>
      <primitive object={resources.sightlineObj} />
    </>
  );
}

/**
 * Listens strictly on the WebGL canvas DOM element for 3 rapid taps within 2s & 48px
 * (ignoring UI overlays, draw mode, drag gestures, and active drawers), raycasts into
 * the 3D scene + ground plane, spawns the charcoal-ink ripple, and sends Mi to inspect.
 */
function TripleTapInspectController() {
  const { gl, camera, scene } = useThree();

  useEffect(() => {
    const dom = gl.domElement;
    if (!dom) return;

    const detector = createTripleTapDetector();
    const raycaster = new THREE.Raycaster();
    const ndc = new THREE.Vector2();
    const groundPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
    const groundHit = new THREE.Vector3();

    const shouldIgnoreEvent = (e: PointerEvent): boolean => {
      if (worldEditStore.isEditMode()) return true;
      if (e.target !== dom) return true;
      if (e.button !== 0 && e.pointerType === 'mouse') return true;
      const st = worldStore.getState();
      if (st.drawMode || st.isDraggingProp || st.activeDrawer !== 'none') return true;
      return false;
    };

    const onPointerDown = (e: PointerEvent) => {
      if (shouldIgnoreEvent(e)) return;
      detector.onPointerDown(e.clientX, e.clientY, e.pointerId, performance.now());
    };

    const hitsMiCharacterCollider = (clientX: number, clientY: number): boolean => {
      const miRoot = scene.getObjectByName('mi_character_root');
      if (!miRoot || !miRoot.visible) return false;
      const rect = dom.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return false;
      ndc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      ndc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(ndc, camera);
      const miHits = raycaster.intersectObject(miRoot, true);
      for (let i = 0; i < miHits.length; i++) {
        const obj = miHits[i].object;
        if (!isObjectActuallyVisible(obj) || obj.type === 'Sprite') continue;
        return true;
      }
      return false;
    };

    const onPointerCancel = () => {
      detector.reset();
    };

    const onPointerUp = (e: PointerEvent) => {
      if (shouldIgnoreEvent(e)) {
        detector.reset();
        return;
      }
      // Raycast Mi's character collider FIRST so rapid pokes/pats on Mi NEVER enter triple-tap inspect
      if (hitsMiCharacterCollider(e.clientX, e.clientY)) {
        detector.reset();
        return;
      }
      const triple = detector.onPointerUp(e.clientX, e.clientY, e.pointerId, performance.now());
      if (!triple.triggered) return;

      const rect = dom.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;

      ndc.x = ((triple.x - rect.left) / rect.width) * 2 - 1;
      ndc.y = -((triple.y - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(ndc, camera);

      const [miX, , miZ] = worldStore.anim.position;
      let hitX = 0;
      let hitY = 0;
      let hitZ = 0;
      let gotHit = false;

      // Raycast 3D world props first (ignoring Mi's own character meshes and invisible/disabled objects)
      const allowButterflies =
        getEffectiveButterflyCount(
          miConfigRef.current.world.butterflyCount,
          worldStore.getState().settings.ambientLife,
        ) > 0;
      const hits = raycaster.intersectObjects(scene.children, true);
      for (let i = 0; i < hits.length; i++) {
        const h = hits[i];
        if (!isObjectActuallyVisible(h.object)) continue;
        if (h.object.userData?.isVisualHelper) continue;
        if (!allowButterflies && isButterflyObject(h.object)) continue;
        // Skip sprites / sky / Mi's body radius
        if (h.object.type === 'Sprite') continue;
        const p = h.point;
        const liveRadius = carouselLiveRef.enabled
          ? CAROUSEL_DISC_RADIUS
          : miConfigRef.current.world.clearingRadius;
        if (p.y > 4.0 || p.y < -0.3) continue;
        if (Math.hypot(p.x, p.z) > liveRadius + 0.4) continue;
        if (p.y > 0.12 && Math.hypot(p.x - miX, p.z - miZ) < 0.55) continue;
        hitX = p.x;
        hitY = Math.max(0, p.y);
        hitZ = p.z;
        gotHit = true;
        break;
      }

      if (!gotHit) {
        if (!raycaster.ray.intersectPlane(groundPlane, groundHit)) return;
        const clamped = clampToIsland(groundHit.x, groundHit.z);
        hitX = clamped.x;
        hitY = 0;
        hitZ = clamped.z;
      }

      const clampedFinal = clampToIsland(hitX, hitZ);
      hitX = clampedFinal.x;
      hitZ = clampedFinal.z;

      // Match nearest 3D world object within 1.35m (excluding sky)
      const perceived = miWorldModel.getPerceivedObjects();
      let matchedObjId: string | null = null;
      let bestDist = 1.35;
      for (let i = 0; i < perceived.length; i++) {
        const obj = perceived[i];
        if (obj.category === 'sky') continue;
        const d = Math.hypot(obj.position[0] - hitX, obj.position[2] - hitZ);
        if (d < bestDist) {
          bestDist = d;
          matchedObjId = obj.id;
        }
      }

      worldStore.triggerInspectRipple(hitX, hitY, hitZ);
      soundEngine.playSoftChime(580);
      void actionRunner.handleTripleTapInspect([hitX, hitY, hitZ], matchedObjId);
    };

    dom.addEventListener('pointerdown', onPointerDown, { passive: true });
    dom.addEventListener('pointerup', onPointerUp, { passive: true });
    dom.addEventListener('pointercancel', onPointerCancel, { passive: true });
    return () => {
      dom.removeEventListener('pointerdown', onPointerDown);
      dom.removeEventListener('pointerup', onPointerUp);
      dom.removeEventListener('pointercancel', onPointerCancel);
    };
  }, [gl, camera, scene]);

  return null;
}

function WebGLContextGuard({ isPageHidden }: { isPageHidden: boolean }) {
  const gl = useThree((s) => s.gl);
  const invalidate = useThree((s) => s.invalidate);
  const frameloop = useThree((s) => s.frameloop);

  useEffect(() => {
    const canvas = gl.domElement;
    if (!canvas) return;
    const onContextLost = (e: Event) => {
      e.preventDefault();
    };
    const onContextRestored = () => {
      try {
        gl.resetState();
      } catch {
        /* ignore if renderer state is already clean */
      }
      invalidate();
    };
    const onWake = () => {
      if (!isPageHidden && frameloop !== 'never') {
        invalidate();
      }
    };
    let resizeDebounceId: number | null = null;
    const onViewportResize = () => {
      if (isPageHidden || frameloop === 'never') return;
      // Immediately repaint current frame so keyboard open/close never reveals a cleared canvas
      invalidate();
      if (resizeDebounceId !== null) {
        window.clearTimeout(resizeDebounceId);
      }
      resizeDebounceId = window.setTimeout(() => {
        resizeDebounceId = null;
        if (!isPageHidden) {
          invalidate();
        }
      }, 50);
    };
    const vv = window.visualViewport;
    canvas.addEventListener('webglcontextlost', onContextLost, false);
    canvas.addEventListener('webglcontextrestored', onContextRestored, false);
    window.addEventListener('focus', onWake);
    window.addEventListener('pageshow', onWake);
    window.addEventListener('resize', onViewportResize, { passive: true });
    vv?.addEventListener('resize', onViewportResize, { passive: true });
    return () => {
      if (resizeDebounceId !== null) {
        window.clearTimeout(resizeDebounceId);
      }
      canvas.removeEventListener('webglcontextlost', onContextLost, false);
      canvas.removeEventListener('webglcontextrestored', onContextRestored, false);
      window.removeEventListener('focus', onWake);
      window.removeEventListener('pageshow', onWake);
      window.removeEventListener('resize', onViewportResize);
      vv?.removeEventListener('resize', onViewportResize);
    };
  }, [gl, invalidate, isPageHidden, frameloop]);

  // R3F's setFrameloop('always') does NOT call invalidate() on its own, so kick the loop
  // both immediately and on the next animation frame once frameloop leaves 'never'.
  useEffect(() => {
    if (isPageHidden || frameloop === 'never') return;
    invalidate();
    const rafId = window.requestAnimationFrame(() => invalidate());
    const timerId = window.setTimeout(() => invalidate(), 80);
    return () => {
      window.cancelAnimationFrame(rafId);
      window.clearTimeout(timerId);
    };
  }, [isPageHidden, frameloop, invalidate]);

  return null;
}

export function SketchbookWorld() {
  const [swWebGL] = useState(() => isSoftwareWebGL());
  const [isPageHidden, setIsPageHidden] = useState(
    () => typeof document !== 'undefined' && document.hidden,
  );
  const carousel = useCarouselStore();
  const drawMode = useWorldStore((s) => s.drawMode);
  const timeOfDay = useWorldStore((s) => s.settings.timeOfDay);
  const weather = useWorldStore((s) => s.settings.weather);
  const ambientLife = useWorldStore((s) => s.settings.ambientLife);
  const hasCaughtButterfly = useWorldStore((s) => Boolean(s.caughtButterfly));
  const shadowsEnabled = useWorldStore((s) => s.settings.shadowsEnabled);
  const cameraFov = useWorldStore((s) => s.settings.cameraFov);
  const cameraFocus = useWorldStore((s) => s.cameraFocus);
  const editMode = useWorldEditStore().editMode;
  const tuneCfg = useMiTuneConfig();
  const effectiveButterflyCount = getEffectiveButterflyCount(
    tuneCfg.world.butterflyCount,
    ambientLife,
  );
  const pointerDownRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  const lastSkyWhisperAtRef = useRef(0);
  const skyTapCountRef = useRef(0);
  const warmPaperVignette = tuneCfg.world.warmPaperVignette;
  const focusVignettePct = tuneCfg.camera.focusVignettePct;
  const { focusLineEnabled } = useFirstPersonVision();
  const baseVignette = resolveFocusVignetteOpacity(cameraFocus);
  const focusBoost = Math.min(0.55, baseVignette * (focusVignettePct / 18));
  const vignetteOpacity = carousel.enabled || editMode
    ? 0
    : Math.min(0.62, (warmPaperVignette ? 0.16 : 0) + focusBoost);
  const canvasBgHex = carousel.enabled
    ? carousel.era === 'ep12_winter'
      ? CAROUSEL_WINTER_SKY
      : carousel.era === 'twilight'
        ? CAROUSEL_TWILIGHT_SKY
        : CAROUSEL_DAYLIGHT_VOID
    : '#f8f7f3';

  useEffect(() => {
    if (typeof document === 'undefined') return;
    const onVisibilityChange = () => {
      setIsPageHidden(document.hidden);
    };
    document.addEventListener('visibilitychange', onVisibilityChange);
    return () => {
      document.removeEventListener('visibilitychange', onVisibilityChange);
    };
  }, []);

  // Only pause rAF when the browser tab / Android app is genuinely hidden (`document.hidden`).
  // Never freeze the 3D scene while Settings is open or models download in native sidecars.
  const isWorldPaused = isPageHidden;
  const useDemandPacer = !isWorldPaused && swWebGL;
  const activeFrameloop: 'never' | 'demand' | 'always' = isWorldPaused
    ? 'never'
    : useDemandPacer
      ? 'demand'
      : 'always';

  return (
    <div
      className="fixed inset-0 h-[100dvh] w-full z-0 select-none"
      style={{ backgroundColor: canvasBgHex }}
      data-testid="world-canvas"
      data-carousel-mode={carousel.enabled ? carousel.era : 'legacy'}
      data-paused={isWorldPaused ? 'true' : 'false'}
      data-throttled="false"
      data-camera-focus={cameraFocus}
      data-focus-3d={focusLineEnabled ? 'on' : 'off'}
      data-edit-mode={editMode ? 'on' : 'off'}
      data-clearing-radius={tuneCfg.world.clearingRadius}
      data-prop-spread={tuneCfg.world.propSpread}
      data-fence-style={tuneCfg.world.fenceStyle}
      data-foliage-density={tuneCfg.world.foliageDensity}
      data-meadow-grass={tuneCfg.world.meadowGrassDensity}
      onPointerDownCapture={(e) => {
        pointerDownRef.current.x = e.clientX;
        pointerDownRef.current.y = e.clientY;
        worldStore.markUserInteraction();
      }}
      onWheelCapture={() => worldStore.markUserInteraction()}
    >
      <Canvas
        shadows={shadowsEnabled && !swWebGL}
        dpr={swWebGL ? 1 : [1, 2.5]}
        frameloop={activeFrameloop}
        resize={{ debounce: { scroll: 50, resize: 45 } }}
        camera={{ position: [0.3, 4.35, 9.6], fov: cameraFov, near: 0.25, far: 160 }}
        gl={{
          antialias: true,
          preserveDrawingBuffer: true,
          powerPreference: 'high-performance',
          toneMapping: THREE.NoToneMapping,
          outputColorSpace: THREE.SRGBColorSpace,
        }}
        onPointerMissed={(e) => {
          if (worldEditStore.isEditMode()) return;
          const st = worldStore.getState();
          if (st.drawMode || st.isDraggingProp || st.activeDrawer !== 'none') return;
          const dx = e.clientX - pointerDownRef.current.x;
          const dy = e.clientY - pointerDownRef.current.y;
          if (dx * dx + dy * dy > 36) return;

          worldStore.selectProp(null);
          worldStore.setFocusTarget(null, { gaze: false });

          // Clean empty-air / sky tap: gentle upward sky glance (never hallucinate butterflies)
          const vw = typeof window !== 'undefined' ? Math.max(1, window.innerWidth) : 1280;
          const vh = typeof window !== 'undefined' ? Math.max(1, window.innerHeight) : 720;
          const isUpperSkyTap = e.clientY < vh * 0.65;
          if (!isUpperSkyTap) return;

          const [miX, , miZ] = worldStore.anim.position;
          const nx = (e.clientX / vw) * 2 - 1;
          const skyPoint: [number, number, number] = [
            miX + nx * 4.2,
            5.2,
            miZ - 4.5,
          ];
          worldStore.anim.lookTarget = skyPoint;
          worldStore.anim.gazeQueue = [
            { target: skyPoint, holdSec: 2.1, tilt: 0.1 },
            { target: null, holdSec: 1.0, tilt: 0 },
          ];

          const now = Date.now();
          skyTapCountRef.current += 1;
          if (
            !st.isThinking &&
            !worldStore.anim.isDrawing &&
            now - lastSkyWhisperAtRef.current >= 10_000 &&
            skyTapCountRef.current % 2 === 1
          ) {
            lastSkyWhisperAtRef.current = now;
            const text = pickSkyTapWhisper({
              skyPreset: miConfigRef.current.world.skyPreset,
              weather: st.settings.weather,
              timeOfDay: st.settings.timeOfDay,
              seed: skyTapCountRef.current + Math.floor(now / 1000),
            });
            worldStore.speakReaction(
              {
                text,
                mood: 'curious',
                gesture: 'tilt',
                durationMs: 3600,
              },
              'ambient',
            );
          }
        }}
      >
        <WebGLContextGuard isPageHidden={isWorldPaused} />
        <SoftwareWebGLPacer enabled={useDemandPacer} intervalMs={90} />
        <LiveRendererControls />
        <CameraSensoryBridge />
        <TripleTapInspectController />

        {carousel.enabled ? (
          <>
            <WorldEditSceneController />
            <CarouselAtmosphere shadowsEnabled={shadowsEnabled && !swWebGL} />
            <CarouselFloatingDisc />
            <CarouselMonochromeRocksAndSpikes />
            <CarouselSnowAndFootprints />
            <CarouselSketchySun />
            <CarouselCanonicalProps />
            {carousel.era !== 'white_void' && <FootstepDustPuffs />}
            <WalkRippleIndicator />
            <Sketchbook3DFocusIndicator />
            <TripleRingInspectRipple />
            {carousel.era !== 'white_void' && (effectiveButterflyCount > 0 || hasCaughtButterfly) && (
              <PerchingOrigamiButterflies />
            )}
            <StackablePhysicsBlocks />
            {carousel.era !== 'white_void' && <FloorCanvas />}
            {carousel.era !== 'white_void' && <InteractiveProps />}
            <ChibiCharacter />
            <UserAvatar />
            <CameraRig />
          </>
        ) : (
          <>
            <WorldEditSceneController />
            <AtmosphereLighting shadowsEnabled={shadowsEnabled && !swWebGL} />
            <SketchyInkSunAndMoon />
            <SketchyPaperClouds />

            <FloatingPaperIsland />
            <DistantHorizonSilhouettes />
            <LivingMeadowFoliage />
            <FootstepDustPuffs />
            <AmbientSunMotes />
            <DynamicPerimeterFence />
            <WalkRippleIndicator />
            <Sketchbook3DFocusIndicator />
            <TripleRingInspectRipple />

            <EditableWorldProp id="bench" boundsIds={['bench']}>
              <MinimalistInkBench />
            </EditableWorldProp>
            <EditableWorldProp id="mailbox" boundsIds={['mailbox']}>
              <MinimalistInkMailbox />
            </EditableWorldProp>
            <EditableWorldProp id="blocks" boundsIds={['blocks']}>
              <StackedGrayBlocks />
            </EditableWorldProp>
            <MinimalistStonesAndGrass />
            <EditableWorldProp id="tree" boundsIds={['tree']}>
              <SketchyInkTree />
            </EditableWorldProp>
            <EditableWorldProp id="streetlamp" boundsIds={['streetlamp', 'lamp']}>
              <InkStreetLamp />
            </EditableWorldProp>
            <EditableWorldProp id="puddle" boundsIds={['puddle']}>
              <RainPuddleAndPaperBoat />
            </EditableWorldProp>
            <EditableWorldProp id="sprout" boundsIds={['sprout']}>
              <TinyPottedSprout />
            </EditableWorldProp>
            <EditableWorldProp id="books" boundsIds={['books']}>
              <StackedStorybooksAndPencil />
            </EditableWorldProp>
            <EditableWorldProp id="carousel" boundsIds={['carousel']}>
              <WindUpCarouselMusicBox />
            </EditableWorldProp>
            <EditableWorldProp id="gazebo" boundsIds={['gazebo']}>
              <OctagonalLanternGazebo />
            </EditableWorldProp>
            <EditableWorldProp id="garden" boundsIds={['garden']}>
              <FlowerGardenPatch />
            </EditableWorldProp>
            {(effectiveButterflyCount > 0 || hasCaughtButterfly) && <PerchingOrigamiButterflies />}
            <StackablePhysicsBlocks />
            <EditableWorldProp id="lantern" boundsIds={['lantern', 'portable_lantern']}>
              <PortableWarmLantern />
            </EditableWorldProp>
            <EditableWorldProp id="chimes" boundsIds={['chimes']} ringRadius={0.82}>
              <MeadowChimesStand />
            </EditableWorldProp>
            <EditableWorldProp id="pinwheel" boundsIds={['pinwheel']} ringRadius={0.74}>
              <PaperPinwheelPatch />
            </EditableWorldProp>
            <EditableWorldProp id="telescope" boundsIds={['telescope']} ringRadius={0.76}>
              <StargazingTelescope />
            </EditableWorldProp>
            <EditableWorldProp id="picnic" boundsIds={['picnic']} ringRadius={1.22}>
              <CozyPicnicBlanket />
            </EditableWorldProp>
            <EditableWorldProp id="blocks_pile" boundsIds={['blocks_pile']} ringRadius={0.68}>
              <ToyBlocksCluster />
            </EditableWorldProp>

            <QuietAtmosphericParticles
              timeOfDay={timeOfDay}
              weather={weather}
              ambientLife={ambientLife}
            />

            <FloorCanvas />
            <EditableWorldProp id="easel" boundsIds={['easel']}>
              <EaselProp />
            </EditableWorldProp>
            <InteractiveProps />
            <ChibiCharacter />
            <UserAvatar />
            <CameraRig />
          </>
        )}
      </Canvas>

      {/* Subtle warm paper & focus vignette overlay framing the sketchbook meadow */}
      <div
        aria-hidden="true"
        data-testid="focus-vignette-overlay"
        data-vignette-opacity={vignetteOpacity}
        className="pointer-events-none fixed inset-0 z-[1] transition-opacity duration-500 ease-out"
        style={{
          opacity: vignetteOpacity,
          background:
            focusBoost > 0.04
              ? 'radial-gradient(ellipse 68% 62% at 50% 45%, rgba(28, 33, 56, 0) 56%, rgba(28, 33, 56, 0.52) 100%)'
              : 'radial-gradient(ellipse 76% 72% at 50% 48%, rgba(62, 52, 38, 0) 64%, rgba(62, 52, 38, 0.24) 100%)',
        }}
      />
    </div>
  );
}

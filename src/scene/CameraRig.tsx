import { useEffect, useRef } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import { useWorldStore, worldStore } from '../store/worldStore';
import { worldEditStore } from '../store/worldEditStore';
import { miConfigRef } from '../config/miTuneConfig';
import {
  CAMERA_MIN_GROUND_Y,
  CAMERA_UI_SAFE_Y_OFFSET,
  clampCameraGroundClearance,
  computeAutoTwoShotFrame,
  computeAvatarThirdPersonFrame,
  computeDynamicUiFramingOffsets,
  computeMiPortraitFrame,
  computeModeTransitionSpringBoost,
  computePropFocusFrame,
  computeTogetherFrame,
  computeWideClearingFrame,
  FOCUS_LANDMARK_SPECS,
  stepDampedSpring1D,
  stepDampedSpring3D,
  type DynamicUiFramingInput,
  type DynamicUiFramingOutput,
} from './cameraFocusMath';
import {
  applyFirstPersonLookDelta,
  computeFirstPersonEyeY,
  initFirstPersonYawPitch,
  normalizeAngleDelta,
  userAvatarState,
} from '../character/userAvatarState';
import { avatarHugState } from '../character/avatarHugController';
import { getCachedPropBounds } from './propBoundsRegistry';
import { computeCameraFar, computeOrbitMaxDistance } from './worldSpaceMath';
import {
  applyCameraGroundTranslation,
  applyCameraScreenSpacePan,
  cameraJoystickState,
  computeCameraXZBasis,
  computeTwoFingerPanAndPinch,
  FREE_CAMERA_MIN_GROUND_Y,
  FREE_TARGET_MAX_Y,
  FREE_TARGET_MIN_Y,
  isMultiTouchNavigationActive,
  TWO_FINGER_LIFT_GRACE_MS,
  TWO_FINGER_PINCH_UNLOCK_PX,
} from './cameraNavMath';
import type { FocusTargetInfo } from '../types';
import { dampSpring } from '../world/miMeadowPolish';
import { groundPatchPoolStore } from '../world/miGroundCanvasPool';
import { CAROUSEL_ANCHORS, CAROUSEL_DISC_RADIUS, carouselLiveRef } from '../store/carouselStore';

// Pre-allocated scratch vectors & spring states outside useFrame (zero per-frame GC!)
const _desiredPos = new THREE.Vector3(0, 2.42, 5.85);
const _desiredTarget = new THREE.Vector3(0, 1.0, -0.45);
const _freeTarget = new THREE.Vector3(0, 1.0, -0.45);
const _posVel = new THREE.Vector3(0, 0, 0);
const _targetVel = new THREE.Vector3(0, 0, 0);
const _prevCamPos = new THREE.Vector3(0, 2.42, 5.85);
const _camForward = new THREE.Vector3();
const _camForwardXZ = new THREE.Vector3(0, 0, -1);
const _camRightXZ = new THREE.Vector3(1, 0, 0);
const _camScreenRight = new THREE.Vector3(1, 0, 0);
const _camScreenUp = new THREE.Vector3(0, 1, 0);
const _camToTarget = new THREE.Vector3();
const _toMi = new THREE.Vector3();
const _fpStartPos = new THREE.Vector3();
const _fpStartTarget = new THREE.Vector3();
const _fpGoalPos = new THREE.Vector3();
const _fpGoalTarget = new THREE.Vector3();
const _activeTargetTuple: [number, number, number] = [0, 0, 0];
const _avatarPosTuple: [number, number, number] = [0, 0, 0];
const _focusTargetScratch: FocusTargetInfo = {
  id: 'carousel',
  label: 'carousel',
  position: [0, 0, 0],
  lookHeight: 0.65,
  footprintRadius: 0.72,
  inspected: true,
};

/**
 * Critically-damped spring 3D camera rig with Smart Director two-shot framing,
 * Portrait Close-Up (`Mi`), Prop Target Lock (`Focus`), Clearing Overview (`Wide`),
 * UI-safe vertical framing offset, ground-clearance clamping (`y >= 0.35`),
 * and zero per-frame allocations.
 */
export function CameraRig() {
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const { camera, gl, size } = useThree();
  const drawMode = useWorldStore((s) => s.drawMode);
  const activeCanvas = useWorldStore((s) => s.activeCanvas);
  const cameraFocus = useWorldStore((s) => s.cameraFocus);
  const isDraggingProp = useWorldStore((s) => s.isDraggingProp);
  const autoCameraTarget = useWorldStore((s) => s.autoCameraTarget);
  const settingsCameraFov = useWorldStore((s) => s.settings.cameraFov);
  const autoCameraFollow = useWorldStore((s) => s.settings.autoCameraFollow);

  const userOverrideUntil = useRef<number>(0);
  const isUserInteracting = useRef<boolean>(false);
  const initializedRef = useRef<boolean>(false);
  const prevFocusUpdatedAtRef = useRef<number>(0);
  const prevAvatarPosRef = useRef<{ x: number; y: number; z: number; valid: boolean }>({
    x: 0,
    y: 0,
    z: 0,
    valid: false,
  });
  const avatarEntrySpringUntilRef = useRef<number>(0);
  const avatarLookAheadRef = useRef({
    x: 0,
    z: 0,
    vx: { value: 0 },
    vz: { value: 0 },
  });
  const avatarTargetVelRef = useRef({
    vx: { value: 0 },
    vy: { value: 0 },
    vz: { value: 0 },
  });
  const fovSpringRef = useRef<{ value: number; velocity: number }>({
    value: settingsCameraFov || 46,
    velocity: 0,
  });
  const modeSwitchAtSecRef = useRef<number>(-10);
  const fpEntryElapsedRef = useRef<number>(1.0);
  const keyboardInsetRatioRef = useRef<number>(0);
  const uiOffsetYSpringRef = useRef<{ value: number; velocity: number }>({ value: 0, velocity: 0 });
  const uiOffsetRightSpringRef = useRef<{ value: number; velocity: number }>({ value: 0, velocity: 0 });
  const uiFramingInRef = useRef<DynamicUiFramingInput>({
    isPortrait: false,
    zenMode: false,
    drawMode: false,
    cameraFocus: 'auto',
    avatarControlsOpen: false,
    chatFocused: false,
    keyboardInsetRatio: 0,
    creatorDrawerOpen: false,
    mailCardOpen: false,
  });
  const uiFramingOutRef = useRef<DynamicUiFramingOutput>({
    targetYOffset: 0,
    targetScreenRightOffset: 0,
  });

  // Track mobile virtual keyboard occlusion cleanly via visualViewport (zero React re-renders!)
  useEffect(() => {
    if (typeof window === 'undefined' || !window.visualViewport) return;
    const vv = window.visualViewport;
    const updateKbInset = () => {
      const fullH = Math.max(window.innerHeight || 1, vv.height || 1);
      const occluded = Math.max(0, fullH - vv.height);
      const ratio = occluded > 110 ? Math.min(0.55, occluded / fullH) : 0;
      keyboardInsetRatioRef.current = ratio;
    };
    updateKbInset();
    vv.addEventListener('resize', updateKbInset);
    return () => {
      vv.removeEventListener('resize', updateKbInset);
    };
  }, []);

  // Apply configured default camera mode once on mount if non-default
  useEffect(() => {
    const avCfg = miConfigRef.current.avatar;
    if (avCfg.avatarEnabled && avCfg.firstPersonEnabled) {
      worldStore.setCameraFocus('first_person');
      return;
    }
    const defMode = miConfigRef.current.camera.defaultMode;
    if (defMode && defMode !== 'auto') {
      worldStore.setCameraFocus(defMode);
    }
  }, []);

  // Immediately clear orbit pause whenever user switches focus mode, draw target, or enables auto-follow;
  // when entering `'free'` mode, capture the live 3D OrbitControls target so there is zero jump;
  // when entering `'first_person'`, initialize fpYaw/fpPitch directly from live camera direction.
  useEffect(() => {
    userOverrideUntil.current = 0;
    modeSwitchAtSecRef.current = performance.now() / 1000;
    if (cameraFocus === 'free' && controlsRef.current) {
      _freeTarget.copy(controlsRef.current.target);
    }
    if (cameraFocus === 'first_person') {
      // Ensure comfortable conversational eye-level distance (>= 2.05m) when entering 1st Person
      // so switching POV never places the camera nose-to-nose inside Yumi's bangs.
      if (userAvatarState.active && avatarHugState.phase === 'none') {
        const miPos = worldStore.anim.position;
        const dx = userAvatarState.x - miPos[0];
        const dz = userAvatarState.z - miPos[2];
        const dist = Math.hypot(dx, dz);
        if (dist < 2.05) {
          const dirAngle = dist > 0.08 ? Math.atan2(dx, dz) : worldStore.anim.facingAngle + 0.32;
          const safeDist = 2.15;
          const maxR = carouselLiveRef.enabled
            ? CAROUSEL_DISC_RADIUS - 1.2
            : Math.max(2.5, miConfigRef.current.world.clearingRadius - 1.2);
          let nx = miPos[0] + Math.sin(dirAngle) * safeDist;
          let nz = miPos[2] + Math.cos(dirAngle) * safeDist;
          const r = Math.hypot(nx, nz);
          if (r > maxR && r > 1e-5) {
            nx = (nx / r) * maxR;
            nz = (nz / r) * maxR;
          }
          userAvatarState.x = nx;
          userAvatarState.z = nz;
          userAvatarState.heading = Math.atan2(miPos[0] - nx, miPos[2] - nz);
        }
        const dxLook = miPos[0] - userAvatarState.x;
        const dzLook = miPos[2] - userAvatarState.z;
        const horiz = Math.hypot(dxLook, dzLook);
        userAvatarState.fpYaw = horiz > 0.05 ? Math.atan2(dxLook, dzLook) : userAvatarState.heading;
        userAvatarState.fpPitch = -0.06;
      } else {
        camera.getWorldDirection(_camForward);
        const initAngles = initFirstPersonYawPitch(_camForward.x, _camForward.y, _camForward.z);
        userAvatarState.fpYaw = initAngles.yaw;
        userAvatarState.fpPitch = initAngles.pitch;
      }
      userAvatarState.fpEyeY = computeFirstPersonEyeY(
        userAvatarState.posture,
        userAvatarState.sitSurface,
        miConfigRef.current.avatar.avatarScale,
        userAvatarState.fpBobPhase,
        userAvatarState.speed,
        miConfigRef.current.avatar.firstPersonHeadBob,
      );
      _fpStartPos.copy(camera.position);
      if (controlsRef.current) {
        _fpStartTarget.copy(controlsRef.current.target);
      } else {
        _fpStartTarget.copy(camera.position).addScaledVector(_camForward, 2.5);
      }
      fpEntryElapsedRef.current = 0;
      _posVel.set(0, 0, 0);
      _targetVel.set(0, 0, 0);
    } else {
      fpEntryElapsedRef.current = 1.0;
    }
    if (cameraFocus === 'avatar') {
      // Brief initial smooth glide behind the avatar, then switch to orbit-friendly carry-follow
      avatarEntrySpringUntilRef.current = performance.now() + 850;
      prevAvatarPosRef.current.x = userAvatarState.x;
      prevAvatarPosRef.current.y = userAvatarState.y;
      prevAvatarPosRef.current.z = userAvatarState.z;
      prevAvatarPosRef.current.valid = userAvatarState.active;
    }
  }, [cameraFocus, drawMode, activeCanvas, autoCameraFollow, camera]);

  // First-Person 1-finger / mouse drag look-around on empty canvas space:
  // Never calls stopPropagation on pointerdown so quick taps on Mi (poke), head/cheek rubs
  // (caress), and 3D prop taps (chimes, pinwheel, mailbox, easel, blocks) keep working cleanly!
  useEffect(() => {
    const dom = gl.domElement;
    if (!dom) return;

    let lookPointerId: number | null = null;
    let startX = 0;
    let startY = 0;
    let lastX = 0;
    let lastY = 0;
    let dragEngaged = false;

    const isFpLookAllowed = (): boolean => {
      const st = worldStore.getState();
      return (
        st.cameraFocus === 'first_person' &&
        miConfigRef.current.avatar.avatarEnabled &&
        userAvatarState.active &&
        !st.drawMode &&
        !worldEditStore.isEditMode()
      );
    };

    const onFpPointerDown = (e: PointerEvent) => {
      if (!isFpLookAllowed()) return;
      if (e.target !== dom) return;
      if (e.pointerType === 'mouse' && e.button !== 0) return;
      if (isMultiTouchNavigationActive() || worldStore.anim.caressOrbitLocked) return;
      if (lookPointerId !== null) return;

      lookPointerId = e.pointerId;
      startX = e.clientX;
      startY = e.clientY;
      lastX = e.clientX;
      lastY = e.clientY;
      dragEngaged = false;
    };

    const onFpPointerMove = (e: PointerEvent) => {
      if (lookPointerId !== e.pointerId) return;
      if (
        !isFpLookAllowed() ||
        isMultiTouchNavigationActive() ||
        worldStore.anim.caressOrbitLocked
      ) {
        if (dragEngaged) {
          dragEngaged = false;
          worldStore.setUserOrbitingCamera(false);
        }
        lookPointerId = null;
        return;
      }

      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;

      if (!dragEngaged) {
        const travel = Math.hypot(e.clientX - startX, e.clientY - startY);
        if (travel < 5) return;
        dragEngaged = true;
        worldStore.setUserOrbitingCamera(true);
      }

      applyFirstPersonLookDelta(
        userAvatarState,
        dx,
        dy,
        miConfigRef.current.avatar.firstPersonLookSensitivity,
      );
      worldStore.anim.cameraMovingAt = performance.now();
    };

    const onFpPointerEnd = (e: PointerEvent) => {
      if (lookPointerId !== e.pointerId) return;
      if (dragEngaged) {
        worldStore.setUserOrbitingCamera(false);
      }
      lookPointerId = null;
      dragEngaged = false;
    };

    const onFpBlur = () => {
      if (dragEngaged) {
        worldStore.setUserOrbitingCamera(false);
      }
      lookPointerId = null;
      dragEngaged = false;
    };

    dom.addEventListener('pointerdown', onFpPointerDown);
    window.addEventListener('pointermove', onFpPointerMove);
    window.addEventListener('pointerup', onFpPointerEnd);
    window.addEventListener('pointercancel', onFpPointerEnd);
    window.addEventListener('blur', onFpBlur);

    return () => {
      dom.removeEventListener('pointerdown', onFpPointerDown);
      window.removeEventListener('pointermove', onFpPointerMove);
      window.removeEventListener('pointerup', onFpPointerEnd);
      window.removeEventListener('pointercancel', onFpPointerEnd);
      window.removeEventListener('blur', onFpBlur);
    };
  }, [gl]);

  // Two-finger swipe camera panning with strict rotation lock, simultaneous pinch-to-zoom,
  // and 140ms lift-off anti-spin grace window (works in normal play AND Ground Edit Mode).
  useEffect(() => {
    const dom = gl.domElement;
    if (!dom) return;

    const activePointers = new Map<number, { x: number; y: number }>();
    let gestureStartDist = 0;
    let pinchUnlocked = false;
    let twoFingerEngaged = false;

    const getTwoActive = (): [
      [number, { x: number; y: number }],
      [number, { x: number; y: number }],
    ] | null => {
      if (activePointers.size < 2) return null;
      const it = activePointers.entries();
      const first = it.next().value;
      const second = it.next().value;
      if (!first || !second) return null;
      return [first, second];
    };

    const enterTwoFingerMode = () => {
      const pair = getTwoActive();
      if (!pair) return;
      const [[, a], [, b]] = pair;
      gestureStartDist = Math.hypot(b.x - a.x, b.y - a.y);
      pinchUnlocked = false;
      twoFingerEngaged = true;

      cameraJoystickState.multiTouchPanning = true;
      cameraJoystickState.multiTouchGraceUntil = performance.now() + TWO_FINGER_LIFT_GRACE_MS;

      // Immediately cancel any active OrbitControls rotation, Edit Mode prop drag, or caress lock
      const controls = controlsRef.current;
      if (controls) {
        controls.enableRotate = false;
        controls.enabled = false;
      }
      if (isUserInteracting.current) {
        isUserInteracting.current = false;
        worldStore.setUserOrbitingCamera(false);
      }
      if (worldEditStore.getSnapshot().draggingId) {
        worldEditStore.endDrag();
        document.body.style.cursor = 'auto';
      }
      worldStore.anim.caressOrbitLocked = false;
      _posVel.set(0, 0, 0);
      _targetVel.set(0, 0, 0);
    };

    const onPointerDown = (e: PointerEvent) => {
      if (e.pointerType === 'mouse') return;
      if (worldStore.getState().drawMode) return;
      if (e.target !== dom) return;

      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (activePointers.size >= 2 && miConfigRef.current.camera.twoFingerSwipePan) {
        if (!twoFingerEngaged) {
          enterTwoFingerMode();
        }
        e.stopImmediatePropagation();
        e.preventDefault();
      }
    };

    const onPointerMove = (e: PointerEvent) => {
      if (e.pointerType === 'mouse') return;
      const tracked = activePointers.get(e.pointerId);
      if (!tracked) return;

      if (!twoFingerEngaged) {
        tracked.x = e.clientX;
        tracked.y = e.clientY;
        return;
      }

      // Suppress single-finger orbit while remaining finger lifts after a 2-finger gesture
      e.stopImmediatePropagation();
      e.preventDefault();

      const pair = getTwoActive();
      const controls = controlsRef.current;
      if (!pair || !controls) {
        tracked.x = e.clientX;
        tracked.y = e.clientY;
        return;
      }

      const [[idA, ptA], [idB, ptB]] = pair;
      if (e.pointerId !== idA && e.pointerId !== idB) {
        tracked.x = e.clientX;
        tracked.y = e.clientY;
        return;
      }

      const prevA = { x: ptA.x, y: ptA.y };
      const prevB = { x: ptB.x, y: ptB.y };
      const currA = e.pointerId === idA ? { x: e.clientX, y: e.clientY } : prevA;
      const currB = e.pointerId === idB ? { x: e.clientX, y: e.clientY } : prevB;

      // Update tracked coordinate right away
      tracked.x = e.clientX;
      tracked.y = e.clientY;

      const currDist = Math.hypot(currB.x - currA.x, currB.y - currA.y);
      if (!pinchUnlocked && Math.abs(currDist - gestureStartDist) >= TWO_FINGER_PINCH_UNLOCK_PX) {
        pinchUnlocked = true;
      }

      const camCfg = miConfigRef.current.camera;
      const clearingRadius = miConfigRef.current.world.clearingRadius;
      const zoomDist = camera.position.distanceTo(controls.target);
      const rect = dom.getBoundingClientRect();

      const delta = computeTwoFingerPanAndPinch(prevA, prevB, currA, currB, {
        zoomDist,
        viewportHeight: rect.height || window.innerHeight || 800,
        panSensitivity: camCfg.twoFingerPanSensitivity,
        invertPan: camCfg.invertPanDirection,
        pinchUnlocked,
        pinchDeadzonePx: 3.0,
      });

      // Extract camera's true orthogonal local screen axes (both 90° perpendicular to the view ray
      // so two-finger vertical/horizontal swipes NEVER dolly or zoom the camera).
      camera.updateMatrixWorld();
      _camScreenRight.setFromMatrixColumn(camera.matrixWorld, 0).normalize();
      _camScreenUp.setFromMatrixColumn(camera.matrixWorld, 1).normalize();

      const moved = applyCameraScreenSpacePan(
        camera.position,
        controls.target,
        delta.panRight,
        delta.panUp,
        _camScreenRight,
        _camScreenUp,
        clearingRadius * 1.12,
        FREE_TARGET_MIN_Y,
        FREE_TARGET_MAX_Y,
        FREE_CAMERA_MIN_GROUND_Y,
      );

      let zoomed = false;
      if (Math.abs(delta.zoomScale - 1) > 1e-4) {
        _camToTarget.subVectors(camera.position, controls.target);
        const curLen = _camToTarget.length();
        const zoomFactor = 1 + (delta.zoomScale - 1) * camCfg.pinchZoomSpeed;
        const nextLen = THREE.MathUtils.clamp(
          curLen * zoomFactor,
          controls.minDistance,
          controls.maxDistance,
        );
        if (curLen > 1e-4 && Math.abs(nextLen - curLen) > 1e-5) {
          _camToTarget.multiplyScalar(nextLen / curLen);
          camera.position.copy(controls.target).add(_camToTarget);
          zoomed = true;
        }
      }

      if (moved || zoomed) {
        if (camera.position.y < FREE_CAMERA_MIN_GROUND_Y) {
          camera.position.y = FREE_CAMERA_MIN_GROUND_Y;
        }
        _freeTarget.copy(controls.target);
        const nowPerf = performance.now();
        worldStore.anim.cameraMovingAt = nowPerf;
        _posVel.set(0, 0, 0);
        _targetVel.set(0, 0, 0);
        if (!worldEditStore.isEditMode() && worldStore.getState().cameraFocus !== 'free') {
          worldStore.setCameraFocus('free');
        }
      }
    };

    const onPointerEnd = (e: PointerEvent) => {
      if (e.pointerType === 'mouse') return;
      if (!activePointers.has(e.pointerId)) return;
      activePointers.delete(e.pointerId);

      const nowPerf = performance.now();
      if (twoFingerEngaged) {
        if (activePointers.size === 1) {
          // Dropped 2 -> 1 finger: start 140ms anti-spin grace window & keep rotation locked
          // until all fingers lift so releasing one finger slightly early NEVER spins the camera.
          cameraJoystickState.multiTouchGraceUntil = nowPerf + TWO_FINGER_LIFT_GRACE_MS;
        } else if (activePointers.size === 0) {
          twoFingerEngaged = false;
          pinchUnlocked = false;
          cameraJoystickState.multiTouchPanning = false;
          cameraJoystickState.multiTouchGraceUntil = Math.max(
            cameraJoystickState.multiTouchGraceUntil,
            nowPerf + 40,
          );
        }
      }
    };

    const onTouchMovePreventScroll = (e: TouchEvent) => {
      if (twoFingerEngaged || (e.touches.length >= 2 && miConfigRef.current.camera.twoFingerSwipePan)) {
        e.preventDefault();
      }
    };

    const onWindowBlur = () => {
      activePointers.clear();
      twoFingerEngaged = false;
      pinchUnlocked = false;
      cameraJoystickState.multiTouchPanning = false;
    };

    dom.addEventListener('pointerdown', onPointerDown, true);
    window.addEventListener('pointermove', onPointerMove, { capture: true, passive: false });
    window.addEventListener('pointerup', onPointerEnd, true);
    window.addEventListener('pointercancel', onPointerEnd, true);
    dom.addEventListener('touchmove', onTouchMovePreventScroll, { passive: false });
    window.addEventListener('blur', onWindowBlur);

    return () => {
      dom.removeEventListener('pointerdown', onPointerDown, true);
      window.removeEventListener('pointermove', onPointerMove, true);
      window.removeEventListener('pointerup', onPointerEnd, true);
      window.removeEventListener('pointercancel', onPointerEnd, true);
      dom.removeEventListener('touchmove', onTouchMovePreventScroll);
      window.removeEventListener('blur', onWindowBlur);
      cameraJoystickState.multiTouchPanning = false;
    };
  }, [gl, camera]);

  useFrame((state, rawDelta) => {
    const controls = controlsRef.current;
    if (!controls) return;

    const dt = Math.min(Math.max(rawDelta, 0.001), 0.05);
    const nowSec = state.clock.elapsedTime;
    const nowPerf = performance.now();
    const nowPerfSec = nowPerf / 1000;
    const anim = worldStore.anim;
    const camCfg = miConfigRef.current.camera;
    const isPortrait = size.width / Math.max(size.height, 1) < 0.85;
    const baseFov = THREE.MathUtils.clamp(camCfg.baseFov || settingsCameraFov || 46, 32, 65);
    const portraitFov = THREE.MathUtils.clamp(camCfg.portraitFov || 36, 26, 48);
    const extraVertOffset = (camCfg.verticalOffset ?? 0.14) - CAMERA_UI_SAFE_Y_OFFSET;

    const avatarActiveNow = miConfigRef.current.avatar.avatarEnabled && userAvatarState.active;
    const isEditModeNow = worldEditStore.isEditMode();
    const isFirstPersonNow =
      cameraFocus === 'first_person' && avatarActiveNow && !drawMode && !isEditModeNow;

    // Live-sync OrbitControls feel, caress orbit lock, 2-finger pan lock & 1st-person lock (zero allocations)
    const multiTouchLocked = isMultiTouchNavigationActive(nowPerf);
    controls.enableRotate = !multiTouchLocked && !isFirstPersonNow;
    controls.enabled =
      !drawMode &&
      !isDraggingProp &&
      !carouselLiveRef.userDraggingProp &&
      !anim.caressOrbitLocked &&
      !multiTouchLocked &&
      !isFirstPersonNow;
    if (
      (anim.caressOrbitLocked || carouselLiveRef.userDraggingProp || multiTouchLocked || isFirstPersonNow) &&
      isUserInteracting.current
    ) {
      isUserInteracting.current = false;
      worldStore.setUserOrbitingCamera(false);
    }
    const clearingRadius = carouselLiveRef.enabled
      ? CAROUSEL_DISC_RADIUS
      : miConfigRef.current.world.clearingRadius;
    controls.rotateSpeed = camCfg.orbitSensitivity;
    controls.zoomSpeed = camCfg.pinchZoomSpeed;
    controls.minDistance = camCfg.minZoomDist;
    controls.maxDistance = carouselLiveRef.enabled
      ? 19.5
      : Math.max(
          camCfg.minZoomDist + 1.0,
          computeOrbitMaxDistance(clearingRadius, camCfg.maxZoomDist),
        );
    if (camera instanceof THREE.PerspectiveCamera) {
      const desiredFar = computeCameraFar(clearingRadius);
      if (Math.abs(camera.far - desiredFar) > 0.5) {
        camera.far = desiredFar;
        camera.updateProjectionMatrix();
      }
    }

    // If user tapped a new 3D prop, release any lingering orbit override right away
    if (anim.focusUpdatedAt !== prevFocusUpdatedAtRef.current) {
      prevFocusUpdatedAtRef.current = anim.focusUpdatedAt;
      if (!isUserInteracting.current) {
        userOverrideUntil.current = 0;
      }
    }

    // Track camera movement for Live Eyes adaptive 350ms cadence
    const camMovedDist = _prevCamPos.distanceTo(camera.position);
    if (initializedRef.current && camMovedDist > 0.012) {
      anim.cameraMovingAt = nowPerf;
    }
    if (!initializedRef.current) {
      _prevCamPos.copy(camera.position);
      if (camera instanceof THREE.PerspectiveCamera) {
        fovSpringRef.current.value = camera.fov;
        fovSpringRef.current.velocity = 0;
      }
      initializedRef.current = true;
    }

    // Feed live spatial camera cues into Mi's sensory state (zero allocations)
    const camDistToMi = Math.hypot(
      camera.position.x - anim.position[0],
      camera.position.y - (anim.position[1] + 0.9),
      camera.position.z - anim.position[2],
    );
    anim.cameraProximity = camDistToMi;

    camera.getWorldDirection(_camForward);
    // Keep worldEditStore updated with live camera pose so "+ Add Prop" spawns in front of camera
    worldEditStore.cameraWorldPos[0] = camera.position.x;
    worldEditStore.cameraWorldPos[1] = camera.position.y;
    worldEditStore.cameraWorldPos[2] = camera.position.z;
    worldEditStore.cameraWorldForward[0] = _camForward.x;
    worldEditStore.cameraWorldForward[1] = _camForward.y;
    worldEditStore.cameraWorldForward[2] = _camForward.z;

    _toMi
      .set(
        anim.position[0] - camera.position.x,
        anim.position[1] + 0.9 - camera.position.y,
        anim.position[2] - camera.position.z,
      )
      .normalize();
    const stareDot = _camForward.dot(_toMi);
    anim.cameraStareDot = stareDot;
    if (stareDot > 0.82 && camDistToMi < 9.5) {
      anim.cameraStareDuration = Math.min(20, anim.cameraStareDuration + dt);
    } else {
      anim.cameraStareDuration = Math.max(0, anim.cameraStareDuration - dt * 1.4);
    }

    const angularSpeed = dt > 0.0005 ? camMovedDist / Math.max(camDistToMi, 1) / dt : 0;
    anim.cameraAngularSpeed = anim.cameraAngularSpeed * 0.82 + angularSpeed * 0.18;
    _prevCamPos.copy(camera.position);

    let targetFov = baseFov;
    let shouldDriveCamera = false;
    const isEditMode = worldEditStore.isEditMode();

    // Camera-relative digital joystick XZ ground navigation (zero React setState, 60 FPS).
    // When Walk With Mi avatar mode is active (outside Edit Mode), the joystick steers the user's avatar instead!
    const avatarActive = miConfigRef.current.avatar.avatarEnabled && userAvatarState.active;
    const avatarSteersJoystick = avatarActive && !isEditMode;
    const joyMagSq =
      cameraJoystickState.x * cameraJoystickState.x +
      cameraJoystickState.y * cameraJoystickState.y;
    const joystickMoving =
      !drawMode && !avatarSteersJoystick && (cameraJoystickState.active || joyMagSq > 1e-6);
    if (joystickMoving && joyMagSq > 1e-6) {
      computeCameraXZBasis(_camForward.x, _camForward.z, _camForwardXZ, _camRightXZ);
      const zoomDist = camera.position.distanceTo(controls.target);
      const distScale = THREE.MathUtils.clamp(zoomDist / 6.5, 0.55, 2.8);
      const moveSpeed = 5.4 * camCfg.joystickMoveSpeed * distScale;
      const moved = applyCameraGroundTranslation(
        camera.position,
        controls.target,
        cameraJoystickState.x * moveSpeed * dt,
        cameraJoystickState.y * moveSpeed * dt,
        _camForwardXZ,
        _camRightXZ,
        clearingRadius * 1.12,
      );
      if (moved) {
        if (camera.position.y < FREE_CAMERA_MIN_GROUND_Y) {
          camera.position.y = FREE_CAMERA_MIN_GROUND_Y;
        }
        _freeTarget.copy(controls.target);
        anim.cameraMovingAt = nowPerf;
        _posVel.set(0, 0, 0);
        _targetVel.set(0, 0, 0);
        if (!isEditMode && worldStore.getState().cameraFocus !== 'free') {
          worldStore.setCameraFocus('free');
        }
      }
    }

    // Track avatar frame-to-frame delta for orbit-friendly third-person follow
    let avatarDx = 0;
    let avatarDz = 0;
    if (avatarActive) {
      if (prevAvatarPosRef.current.valid) {
        avatarDx = userAvatarState.x - prevAvatarPosRef.current.x;
        avatarDz = userAvatarState.z - prevAvatarPosRef.current.z;
      }
      prevAvatarPosRef.current.x = userAvatarState.x;
      prevAvatarPosRef.current.y = userAvatarState.y;
      prevAvatarPosRef.current.z = userAvatarState.z;
      prevAvatarPosRef.current.valid = true;
    } else {
      prevAvatarPosRef.current.valid = false;
    }

    if (isFirstPersonNow) {
      // Seamless eye-level First-Person POV: place camera directly at avatar eye position,
      // orient via fpYaw & clamped fpPitch, and skip OrbitControls update so it never fights.
      const hugLeanDip = 0.28 * Math.min(1, Math.max(0, userAvatarState.hugBlend));
      const eyeY = Math.max(0.45, userAvatarState.fpEyeY - hugLeanDip);

      if (
        avatarHugState.phase === 'approach' ||
        avatarHugState.phase === 'embrace_resist' ||
        avatarHugState.phase === 'embrace'
      ) {
        const miPos = worldStore.anim.position;
        const dxToMi = miPos[0] - userAvatarState.x;
        const dzToMi = miPos[2] - userAvatarState.z;
        const horizDist = Math.hypot(dxToMi, dzToMi);
        if (horizDist > 0.08) {
          const desiredYaw = Math.atan2(dxToMi, dzToMi);
          const miFaceY = miPos[1] + 0.86;
          const desiredPitch = THREE.MathUtils.clamp(
            Math.atan2(miFaceY - eyeY, horizDist),
            -0.68,
            0.22,
          );
          const yawDiff = normalizeAngleDelta(desiredYaw - userAvatarState.fpYaw);
          const easeAlpha = 1 - Math.exp(-11.5 * dt);
          userAvatarState.fpYaw += yawDiff * easeAlpha;
          userAvatarState.fpPitch += (desiredPitch - userAvatarState.fpPitch) * easeAlpha;
        }
      }

      const cosPitch = Math.cos(userAvatarState.fpPitch);
      const lookX = Math.sin(userAvatarState.fpYaw) * cosPitch;
      const lookY = Math.sin(userAvatarState.fpPitch);
      const lookZ = Math.cos(userAvatarState.fpYaw) * cosPitch;

      _fpGoalPos.set(userAvatarState.x, eyeY, userAvatarState.z);
      _fpGoalTarget.set(
        userAvatarState.x + lookX * 2.5,
        eyeY + lookY * 2.5,
        userAvatarState.z + lookZ * 2.5,
      );

      // Smooth damped 0.42s glide into eye-level First-Person POV (eliminates abrupt 1-frame snap!)
      if (fpEntryElapsedRef.current < 0.42) {
        fpEntryElapsedRef.current = Math.min(0.42, fpEntryElapsedRef.current + dt);
        const u = fpEntryElapsedRef.current / 0.42;
        const ease = 1 - Math.pow(1 - u, 3);
        camera.position.lerpVectors(_fpStartPos, _fpGoalPos, ease);
        controls.target.lerpVectors(_fpStartTarget, _fpGoalTarget, ease);
      } else {
        camera.position.copy(_fpGoalPos);
        controls.target.copy(_fpGoalTarget);
      }
      camera.lookAt(controls.target);
      _posVel.set(0, 0, 0);
      _targetVel.set(0, 0, 0);

      if (camera instanceof THREE.PerspectiveCamera) {
        const fpFov = THREE.MathUtils.clamp(baseFov + 8, 50, 62);
        const nextFov = stepDampedSpring1D(fovSpringRef.current, fpFov, 20, 1.0, dt);
        if (Math.abs(camera.fov - nextFov) > 0.005) {
          camera.fov = nextFov;
          camera.updateProjectionMatrix();
        }
      }
      return;
    }

    if (isEditMode || cameraFocus === 'free' || joystickMoving || multiTouchLocked) {
      // Full manual free-roam / orbit control while in Free mode, Edit Mode, Joystick, or 2-finger pan;
      // preserve full 3D target (X, Y, Z) elevation without resetting targetY back to Mi's height.
      shouldDriveCamera = false;
      _freeTarget.copy(controls.target);
    } else if (cameraFocus === 'avatar' && avatarActive && !drawMode) {
      // Third-person Avatar follow:
      // - Initial entry (~850ms) glides smoothly behind the avatar unless user immediately orbits.
      // - During normal play, carries BOTH camera.position & controls.target by avatar (dx, dz) so
      //   1-finger orbit works smoothly at ANY angle around your avatar while walking!
      if (isUserInteracting.current) {
        avatarEntrySpringUntilRef.current = 0;
      }
      if (nowPerf < avatarEntrySpringUntilRef.current && !isUserInteracting.current) {
        shouldDriveCamera = true;
        _avatarPosTuple[0] = userAvatarState.x;
        _avatarPosTuple[1] = userAvatarState.y;
        _avatarPosTuple[2] = userAvatarState.z;
        targetFov = computeAvatarThirdPersonFrame(
          _avatarPosTuple,
          userAvatarState.heading,
          isPortrait,
          baseFov,
          _desiredPos,
          _desiredTarget,
        );
        // Wide over-the-shoulder lateral offset so spawning My Avatar frames both you and Yumi
        // cleanly side-by-side without your avatar's head occluding Yumi!
        const shoulderRightX = Math.cos(userAvatarState.heading);
        const shoulderRightZ = -Math.sin(userAvatarState.heading);
        const shoulderShift = isPortrait ? 1.55 : 1.95;
        _desiredPos.x += shoulderRightX * shoulderShift;
        _desiredPos.z += shoulderRightZ * shoulderShift;
        _desiredTarget.x = (userAvatarState.x + worldStore.anim.position[0]) * 0.5;
        _desiredTarget.z = (userAvatarState.z + worldStore.anim.position[2]) * 0.5;
      } else {
        shouldDriveCamera = false;
        // Carry camera + target smoothly with avatar movement
        if (Math.abs(avatarDx) > 1e-6 || Math.abs(avatarDz) > 1e-6) {
          camera.position.x += avatarDx;
          camera.position.z += avatarDz;
          controls.target.x += avatarDx;
          controls.target.z += avatarDz;
        }
        // Gently keep orbit target critically-damped on the avatar's upper torso with
        // subtle movement look-ahead (±0.38m) so walking feels silky without fighting 1-finger orbit
        const la = avatarLookAheadRef.current;
        const desiredLaX = THREE.MathUtils.clamp(userAvatarState.vx * 0.13, -0.38, 0.38);
        const desiredLaZ = THREE.MathUtils.clamp(userAvatarState.vz * 0.13, -0.38, 0.38);
        la.x = dampSpring(la.x, desiredLaX, la.vx, 0.24, dt);
        la.z = dampSpring(la.z, desiredLaZ, la.vz, 0.24, dt);

        const targetAimX = userAvatarState.x + la.x;
        const targetAimY =
          userAvatarState.y + 1.04 + CAMERA_UI_SAFE_Y_OFFSET * 0.7 + extraVertOffset;
        const targetAimZ = userAvatarState.z + la.z;
        const tv = avatarTargetVelRef.current;
        controls.target.x = dampSpring(controls.target.x, targetAimX, tv.vx, 0.14, dt);
        controls.target.y = dampSpring(controls.target.y, targetAimY, tv.vy, 0.16, dt);
        controls.target.z = dampSpring(controls.target.z, targetAimZ, tv.vz, 0.14, dt);
        targetFov = baseFov;
      }
    } else if (drawMode) {
      shouldDriveCamera = true;
      if (activeCanvas === 'floor') {
        const patch = groundPatchPoolStore.getActivePatch();
        _desiredTarget.set(patch.x, 0.08, patch.z);
        _desiredPos.set(patch.x, isPortrait ? 4.35 : 3.55, patch.z + 0.65);
        targetFov = baseFov;
      } else if (carouselLiveRef.enabled) {
        const [ex, ey, ez] = CAROUSEL_ANCHORS.easel;
        const rotY = 0.62;
        const sinR = Math.sin(rotY);
        const cosR = Math.cos(rotY);
        _desiredTarget.set(ex + sinR * 0.14, ey + 1.32, ez + cosR * 0.14);
        const dist = isPortrait ? 3.1 : 2.55;
        _desiredPos.set(ex + sinR * (dist + 0.14), ey + 1.44, ez + cosR * (dist + 0.14));
        targetFov = 42;
      } else {
        const eTr = worldEditStore.getBuiltInTransform('easel');
        const sinR = Math.sin(eTr.rotY);
        const cosR = Math.cos(eTr.rotY);
        const s = eTr.scale || 1;
        _desiredTarget.set(
          eTr.x + sinR * 0.14 * s,
          eTr.y + (1.56 + CAMERA_UI_SAFE_Y_OFFSET * 0.4) * s,
          eTr.z + cosR * 0.14 * s,
        );
        const dist = (isPortrait ? 3.55 : 2.95) * s;
        _desiredPos.set(
          eTr.x + sinR * (dist + 0.14 * s),
          eTr.y + 1.72 * s,
          eTr.z + cosR * (dist + 0.14 * s),
        );
        targetFov = 42;
      }
    } else if (cameraFocus === 'floor') {
      shouldDriveCamera = !isUserInteracting.current && nowPerfSec >= userOverrideUntil.current;
      const patch = groundPatchPoolStore.getActivePatch();
      _desiredTarget.set(patch.x, 0.12 + CAMERA_UI_SAFE_Y_OFFSET, patch.z);
      _desiredPos.set(patch.x, isPortrait ? 4.8 : 4.0, patch.z + 1.85);
      targetFov = baseFov;
    } else if (cameraFocus === 'easel') {
      shouldDriveCamera = !isUserInteracting.current && nowPerfSec >= userOverrideUntil.current;
      if (carouselLiveRef.enabled) {
        const [ex, ey, ez] = CAROUSEL_ANCHORS.easel;
        const rotY = 0.62;
        const sinR = Math.sin(rotY);
        const cosR = Math.cos(rotY);
        _desiredTarget.set(
          ex + sinR * 0.14,
          ey + 1.32 + CAMERA_UI_SAFE_Y_OFFSET * 0.5,
          ez + cosR * 0.14,
        );
        const dist = isPortrait ? 3.25 : 2.75;
        _desiredPos.set(ex + sinR * (dist + 0.14), ey + 1.48, ez + cosR * (dist + 0.14));
      } else {
        const eTr = worldEditStore.getBuiltInTransform('easel');
        const sinR = Math.sin(eTr.rotY);
        const cosR = Math.cos(eTr.rotY);
        const s = eTr.scale || 1;
        _desiredTarget.set(
          eTr.x + sinR * 0.14 * s,
          eTr.y + (1.52 + CAMERA_UI_SAFE_Y_OFFSET * 0.6) * s,
          eTr.z + cosR * 0.14 * s,
        );
        const dist = (isPortrait ? 3.65 : 3.05) * s;
        _desiredPos.set(
          eTr.x + sinR * (dist + 0.14 * s),
          eTr.y + 1.7 * s,
          eTr.z + cosR * (dist + 0.14 * s),
        );
      }
      targetFov = 40;
    } else if (!isUserInteracting.current && nowPerfSec >= userOverrideUntil.current) {
      shouldDriveCamera = true;

      if (cameraFocus === 'mi') {
        computeMiPortraitFrame(
          anim.position,
          anim.facingAngle,
          nowSec,
          isPortrait,
          _desiredPos,
          _desiredTarget,
        );
        targetFov = portraitFov;
      } else if (cameraFocus === 'focus') {
        const rawTarget = anim.focusTarget ?? FOCUS_LANDMARK_SPECS.carousel;
        const cached = getCachedPropBounds(rawTarget.id);
        _focusTargetScratch.id = rawTarget.id;
        _focusTargetScratch.label = rawTarget.label;
        _focusTargetScratch.inspected = rawTarget.inspected;
        if (cached) {
          _focusTargetScratch.position[0] = cached.groundCenter[0];
          _focusTargetScratch.position[1] = cached.groundCenter[1];
          _focusTargetScratch.position[2] = cached.groundCenter[2];
          _focusTargetScratch.lookHeight = cached.lookHeight;
          _focusTargetScratch.footprintRadius = cached.footprintRadius;
        } else {
          _focusTargetScratch.position[0] = rawTarget.position[0];
          _focusTargetScratch.position[1] = rawTarget.position[1];
          _focusTargetScratch.position[2] = rawTarget.position[2];
          _focusTargetScratch.lookHeight = rawTarget.lookHeight;
          _focusTargetScratch.footprintRadius = rawTarget.footprintRadius;
        }
        targetFov = computePropFocusFrame(
          _focusTargetScratch,
          isPortrait,
          _desiredPos,
          _desiredTarget,
        );
      } else if (cameraFocus === 'together' && avatarActive) {
        _avatarPosTuple[0] = userAvatarState.x;
        _avatarPosTuple[1] = userAvatarState.y;
        _avatarPosTuple[2] = userAvatarState.z;
        targetFov = computeTogetherFrame(
          _avatarPosTuple,
          anim.position,
          baseFov,
          isPortrait,
          _desiredPos,
          _desiredTarget,
        );
        // Subtle smoothed movement look-ahead when strolling alongside Mi
        const la = avatarLookAheadRef.current;
        const desiredLaX = THREE.MathUtils.clamp((userAvatarState.vx + anim.velocity[0]) * 0.07, -0.28, 0.28);
        const desiredLaZ = THREE.MathUtils.clamp((userAvatarState.vz + anim.velocity[1]) * 0.07, -0.28, 0.28);
        la.x = dampSpring(la.x, desiredLaX, la.vx, 0.28, dt);
        la.z = dampSpring(la.z, desiredLaZ, la.vz, 0.28, dt);
        _desiredTarget.x += la.x;
        _desiredTarget.z += la.z;
      } else if (cameraFocus === 'wide') {
        targetFov = computeWideClearingFrame(
          isPortrait,
          baseFov,
          _desiredPos,
          _desiredTarget,
          clearingRadius,
        );
      } else if (carouselLiveRef.enabled) {
        // Faithful Project Carousel elevated 3/4 orbital framing:
        // Calm, intimate framing that keeps Yumi centered with the Ep 12 props & bold black disc rim behind her.
        const [mx, my, mz] = anim.position;
        const dist = isPortrait ? 8.35 : 6.65;
        const elevY = isPortrait ? 2.85 : 2.52;
        const az = 0.12;
        _desiredTarget.set(mx * 0.72, my + (isPortrait ? 0.96 : 0.92), mz * 0.72 - 0.2);
        _desiredPos.set(
          _desiredTarget.x + Math.sin(az) * dist,
          elevY,
          _desiredTarget.z + Math.cos(az) * dist,
        );
        targetFov = isPortrait ? 48 : 44;
      } else {
        // `auto` Smart Director: two-shot when Mi walks to / inspects a prop or user focused a prop,
        // warm medium shot when Mi is idle or talking to the user.
        const st = worldStore.getState();
        const isConversing = anim.isTypingSpeech || st.isThinking;
        let activeTarget: readonly [number, number, number] | null = null;
        let targetLookHeight = 0.65;

        const focusAgeMs = nowPerf - anim.focusUpdatedAt;
        if (anim.focusTarget && (focusAgeMs < 14_000 || anim.isMoving || anim.isWindingCarousel)) {
          const cached = getCachedPropBounds(anim.focusTarget.id);
          if (cached) {
            _activeTargetTuple[0] = cached.groundCenter[0];
            _activeTargetTuple[1] = cached.groundCenter[1];
            _activeTargetTuple[2] = cached.groundCenter[2];
            targetLookHeight = cached.lookHeight;
          } else {
            _activeTargetTuple[0] = anim.focusTarget.position[0];
            _activeTargetTuple[1] = anim.focusTarget.position[1];
            _activeTargetTuple[2] = anim.focusTarget.position[2];
            targetLookHeight = anim.focusTarget.lookHeight;
          }
          activeTarget = _activeTargetTuple;
        } else if (autoCameraTarget) {
          _activeTargetTuple[0] = autoCameraTarget[0];
          _activeTargetTuple[1] = autoCameraTarget[1];
          _activeTargetTuple[2] = autoCameraTarget[2];
          activeTarget = _activeTargetTuple;
          targetLookHeight = 0.65;
        } else if (anim.isMoving) {
          const walkDist = Math.hypot(
            anim.targetPosition[0] - anim.position[0],
            anim.targetPosition[2] - anim.position[2],
          );
          if (walkDist > 0.75) {
            _activeTargetTuple[0] = anim.targetPosition[0];
            _activeTargetTuple[1] = 0;
            _activeTargetTuple[2] = anim.targetPosition[2];
            activeTarget = _activeTargetTuple;
            targetLookHeight = 0.65;
          }
        }

        targetFov = computeAutoTwoShotFrame(
          anim.position,
          activeTarget,
          targetLookHeight,
          baseFov,
          isPortrait,
          isConversing,
          _desiredPos,
          _desiredTarget,
        );
      }
    }

    if (shouldDriveCamera) {
      if (Math.abs(extraVertOffset) > 0.001) {
        _desiredTarget.y += extraVertOffset;
      }

      // Smoothly shift vertical/horizontal framing when mobile keyboard, Avatar HUD, Creator Drawer, or !mail is open
      const stLive = worldStore.getState();
      const ufIn = uiFramingInRef.current;
      ufIn.isPortrait = isPortrait;
      ufIn.zenMode = stLive.zenMode;
      ufIn.drawMode = drawMode;
      ufIn.cameraFocus = cameraFocus;
      ufIn.avatarControlsOpen = avatarActive;
      ufIn.chatFocused = Boolean(anim.chatFocused);
      ufIn.keyboardInsetRatio = keyboardInsetRatioRef.current;
      ufIn.creatorDrawerOpen = carouselLiveRef.enabled && carouselLiveRef.creatorDrawerOpen;
      ufIn.mailCardOpen =
        stLive.mailboxOpen || (carouselLiveRef.enabled && carouselLiveRef.hasActiveMail);
      const ufOut = computeDynamicUiFramingOffsets(ufIn, uiFramingOutRef.current);

      const smoothUiY = stepDampedSpring1D(uiOffsetYSpringRef.current, ufOut.targetYOffset, 28, 1.0, dt);
      const smoothUiRight = stepDampedSpring1D(
        uiOffsetRightSpringRef.current,
        ufOut.targetScreenRightOffset,
        28,
        1.0,
        dt,
      );
      if (Math.abs(smoothUiY) > 0.001) {
        _desiredTarget.y += smoothUiY;
      }
      if (Math.abs(smoothUiRight) > 0.001) {
        camera.updateMatrixWorld();
        _camScreenRight.setFromMatrixColumn(camera.matrixWorld, 0).normalize();
        _desiredTarget.addScaledVector(_camScreenRight, smoothUiRight);
      }

      // Critically-damped second-order springs with smooth ease-out mode-switch responsiveness
      const elapsedSinceSwitch = nowPerfSec - modeSwitchAtSecRef.current;
      const stiffnessBase = computeModeTransitionSpringBoost(
        elapsedSinceSwitch,
        camCfg.springStiffness,
      );
      const dampingRatio = camCfg.springDamping;
      const posStiffness = drawMode ? Math.max(34, stiffnessBase) : cameraFocus === 'mi' ? stiffnessBase * 1.1 : stiffnessBase;
      const targetStiffness = drawMode ? Math.max(40, stiffnessBase * 1.4) : stiffnessBase * 1.35;
      stepDampedSpring3D(camera.position, _posVel, _desiredPos, posStiffness, dampingRatio, dt);
      stepDampedSpring3D(controls.target, _targetVel, _desiredTarget, targetStiffness, dampingRatio, dt);
      clampCameraGroundClearance(camera.position);

      if (camera instanceof THREE.PerspectiveCamera) {
        const nextFov = stepDampedSpring1D(fovSpringRef.current, targetFov, 24, dampingRatio, dt);
        if (Math.abs(camera.fov - nextFov) > 0.005) {
          camera.fov = nextFov;
          camera.updateProjectionMatrix();
        }
      }
    } else {
      // While user orbits manually or edits world, keep spring velocity zeroed so handover is seamless
      _posVel.set(0, 0, 0);
      _targetVel.set(0, 0, 0);
      if (camera instanceof THREE.PerspectiveCamera) {
        const nextFov = stepDampedSpring1D(fovSpringRef.current, baseFov, 18, 1.0, dt);
        if (Math.abs(camera.fov - nextFov) > 0.005) {
          camera.fov = nextFov;
          camera.updateProjectionMatrix();
        }
      }
      const minGroundY =
        cameraFocus === 'free' || isEditMode ? FREE_CAMERA_MIN_GROUND_Y : CAMERA_MIN_GROUND_Y;
      if (camera.position.y < minGroundY) {
        camera.position.y = minGroundY;
      }
    }

    controls.update();
    const postUpdateMinY =
      cameraFocus === 'free' || isEditMode ? FREE_CAMERA_MIN_GROUND_Y : CAMERA_MIN_GROUND_Y;
    if (camera.position.y < postUpdateMinY) {
      camera.position.y = postUpdateMinY;
    }
  });

  return (
    <OrbitControls
      ref={controlsRef}
      enabled={!drawMode && !isDraggingProp}
      enableDamping
      dampingFactor={0.075}
      enablePan={false}
      minDistance={2.2}
      maxDistance={18.5}
      minPolarAngle={0.22}
      maxPolarAngle={Math.PI * 0.475}
      onStart={() => {
        isUserInteracting.current = true;
        worldStore.setUserOrbitingCamera(true);
        worldStore.anim.cameraMovingAt = performance.now();
      }}
      onEnd={() => {
        isUserInteracting.current = false;
        worldStore.setUserOrbitingCamera(false);
        worldStore.anim.cameraMovingAt = performance.now();
        // When Auto-Camera Follow is Off in Auto mode, hold manual orbit until user switches
        // camera mode or taps a prop; otherwise glide back cleanly after 5s.
        const st = worldStore.getState();
        if (!st.settings.autoCameraFollow && st.cameraFocus === 'auto') {
          userOverrideUntil.current = Number.POSITIVE_INFINITY;
        } else {
          userOverrideUntil.current = performance.now() / 1000 + 5.0;
        }
      }}
    />
  );
}

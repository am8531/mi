import { useEffect, useRef } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import { worldStore, useWorldStore } from '../store/worldStore';
import { isSoftwareWebGL } from './StudioMaterials';

const _desiredPos = new THREE.Vector3();
const _desiredTarget = new THREE.Vector3();

/**
 * Responsive, user-respecting OrbitControls camera rig:
 * - Smoothly glides once whenever a camera preset or draw surface is requested.
 * - Immediately yields whenever the user orbits manually or taps elsewhere on the ground
 *   so the camera NEVER stays forcibly locked on the easel or floor board.
 */
export function CameraRig() {
  const controlsRef = useRef<OrbitControlsImpl>(null);
  const drawMode = useWorldStore((s) => s.drawMode);
  const isDraggingProp = useWorldStore((s) => s.isDraggingProp);
  const cameraFocus = useWorldStore((s) => s.cameraFocus);
  const autoCameraTarget = useWorldStore((s) => s.autoCameraTarget);

  const userDraggingRef = useRef(false);
  const manualLockRef = useRef(false);
  const presetGlidingRef = useRef(false);
  const initializedRef = useRef(false);
  const { camera } = useThree();
  const softwareGl = isSoftwareWebGL();

  // Set a calm initial look-at target once on mount with zero drift or sway
  useEffect(() => {
    const controls = controlsRef.current;
    if (!controls || initializedRef.current) return;
    initializedRef.current = true;
    controls.target.set(0, 1.05, 0);
    controls.update();
  }, []);

  // Trigger a clean one-shot glide only when an explicit preset (floor/easel/wide) or drawMode is requested
  useEffect(() => {
    const autoFollow = worldStore.getState().settings.autoCameraFollow;
    if (drawMode || cameraFocus !== 'auto' || autoFollow) {
      manualLockRef.current = false;
      presetGlidingRef.current = true;
    } else {
      presetGlidingRef.current = false;
    }
  }, [cameraFocus, drawMode]);

  // Trigger a gentle glide on autoCameraTarget ONLY when Auto-Camera Follow is explicitly enabled
  useEffect(() => {
    const autoFollow = worldStore.getState().settings.autoCameraFollow;
    if (
      autoFollow &&
      autoCameraTarget &&
      cameraFocus === 'auto' &&
      !userDraggingRef.current
    ) {
      manualLockRef.current = false;
      presetGlidingRef.current = true;
    }
  }, [autoCameraTarget, cameraFocus]);

  useFrame((_, rawDelta) => {
    const controls = controlsRef.current;
    if (!controls) return;

    const dt = Math.min(rawDelta, 0.08);
    const autoFollow = worldStore.getState().settings.autoCameraFollow;

    const shouldGlide =
      !userDraggingRef.current &&
      !manualLockRef.current &&
      (presetGlidingRef.current || (cameraFocus === 'auto' && autoFollow));

    if (shouldGlide) {
      const charPos = worldStore.anim.position;

      if (cameraFocus === 'floor') {
        _desiredTarget.set(0, 0.05, 2.5);
        _desiredPos.set(0, 6.5, 6.7);
      } else if (cameraFocus === 'easel') {
        _desiredTarget.set(-3.85, 1.58, -2.1);
        _desiredPos.set(-1.55, 2.02, 0.72);
      } else if (cameraFocus === 'wide') {
        _desiredTarget.set(0, 0.9, 0.0);
        _desiredPos.set(0, 5.4, 11.4);
      } else {
        // Auto-frame: gently follow Pip or active interaction target with storybook cinematography
        if (autoCameraTarget) {
          _desiredTarget.set(
            autoCameraTarget[0] * 0.65,
            Math.max(0.55, autoCameraTarget[1]),
            autoCameraTarget[2] * 0.65 + 0.25,
          );
          _desiredPos.set(
            autoCameraTarget[0] * 0.42,
            3.45,
            autoCameraTarget[2] * 0.42 + 7.1,
          );
        } else if (worldStore.anim.isSitting && !worldStore.anim.isMoving) {
          // Cozy intimate bench portrait framing Pip dangling her boots under the warm lantern
          _desiredTarget.set(4.15, 1.18, -3.35);
          _desiredPos.set(1.65, 2.08, 0.35);
        } else if (
          worldStore.anim.isDrawing &&
          worldStore.anim.drawingCanvas === 'easel'
        ) {
          // 3/4 studio angle showing both Pip painting and the easel canvas
          _desiredTarget.set(-3.55, 1.48, -1.9);
          _desiredPos.set(-0.95, 2.25, 1.35);
        } else {
          _desiredTarget.set(
            charPos[0] * 0.45,
            1.08,
            charPos[2] * 0.45 + 0.15,
          );
          _desiredPos.set(charPos[0] * 0.34, 3.85, charPos[2] * 0.34 + 8.45);
        }
      }

      const lambda = cameraFocus === 'auto' ? 3.2 : 5.4;
      const alpha = 1 - Math.exp(-lambda * dt);

      controls.target.lerp(_desiredTarget, alpha);
      camera.position.lerp(_desiredPos, alpha);

      // Once a one-shot preset glide arrives close enough, stop forcing camera position
      if (
        cameraFocus !== 'auto' &&
        camera.position.distanceTo(_desiredPos) < 0.06 &&
        controls.target.distanceTo(_desiredTarget) < 0.06
      ) {
        presetGlidingRef.current = false;
      }
    }

    controls.update();
  });

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enabled={!drawMode && !isDraggingProp}
      enableDamping={!softwareGl}
      dampingFactor={0.07}
      enablePan={false}
      minDistance={3.0}
      maxDistance={15.2}
      minPolarAngle={0.22}
      maxPolarAngle={Math.PI / 2 - 0.07}
      onStart={() => {
        userDraggingRef.current = true;
        manualLockRef.current = true;
        presetGlidingRef.current = false;
        worldStore.setUserOrbitingCamera(true);
        // If user manually drags away from easel/floor focus outside draw mode, unlock focus cleanly
        const st = worldStore.getState();
        if (!st.drawMode && (st.cameraFocus === 'easel' || st.cameraFocus === 'floor')) {
          worldStore.setCameraFocus('auto');
          worldStore.setAutoCameraTarget(null);
        }
      }}
      onEnd={() => {
        userDraggingRef.current = false;
        worldStore.setUserOrbitingCamera(false);
      }}
    />
  );
}

import { useEffect, useMemo, useRef, type ReactNode } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import * as THREE from 'three';
import {
  BUILT_IN_PROP_MAP,
  useWorldEditStore,
  worldEditStore,
  type BuiltInGroundPropId,
} from '../store/worldEditStore';
import { worldStore } from '../store/worldStore';
import { registerPropObjectBounds, unregisterPropObjectBounds } from './propBoundsRegistry';
import { shouldTreatPointerAsTap } from './worldEditMath';
import { isButterflyObject, isObjectActuallyVisible } from './raycastVisibility';
import { isMultiTouchNavigationActive } from './cameraNavMath';

const NOOP_RAYCAST = () => {};

// Pre-allocated scratch objects for zero-GC 60 FPS dragging
const _editRaycaster = new THREE.Raycaster();
const _editNdc = new THREE.Vector2();
const _editDragPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
const _editPlaneHit = new THREE.Vector3();

/**
 * Click-through glowing amber ground selection ring + subtle height/axis indicator
 * shown strictly on the selected prop inside Edit Mode.
 */
export function EditSelectionIndicator({
  radius = 0.9,
  locked = false,
  heightY = 0,
}: {
  radius?: number;
  locked?: boolean;
  heightY?: number;
}) {
  const rootRef = useRef<THREE.Group>(null);
  const outerRingRef = useRef<THREE.Mesh>(null);

  const ringGeos = useMemo(() => {
    const inner = new THREE.RingGeometry(radius * 0.86, radius * 0.96, 40);
    const outer = new THREE.RingGeometry(radius * 1.03, radius * 1.09, 40);
    const pole = new THREE.CylinderGeometry(0.014, 0.014, 1, 8);
    const tickX = new THREE.BoxGeometry(0.28, 0.025, 0.025);
    const tickZ = new THREE.BoxGeometry(0.025, 0.025, 0.28);
    return { inner, outer, pole, tickX, tickZ };
  }, [radius]);

  useEffect(() => {
    return () => {
      ringGeos.inner.dispose();
      ringGeos.outer.dispose();
      ringGeos.pole.dispose();
      ringGeos.tickX.dispose();
      ringGeos.tickZ.dispose();
    };
  }, [ringGeos]);

  // Make every single visual helper mesh strictly click-through!
  useEffect(() => {
    if (!rootRef.current) return;
    rootRef.current.traverse((obj) => {
      obj.userData.isVisualHelper = true;
      if ((obj as THREE.Mesh).isMesh) {
        (obj as THREE.Mesh).raycast = NOOP_RAYCAST;
      }
    });
  }, [ringGeos]);

  useFrame(({ clock }) => {
    if (!outerRingRef.current) return;
    const pulse = 1 + Math.sin(clock.elapsedTime * 4.2) * 0.035;
    outerRingRef.current.scale.set(pulse, pulse, 1);
  });

  const accent = locked ? '#b94a3e' : '#e08b1b';
  const accentSoft = locked ? '#d97b70' : '#f4b544';
  const showHeightPole = Math.abs(heightY) > 0.02;

  return (
    <group ref={rootRef} userData={{ isVisualHelper: true }}>
      {/* Ground selection ring stays flush on y = 0.018 relative to ground */}
      <group position={[0, -heightY + 0.018, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <mesh geometry={ringGeos.inner} renderOrder={7}>
          <meshBasicMaterial
            color={accent}
            transparent
            opacity={0.9}
            depthWrite={false}
            toneMapped={false}
            side={THREE.DoubleSide}
          />
        </mesh>
        <mesh ref={outerRingRef} geometry={ringGeos.outer} renderOrder={7}>
          <meshBasicMaterial
            color={accentSoft}
            transparent
            opacity={0.55}
            depthWrite={false}
            toneMapped={false}
            side={THREE.DoubleSide}
          />
        </mesh>
      </group>

      {/* Subtle XZ axis crosshairs at prop base */}
      <mesh
        geometry={ringGeos.tickX}
        position={[radius * 0.55, 0.025, 0]}
        renderOrder={7}
      >
        <meshBasicMaterial
          color="#d96b27"
          transparent
          opacity={0.78}
          depthWrite={false}
          toneMapped={false}
        />
      </mesh>
      <mesh
        geometry={ringGeos.tickZ}
        position={[0, 0.025, radius * 0.55]}
        renderOrder={7}
      >
        <meshBasicMaterial
          color="#3b6cb7"
          transparent
          opacity={0.78}
          depthWrite={false}
          toneMapped={false}
        />
      </mesh>

      {/* Subtle vertical height stem whenever prop is elevated above/below ground */}
      {showHeightPole && (
        <mesh
          geometry={ringGeos.pole}
          position={[0, -heightY * 0.5, 0]}
          scale={[1, Math.max(0.05, Math.abs(heightY)), 1]}
          renderOrder={7}
        >
          <meshBasicMaterial
            color={accent}
            transparent
            opacity={0.72}
            depthWrite={false}
            toneMapped={false}
          />
        </mesh>
      )}
    </group>
  );
}

/**
 * Wraps any built-in ground landmark prop so it supports Edit Mode move, elevate,
 * rotate, scale, lock, hide/restore, and live Box3 bounds sync with zero per-frame allocations.
 */
export function EditableWorldProp({
  id,
  boundsIds,
  ringRadius = 0.92,
  children,
}: {
  id: BuiltInGroundPropId;
  boundsIds?: string[];
  ringRadius?: number;
  children: ReactNode;
}) {
  const editSnap = useWorldEditStore();
  const groupRef = useRef<THREE.Group>(null);
  const def = BUILT_IN_PROP_MAP[id];
  const t = editSnap.builtIn[id] ?? def.defaultTransform;
  const isSelected = editSnap.editMode && editSnap.selectedId === id;

  const deltaRotY = t.rotY - def.defaultTransform.rotY;
  const relScale = def.defaultTransform.scale > 0 ? t.scale / def.defaultTransform.scale : t.scale;

  // Keep cached Box3 bounds & gaze center 100% accurate after every transform or visibility change
  useEffect(() => {
    const ids = boundsIds && boundsIds.length > 0 ? boundsIds : [id];
    if (t.hidden) {
      for (const bid of ids) {
        unregisterPropObjectBounds(bid);
      }
      return;
    }
    const rafId = window.requestAnimationFrame(() => {
      if (!groupRef.current) return;
      groupRef.current.updateWorldMatrix(true, true);
      for (const bid of ids) {
        registerPropObjectBounds(bid, groupRef.current, {
          minRadius: 0.42,
          maxRadius: Math.max(1.2, ringRadius * t.scale * 1.35),
        });
      }
    });
    return () => window.cancelAnimationFrame(rafId);
  }, [id, boundsIds, t.x, t.y, t.z, t.rotY, t.scale, t.hidden, ringRadius]);

  if (t.hidden) return null;

  return (
    <group
      ref={groupRef}
      position={[t.x, t.y, t.z]}
      rotation={[0, deltaRotY, 0]}
      scale={[relScale, relScale, relScale]}
      userData={{ editablePropId: id }}
    >
      <group
        position={[
          -def.defaultTransform.x,
          -def.defaultTransform.y,
          -def.defaultTransform.z,
        ]}
      >
        {children}
      </group>
      {isSelected && (
        <EditSelectionIndicator
          radius={ringRadius / Math.max(0.35, relScale)}
          locked={t.locked}
          heightY={t.y / Math.max(0.35, relScale)}
        />
      )}
    </group>
  );
}

function findEditablePropId(obj: THREE.Object3D | null): string | null {
  let cur: THREE.Object3D | null = obj;
  while (cur) {
    if (cur.userData?.isVisualHelper) return null;
    if (typeof cur.userData?.editablePropId === 'string') {
      return cur.userData.editablePropId;
    }
    cur = cur.parent;
  }
  return null;
}

/**
 * Mounted inside `<Canvas>` to handle clean, accident-proof Edit Mode selection
 * and horizontal-plane dragging with an 8px tap threshold so camera orbiting stays silky smooth.
 * Does ZERO work when Edit Mode is OFF.
 */
export function WorldEditSceneController() {
  const { gl, camera, scene } = useThree();
  const editMode = useWorldEditStore().editMode;

  useEffect(() => {
    if (!editMode) return;
    const dom = gl.domElement;
    if (!dom) return;

    let pointerActive = false;
    let pointerId = -1;
    let startX = 0;
    let startY = 0;
    let downHitId: string | null = null;
    let isDraggingSelected = false;
    let dragOffsetX = 0;
    let dragOffsetZ = 0;

    const raycastEditableId = (clientX: number, clientY: number): string | null => {
      const rect = dom.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      _editNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      _editNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      _editRaycaster.setFromCamera(_editNdc, camera);

      const hits = _editRaycaster.intersectObjects(scene.children, true);
      for (let i = 0; i < hits.length; i++) {
        const obj = hits[i].object;
        if (
          !isObjectActuallyVisible(obj) ||
          obj.type === 'Sprite' ||
          obj.userData?.isVisualHelper ||
          isButterflyObject(obj)
        ) {
          continue;
        }
        // Skip Mi's character rig so tapping props behind/near Mi stays clean
        let inMi = false;
        let p: THREE.Object3D | null = obj;
        while (p) {
          if (p.name === 'mi_character_root') {
            inMi = true;
            break;
          }
          p = p.parent;
        }
        if (inMi) continue;

        const propId = findEditablePropId(obj);
        if (propId) return propId;
      }
      return null;
    };

    const getObjectTransform = (id: string): { x: number; y: number; z: number } | null => {
      if (worldEditStore.isBuiltInId(id)) {
        const t = worldEditStore.getBuiltInTransform(id);
        return { x: t.x, y: t.y, z: t.z };
      }
      const prop = worldStore.getState().props.find((p) => p.id === id);
      if (!prop) return null;
      const meta = worldEditStore.getDynamicMeta(id);
      return { x: prop.position[0], y: meta.y, z: prop.position[2] };
    };

    const onPointerDown = (e: PointerEvent) => {
      if (!worldEditStore.isEditMode()) return;
      if (e.target !== dom) return;
      if (e.pointerType === 'mouse' && e.button !== 0) return;
      if (isMultiTouchNavigationActive()) {
        pointerActive = false;
        if (isDraggingSelected) {
          isDraggingSelected = false;
          worldEditStore.endDrag();
          document.body.style.cursor = 'auto';
        }
        return;
      }

      pointerActive = true;
      pointerId = e.pointerId;
      startX = e.clientX;
      startY = e.clientY;
      isDraggingSelected = false;

      const hitId = raycastEditableId(e.clientX, e.clientY);
      downHitId = hitId;

      const currentSelected = worldEditStore.getSnapshot().selectedId;
      if (hitId && hitId === currentSelected && !worldEditStore.isObjectLocked(hitId)) {
        const curPos = getObjectTransform(hitId);
        if (curPos) {
          _editDragPlane.setComponents(0, 1, 0, -curPos.y);
          if (_editRaycaster.ray.intersectPlane(_editDragPlane, _editPlaneHit)) {
            dragOffsetX = _editPlaneHit.x - curPos.x;
            dragOffsetZ = _editPlaneHit.z - curPos.z;
          } else {
            dragOffsetX = 0;
            dragOffsetZ = 0;
          }
          if (worldEditStore.beginDrag(hitId)) {
            isDraggingSelected = true;
            document.body.style.cursor = 'grabbing';
          }
        }
      }
    };

    const onPointerMove = (e: PointerEvent) => {
      if (!pointerActive || e.pointerId !== pointerId) return;
      if (isMultiTouchNavigationActive()) {
        pointerActive = false;
        if (isDraggingSelected) {
          isDraggingSelected = false;
          worldEditStore.endDrag();
          document.body.style.cursor = 'auto';
        }
        return;
      }
      if (!isDraggingSelected || !downHitId) return;

      const rect = dom.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      _editNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      _editNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      _editRaycaster.setFromCamera(_editNdc, camera);

      if (_editRaycaster.ray.intersectPlane(_editDragPlane, _editPlaneHit)) {
        worldEditStore.dragToXZ(
          downHitId,
          _editPlaneHit.x - dragOffsetX,
          _editPlaneHit.z - dragOffsetZ,
        );
      }
    };

    const onPointerUp = (e: PointerEvent) => {
      if (!pointerActive || e.pointerId !== pointerId) return;
      pointerActive = false;

      if (isDraggingSelected) {
        isDraggingSelected = false;
        worldEditStore.endDrag();
        document.body.style.cursor = 'auto';
        return;
      }

      if (isMultiTouchNavigationActive()) return;

      // Strictly require < 8px movement so releasing a camera orbit swipe NEVER selects/switches props!
      const dx = e.clientX - startX;
      const dy = e.clientY - startY;
      if (shouldTreatPointerAsTap(dx, dy)) {
        worldEditStore.selectObject(downHitId);
      }
    };

    const onPointerCancel = () => {
      pointerActive = false;
      if (isDraggingSelected) {
        isDraggingSelected = false;
        worldEditStore.endDrag();
        document.body.style.cursor = 'auto';
      }
    };

    dom.addEventListener('pointerdown', onPointerDown, true);
    window.addEventListener('pointermove', onPointerMove, { passive: true });
    window.addEventListener('pointerup', onPointerUp, { passive: true });
    window.addEventListener('pointercancel', onPointerCancel, { passive: true });

    return () => {
      dom.removeEventListener('pointerdown', onPointerDown, true);
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', onPointerUp);
      window.removeEventListener('pointercancel', onPointerCancel);
      if (isDraggingSelected) {
        worldEditStore.endDrag();
        document.body.style.cursor = 'auto';
      }
    };
  }, [editMode, gl, camera, scene]);

  return null;
}

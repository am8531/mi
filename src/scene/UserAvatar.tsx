import { useEffect, useMemo, useRef } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import * as THREE from 'three';
import { UserAvatarRig } from '../character/UserAvatarModel';
import {
  activateUserAvatar,
  commitAvatarFacingYaw,
  computeFirstPersonEyeY,
  normalizeAngleDelta,
  standUpUserAvatarIfSitting,
  stepAvatarMovement,
  userAvatarState,
} from '../character/userAvatarState';
import {
  avatarHugState,
  computeFaceTargetYaw,
  emitHugUiSnapshot,
  stepAvatarHugState,
} from '../character/avatarHugController';
import { miConfigRef, useMiTuneConfig } from '../config/miTuneConfig';
import { worldStore } from '../store/worldStore';
import { worldEditStore } from '../store/worldEditStore';
import {
  CAROUSEL_STATIC_COLLIDERS,
  CAROUSEL_WALKABLE_RADIUS,
  carouselLiveRef,
} from '../store/carouselStore';
import { cameraJoystickState, computeCameraXZBasis } from './cameraNavMath';
import { getEffectiveStaticColliders } from '../utils/navigation';
import { soundEngine } from '../audio/soundEngine';
import { miEmotionState } from '../brain/miEmotionState';
import { miBuiltInCortex } from '../brain/miBuiltInCortex';
import { miMindStream } from '../brain/miMindStream';
import { miAutonomousLife } from '../brain/miAutonomousLife';
import { pickHugDialogueBundle } from '../brain/miAvatarDialogueBank';
import {
  computeVelocityTiltAndBank,
  dampSpring,
  footstepPuffBus,
} from '../world/miMeadowPolish';

// Pre-allocated scratch vectors outside useFrame (zero per-frame GC!)
const _camForward = new THREE.Vector3();
const _camForwardXZ = new THREE.Vector3(0, 0, -1);
const _camRightXZ = new THREE.Vector3(1, 0, 0);

/**
 * Playable 3D User Avatar actor ("Walk Alongside Mi").
 * Mounted inside SketchbookWorld; zero render/tick overhead when `avatarEnabled` is false.
 */
export function UserAvatar() {
  const avatarCfg = useMiTuneConfig().avatar;
  const { camera } = useThree();
  const rigRef = useRef<UserAvatarRig | null>(null);
  const footstepDistRef = useRef<number>(0);
  const lastSpawnSeqRef = useRef<number>(0);
  const spawnRingStartedAtRef = useRef<number>(-10);
  const lastHugUiEmitRef = useRef<number>(0);
  const prevHeadingRef = useRef<number>(0);
  const bankRollSpringRef = useRef({ value: 0, vel: { value: 0 } });

  const rig = useMemo(() => new UserAvatarRig(miConfigRef.current.avatar), []);

  useEffect(() => {
    rigRef.current = rig;
    return () => {
      rigRef.current = null;
      rig.dispose();
    };
  }, [rig]);

  // Live-update avatar appearance (coat, hair style, hair color, scarf, scale) without rebuilding meshes
  useEffect(() => {
    rig.setAppearance(avatarCfg);
  }, [
    rig,
    avatarCfg.coatColor,
    avatarCfg.hairStyle,
    avatarCfg.hairColor,
    avatarCfg.scarfEnabled,
    avatarCfg.scarfColor,
    avatarCfg.avatarScale,
  ]);

  // If avatarEnabled is restored from localStorage on page load, spawn cleanly beside Mi once
  useEffect(() => {
    if (avatarCfg.avatarEnabled && !userAvatarState.active) {
      const miPos = worldStore.anim.position;
      const spawnRadius = carouselLiveRef.enabled
        ? CAROUSEL_WALKABLE_RADIUS
        : miConfigRef.current.world.clearingRadius;
      activateUserAvatar(
        miPos[0],
        miPos[2],
        worldStore.anim.facingAngle,
        spawnRadius,
        avatarCfg.avatarScale,
      );
    }
  }, [avatarCfg.avatarEnabled, avatarCfg.avatarScale]);

  useFrame((state, rawDelta) => {
    const activeRig = rigRef.current;
    if (!activeRig) return;

    const cfg = miConfigRef.current.avatar;
    const visible = cfg.avatarEnabled && userAvatarState.active;
    activeRig.root.visible = visible;
    if (!visible) return;

    const dt = Math.min(Math.max(rawDelta, 0.001), 0.05);
    const nowMs = performance.now();
    const isEditMode = worldEditStore.isEditMode();
    const worldSt = worldStore.getState();
    const drawMode = worldSt.drawMode;
    const isFirstPerson = worldSt.cameraFocus === 'first_person' && !isEditMode && !drawMode;

    userAvatarState.firstPerson = isFirstPerson;
    activeRig.setFirstPersonHidden(isFirstPerson);

    // Extract camera XZ basis for exact camera-relative joystick steering
    if (isFirstPerson) {
      const fx = Math.sin(userAvatarState.fpYaw);
      const fz = Math.cos(userAvatarState.fpYaw);
      computeCameraXZBasis(fx, fz, _camForwardXZ, _camRightXZ);
    } else {
      camera.getWorldDirection(_camForward);
      computeCameraXZBasis(_camForward.x, _camForward.z, _camForwardXZ, _camRightXZ);
    }

    const useJoystick = !isEditMode && !drawMode;
    const joyX = useJoystick ? cameraJoystickState.x : 0;
    const joyY = useJoystick ? cameraJoystickState.y : 0;
    const joyMag = Math.hypot(joyX, joyY);

    const miPos = worldStore.anim.position;
    const clearingRadius = carouselLiveRef.enabled
      ? CAROUSEL_WALKABLE_RADIUS
      : miConfigRef.current.world.clearingRadius;
    const moveSpeedScale = miConfigRef.current.camera.joystickMoveSpeed;

    // ─── Step Full 3-Phase Physical Hug Choreography (3P & 1P) ───────────────
    let minMiDistOverride: number | null = null;
    let hugBlendTarget = 0;
    let facingYawOverride: number | null = null;
    let didCommitHugExitFacing = false;

    if (avatarHugState.phase !== 'none') {
      const cortexSnap = miBuiltInCortex.getSnapshot();
      const isNightOrSleepy =
        worldSt.settings.timeOfDay === 'twilight' ||
        worldSt.mood === 'sleepy';
      const hugMood = {
        grudgeScore: miEmotionState.getGrudgeScore(),
        loneliness: cortexSnap.moeWeights.lonely ?? 0.15,
        shyness: cortexSnap.moeWeights.shy ?? 0.25,
        isFirstPerson,
        isNightOrSleepy,
        recentHugCount: avatarHugState.recentHugCount,
      };

      const hugStep = stepAvatarHugState(avatarHugState, {
        nowMs,
        avatarX: userAvatarState.x,
        avatarZ: userAvatarState.z,
        miX: miPos[0],
        miZ: miPos[2],
        isFirstPerson,
        joystickMagnitude: joyMag,
        mood: hugMood,
      });

      minMiDistOverride = hugStep.collisionDistOverride;
      hugBlendTarget = hugStep.embraceBlend;
      facingYawOverride = !isFirstPerson ? hugStep.avatarFacingYawOverride : null;

      if (hugStep.cancelledByJoystick) {
        userAvatarState.activeGesture = 'none';
        userAvatarState.walkTarget = null;
        worldStore.anim.isMoving = false;
        emitHugUiSnapshot(nowMs);
      } else if (hugStep.phase !== 'none') {
        // Ensure both characters are standing cleanly for the embrace
        standUpUserAvatarIfSitting();
        if (worldStore.anim.isSitting || worldStore.anim.isSittingOnGround) {
          worldStore.anim.isSitting = false;
          worldStore.anim.isSittingOnGround = false;
          worldStore.anim.soloActionPose = 'none';
        }
        if (miAutonomousLife.isRunning()) {
          miAutonomousLife.yieldToUser('hug');
        }

        if (hugStep.avatarMoveTarget) {
          userAvatarState.walkTarget = {
            x: hugStep.avatarMoveTarget[0],
            z: hugStep.avatarMoveTarget[1],
          };
        } else {
          userAvatarState.walkTarget = null;
        }

        if (hugStep.miMoveTarget) {
          worldStore.anim.targetPosition = [hugStep.miMoveTarget[0], 0, hugStep.miMoveTarget[1]];
          worldStore.anim.isMoving = true;
        } else if (hugStep.phase === 'embrace' || hugStep.phase === 'embrace_resist' || hugStep.phase === 'release') {
          worldStore.anim.isMoving = false;
          worldStore.anim.targetPosition = [miPos[0], miPos[1], miPos[2]];
        }

        // Keep avatar & Mi turned cleanly face-to-face during embrace AND post-hug step-back release
        if (hugStep.phase === 'embrace_resist' || hugStep.phase === 'embrace') {
          userAvatarState.activeGesture = 'hug';
        } else if (hugStep.phase === 'release') {
          userAvatarState.activeGesture = 'none';
        }
        if (hugStep.miFacingYawOverride !== null) {
          worldStore.anim.facingAngle +=
            normalizeAngleDelta(hugStep.miFacingYawOverride - worldStore.anim.facingAngle) *
            (1 - Math.exp(-12 * dt));
        }

        // Fire hug dialogue + neural cortex comfort reward + Hopfield memory ONCE
        if (hugStep.fireHugReactionNow) {
          const bundle = pickHugDialogueBundle({
            grudgeScore: avatarHugState.grudgeAtStart,
            loneliness: hugMood.loneliness,
            shyness: hugMood.shyness,
            isFirstPerson,
            isNightOrSleepy,
            recentHugCount: avatarHugState.recentHugCount,
          });
          worldStore.typeSpeech(
            bundle.text,
            bundle.mood === 'curious' ? 'curious' : bundle.mood === 'sleepy' ? 'sleepy' : 'happy',
            {
              autoHideMs: 4800,
              priority: 'user',
              expressionHint: bundle.expression,
              skipQueueCheck: true,
            },
          );
          miMindStream.pushThought(
            'FEEL',
            avatarHugState.isGrudgeResist
              ? 'Hugged while sulky — softening reluctantly'
              : 'Shared a warm hug in the meadow',
          );
          miBuiltInCortex.processEvent({
            text: carouselLiveRef.enabled
              ? 'shared a warm hug on the disc together close affectionate comfort'
              : 'shared a warm hug in the meadow together close affectionate comfort',
            eventLabel: 'avatar_hug',
            drives: {
              affection: 0.92,
              curiosity: 0.35,
              energy: isNightOrSleepy ? 0.35 : 0.65,
            },
            storeInHopfield: true,
            hopfieldMeta: {
              topic: carouselLiveRef.enabled ? 'disc hug' : 'meadow hug',
              emotionTag: avatarHugState.isGrudgeResist ? 'tsundere_soften' : 'warm_affection',
              landmark: carouselLiveRef.enabled ? 'disc' : 'meadow',
              snippet: carouselLiveRef.enabled
                ? 'shared a warm hug together'
                : 'shared a warm hug in the meadow',
              rewardValence: 0.9,
            },
            emitUi: true,
          });
        }

        // Fire ONE-SHOT event-only heart burst + warm chime (zero looping hearts!)
        if (hugStep.fireHeartBurstNow) {
          worldStore.triggerHeartBurst();
          soundEngine.playSoftChime(588);
        }

        // Soften grudge by 0.45 after 1.0s tsundere resistance
        if (hugStep.fireGrudgeSoftenNow) {
          miEmotionState.recordHug({
            grudgeSoftened: true,
            isShyOrFirstPerson: true,
            nowMs,
          });
        }

        // Enter calm decaying afterglow when embrace releases
        if (hugStep.fireAfterglowNow) {
          if (!avatarHugState.grudgeSoftened) {
            miEmotionState.recordHug({
              grudgeSoftened: false,
              isShyOrFirstPerson: hugMood.shyness >= 0.55 || isFirstPerson,
              nowMs,
            });
          }
          worldStore.triggerTimedReaction(
            hugStep.afterglowExpression,
            3200,
            'none',
            'hands_rest',
          );
        }

        if (hugStep.phase !== hugStep.previousPhase) {
          emitHugUiSnapshot(nowMs);
        }
      } else {
        // Hug finished cleanly: commit final face-Mi yaw to persisted avatar state & Mi facing
        const finalAvatarYaw =
          hugStep.avatarFacingYawOverride ??
          computeFaceTargetYaw(
            userAvatarState.x,
            userAvatarState.z,
            miPos[0],
            miPos[2],
            userAvatarState.heading,
          );
        const finalMiYaw =
          hugStep.miFacingYawOverride ??
          computeFaceTargetYaw(
            miPos[0],
            miPos[2],
            userAvatarState.x,
            userAvatarState.z,
            worldStore.anim.facingAngle,
          );
        if (hugStep.commitFacingOnExit) {
          commitAvatarFacingYaw(userAvatarState, finalAvatarYaw, true);
          worldStore.anim.facingAngle = finalMiYaw;
          worldStore.anim.isMoving = false;
          worldStore.anim.targetPosition = [miPos[0], miPos[1], miPos[2]];
          didCommitHugExitFacing = true;
          facingYawOverride = !isFirstPerson ? finalAvatarYaw : null;
        } else {
          userAvatarState.activeGesture = 'none';
          userAvatarState.walkTarget = null;
        }
        emitHugUiSnapshot(nowMs);
      }
    } else if (nowMs - lastHugUiEmitRef.current > 350 && avatarHugState.cooldownUntil > nowMs - 600) {
      // Refresh cooldown display gently until cooldown reaches 0
      lastHugUiEmitRef.current = nowMs;
      emitHugUiSnapshot(nowMs);
    }

    // Smooth hug embrace blend on UserAvatar rig
    userAvatarState.hugBlend += (hugBlendTarget - userAvatarState.hugBlend) * (1 - Math.exp(-10 * dt));

    const step = stepAvatarMovement(userAvatarState, {
      joyX,
      joyY,
      camForwardX: _camForwardXZ.x,
      camForwardZ: _camForwardXZ.z,
      camRightX: _camRightXZ.x,
      camRightZ: _camRightXZ.z,
      dt,
      clearingRadius,
      miX: miPos[0],
      miZ: miPos[2],
      colliders: carouselLiveRef.enabled
        ? CAROUSEL_STATIC_COLLIDERS
        : getEffectiveStaticColliders(),
      moveSpeedScale,
      avatarScale: cfg.avatarScale,
      nowMs,
      minMiDistOverride,
      facingYawOverride,
    });
    if (didCommitHugExitFacing && !isFirstPerson && facingYawOverride !== null) {
      userAvatarState.heading = facingYawOverride;
    }

    // Smooth First-Person eye height (standing vs bench vs grass/picnic) + subtle optional walk head-bob
    if (userAvatarState.speed > 0.15 && userAvatarState.posture !== 'sit') {
      const walkFactor = Math.min(1, userAvatarState.speed / 3.0);
      userAvatarState.fpBobPhase += dt * (7.2 + walkFactor * 3.0);
    }
    const targetEyeY = computeFirstPersonEyeY(
      userAvatarState.posture,
      userAvatarState.sitSurface,
      cfg.avatarScale,
      userAvatarState.fpBobPhase,
      userAvatarState.speed,
      cfg.firstPersonHeadBob,
    );
    const eyeAlpha = 1 - Math.exp(-11.5 * dt);
    userAvatarState.fpEyeY += (targetEyeY - userAvatarState.fpEyeY) * eyeAlpha;
    if (isFirstPerson) {
      userAvatarState.headPos[0] = userAvatarState.x;
      userAvatarState.headPos[1] = userAvatarState.fpEyeY;
      userAvatarState.headPos[2] = userAvatarState.z;
    }

    // Sync world transform directly (zero React re-renders!)
    activeRig.root.position.set(userAvatarState.x, userAvatarState.y, userAvatarState.z);
    activeRig.root.rotation.y = userAvatarState.heading;

    // Soft footstep audio ticks + pooled pastel dust puffs synced to walk distance
    if (step.moving) {
      footstepDistRef.current += Math.hypot(step.dx, step.dz);
      if (footstepDistRef.current >= 0.72) {
        footstepDistRef.current = 0;
        soundEngine.playFootstep();
        if (userAvatarState.speed > 0.65) {
          footstepPuffBus.emit(
            userAvatarState.x,
            userAvatarState.z,
            userAvatarState.vx,
            userAvatarState.vz,
            0.95,
          );
        }
      }
    } else {
      footstepDistRef.current = 0.25;
    }

    // Physical co-play: walking into the bouncy ball kicks it forward in the avatar's facing direction!
    const ballPos = worldStore.anim.ballWorldPos;
    if (ballPos && nowMs - userAvatarState.lastBallKickAt > 780 && avatarHugState.phase === 'none') {
      const bdx = ballPos[0] - userAvatarState.x;
      const bdz = ballPos[2] - userAvatarState.z;
      const bDistSq = bdx * bdx + bdz * bdz;
      if (bDistSq < 0.64 * 0.64) {
        let dirX = Math.sin(userAvatarState.heading);
        let dirZ = Math.cos(userAvatarState.heading);
        if (step.moving) {
          const sl = Math.hypot(step.dx, step.dz);
          if (sl > 1e-4) {
            dirX = step.dx / sl;
            dirZ = step.dz / sl;
          }
        }
        worldStore.kickBall(dirX, dirZ, 5.8 + Math.min(2.2, userAvatarState.speed * 0.7));
        footstepPuffBus.emit(ballPos[0], ballPos[2], dirX * 2.4, dirZ * 2.4, 1.45);
        soundEngine.playPaperPop();
        userAvatarState.lastBallKickAt = nowMs;
        userAvatarState.lastBallKickSeq += 1;
      }
    }

    // Velocity-driven subtle forward lean & turn banking (±4° max)
    const dHeading = normalizeAngleDelta(userAvatarState.heading - prevHeadingRef.current);
    prevHeadingRef.current = userAvatarState.heading;
    const motionTilt = computeVelocityTiltAndBank(
      userAvatarState.speed,
      3.25 * Math.max(0.45, moveSpeedScale),
      dHeading / Math.max(dt, 0.001),
    );
    bankRollSpringRef.current.value = dampSpring(
      bankRollSpringRef.current.value,
      motionTilt.bankRollRad,
      bankRollSpringRef.current.vel,
      0.14,
      dt,
    );

    // Track spawn ink ring animation
    if (userAvatarState.spawnRingSeq !== lastSpawnSeqRef.current) {
      lastSpawnSeqRef.current = userAvatarState.spawnRingSeq;
      spawnRingStartedAtRef.current = state.clock.elapsedTime;
    }
    const spawnRingAge = (state.clock.elapsedTime - spawnRingStartedAtRef.current) / 0.85;

    const waveRemaining = Math.max(0, userAvatarState.waveUntil - nowMs);
    const waveProgress = waveRemaining > 0 ? 1 - Math.min(1, waveRemaining / 1850) : 0;

    let gestureProgress = 0;
    if (
      userAvatarState.activeGesture !== 'none' &&
      userAvatarState.activeGesture !== 'hug' &&
      userAvatarState.gestureUntil > userAvatarState.gestureStartedAt
    ) {
      const dur = userAvatarState.gestureUntil - userAvatarState.gestureStartedAt;
      gestureProgress = Math.max(0, Math.min(1, (nowMs - userAvatarState.gestureStartedAt) / dur));
    }

    activeRig.update({
      dt,
      elapsed: state.clock.elapsedTime,
      speed: userAvatarState.speed,
      posture: userAvatarState.posture,
      sitSurface: userAvatarState.sitSurface,
      waveProgress,
      spawnRingAge,
      activeGesture: userAvatarState.activeGesture,
      gestureProgress,
      hugBlend: userAvatarState.hugBlend,
      forwardLeanRad: motionTilt.forwardLeanRad * 0.65,
      bankRollRad: bankRollSpringRef.current.value,
    });
  });

  if (!avatarCfg.avatarEnabled) return null;
  return <primitive object={rig.root} />;
}

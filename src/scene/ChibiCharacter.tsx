import { useEffect, useMemo, useRef } from 'react';
import { ThreeEvent, useFrame, useThree } from '@react-three/fiber';
import * as THREE from 'three';
import type { WalkSpeedOption } from '../types';
import type { MiEmotionId } from '../brain/miEmotions';
import { MiCharacterRig } from '../components/MiCharacterModel';
import { worldStore, useWorldStore } from '../store/worldStore';
import { carouselLiveRef } from '../store/carouselStore';
import { userAvatarState } from '../character/userAvatarState';
import { avatarHugState } from '../character/avatarHugController';
import { miAgencyEngine } from '../brain/miAgencyEngine';
import {
  computeUserAvatarPresenceSnapshot,
  publishUserAvatarPresence,
  type ActiveUserGesture,
  type SharedPropKind,
} from '../character/userAvatarPresence';
import { miBuiltInCortex } from '../brain/miBuiltInCortex';
import { worldEditStore, useWorldEditStore } from '../store/worldEditStore';
import { miConfigRef } from '../config/miTuneConfig';
import { LANDMARKS, clampToIsland, computeAvoidanceStep } from '../utils/navigation';
import { soundEngine } from '../audio/soundEngine';
import { miBrainRuntime } from '../brain/miBrainRuntime';
import { miCortexRuntime } from '../brain/miCortexRuntime';
import { miEmotionState, type EffectiveEmotionResolution } from '../brain/miEmotionState';
import { mapPresetToEmotionPair } from '../brain/emotionSync';
import { miWorldModel } from '../brain/miWorldModel';
import { onnxSenses } from '../brain/onnxSenses';
import {
  computeAdaptiveLiveEyesDelayMs,
  computeLuma16x16DiffRatio,
  LIVE_EYES_ACTIVITY_WINDOW_MS,
  miNativeSenses,
  shouldSkipStaticLiveEyesFrame,
} from '../brain/miNativeSenses';
import {
  FIRST_PERSON_CAPTURE_SIZE,
  flipRgbaRowsVertically,
  miFirstPersonVision,
  projectBoxToCanvas224,
  type ProjectedWorldBox,
} from '../brain/miFirstPersonVision';
import {
  getCharmHeartBoilFrames,
  getMoodSparkTexture,
  getMusicNoteTexture,
  getStormCloudBoilFrames,
} from './StudioMaterials';
import { miAutonomousLife } from '../brain/miAutonomousLife';
import {
  advanceGazeQueue,
  buildFloorScanSequence,
  buildWorldSurveySequence,
  createIdleFidgetSchedulerState,
  evaluatePostDrawingVulnerability,
  sampleAperiodicWave,
  sampleMicroShift,
  stepIdleFidgetScheduler,
  type GazeWaypoint,
  type IdleFidgetInput,
  type IdleFidgetOutput,
  type PostDrawingVulnerabilityInput,
  type PostDrawingVulnerabilityOutput,
} from '../utils/organicMotion';
import {
  computeNightFactor,
  computeSpeakOpenPulse,
  createEmotionTransitionState,
  createThinkingTellState,
  getRigZoneHoverLabel,
  mapHairColorToHex,
  mapRigZoneToTouchZone,
  resolveRigFaceChannels,
  selectBestRigHitbox,
  stepEmotionTransition,
  stepThinkingTell,
  type MiRigHitboxZone,
  type ThinkingTellOutput,
} from './miRigBridge';
import {
  resolveExpressionPriority,
  type ExpressionPriorityInput,
  type ExpressionPriorityResult,
} from './miExpressionPriority';
import {
  MiExpressionRigEngine,
  type ExpressionRigUpdateInput,
  type MiExpressionPresetId,
  type MiHandPoseId,
} from '../character/miExpressionRig';
import {
  BODY_YAW_SPRING_DAMPING,
  BODY_YAW_SPRING_STIFFNESS,
  HEAD_PITCH_MAX_RAD as YUMI_HEAD_PITCH_MAX_RAD,
  HEAD_YAW_MAX_RAD as YUMI_HEAD_YAW_MAX_RAD,
  clampOrbHandPosition,
  computeMoodMotionPhysics,
  createBallRecoilState,
  createGazeHysteresisState,
  createListeningBodyState,
  createPoutTurnAwayState,
  createSnowflakeCatchState,
  createSpring1D,
  createStartleFlinchState,
  createWalkMotionPolishState,
  samplePoutTurnAway,
  stepAngleSpring,
  stepBallProximityRecoil,
  stepGazeHysteresis,
  stepListeningBodyLanguage,
  stepSnowflakeCatchGesture,
  stepStartleFlinch,
  stepWalkMotionPolish,
  triggerPoutTurnAway,
  triggerStartleFlinch,
  type BallRecoilOutput,
  type ListeningBodyOutput,
  type MoodMotionPhysics,
  type MoodMotionPhysicsInput,
  type SnowflakeCatchOutput,
  type StartleFlinchOutput,
  type WalkMotionPolishInput,
  type WalkMotionPolishOutput,
} from './yumiSpringRig';
import {
  HEAD_PITCH_MAX_RAD,
  HEAD_PITCH_MIN_RAD,
  HEAD_YAW_CLAMP_RAD,
  computeLocalHeadLookAngles,
  createBlinkCadenceState,
  createEyesFirstGazeState,
  createGazeContinuityState,
  createShyGazeAversionState,
  stepBlinkCadence,
  stepEyesFirstGaze,
  stepGazeContinuity,
  stepShyGazeAversion,
  type BlinkCadenceInput,
  type BlinkCadenceOutput,
  type EyesFirstGazeOutput,
  type GazeContinuityInput,
  type GazeContinuityOutput,
  type LocalHeadLookResult,
  type ShyGazeAversionInput,
  type ShyGazeAversionOutput,
} from './gazeAndFocusMath';
import { getCachedPropBounds } from './propBoundsRegistry';
import {
  createMiTouchMachineState,
  onMiPointerDown,
  onMiPointerMove,
  onMiPointerUpOrCancel,
  type MiTouchMoveOutcome,
} from './miTouchGesture';
import { isMultiTouchNavigationActive } from './cameraNavMath';
import {
  computeVelocityTiltAndBank,
  dampSpring,
  footstepPuffBus,
} from '../world/miMeadowPolish';

const _vecA = new THREE.Vector3();
const _gazeWorldTuple: [number, number, number] = [0, 0, 0];
const _walkLookTuple: [number, number, number] = [0, 0.72, 0];
const _mailLookTuple: [number, number, number] = [0, 0.56, 0];
const _camPosTuple: [number, number, number] = [0, 1.2, 4];
const _peripheralGlanceTuple: [number, number, number] = [0, 0.5, 0];
const _ballPursuitTuple: [number, number, number] = [0, 0.28, 0];
const _easelLookTuple: [number, number, number] = [-3.85, 1.45, -2.1];
const _proj = new THREE.Vector3();
const _miScreenProj = new THREE.Vector3();
const _miScreenProjTop = new THREE.Vector3();
const _touchMoveOut: MiTouchMoveOutcome = {
  phase: 'idle',
  lockOrbit: false,
  emitCaressParticle: false,
  emitCaressSpeech: false,
  leanDir: 1,
};
const _camFwd = new THREE.Vector3();
const _camRight = new THREE.Vector3();
const _upVec = new THREE.Vector3(0, 1, 0);
const _hitboxRaycaster = new THREE.Raycaster();
const _eyeWorldPos = new THREE.Vector3();
const _eyeForward = new THREE.Vector3();
const _cornerWorld = new THREE.Vector3();
const _toCorner = new THREE.Vector3();
const _headWorldPos = new THREE.Vector3();
const _headWorldQuat = new THREE.Quaternion();
const _headWorldForward = new THREE.Vector3();
const _localTarget = new THREE.Vector3();
const _eyeLookTarget = new THREE.Vector3();
const _toFocusFromEye = new THREE.Vector3();
const _localLookOut: LocalHeadLookResult = {
  rawYaw: 0,
  rawPitch: 0,
  targetHeadYaw: 0,
  targetHeadPitch: 0,
  shouldTurnBody: false,
};
const _peripheralLookOut: LocalHeadLookResult = {
  rawYaw: 0,
  rawPitch: 0,
  targetHeadYaw: 0,
  targetHeadPitch: 0,
  shouldTurnBody: false,
};

// Precomputed linear -> sRGB 8-bit LUT so WebGLRenderTarget readback matches viewport brightness
const LINEAR_TO_SRGB_LUT = new Uint8Array(256);
for (let i = 0; i < 256; i++) {
  const lin = i / 255;
  const srgb = lin <= 0.0031308 ? lin * 12.92 : 1.055 * Math.pow(lin, 1 / 2.4) - 0.055;
  LINEAR_TO_SRGB_LUT[i] = Math.max(0, Math.min(255, Math.round(srgb * 255)));
}

function getWorldObjectHalfExtents(id: string, category: string): [number, number, number] {
  if (id === 'gazebo') return [1.1, 0.95, 1.1];
  if (id === 'tree') return [0.9, 1.35, 0.9];
  if (id === 'carousel') return [0.68, 0.65, 0.68];
  if (id === 'easel') return [0.55, 0.72, 0.45];
  if (id === 'bench') return [0.85, 0.48, 0.45];
  if (id === 'lamp') return [0.35, 1.15, 0.35];
  if (id === 'garden') return [0.85, 0.25, 0.7];
  if (id === 'puddle') return [0.75, 0.14, 0.65];
  if (id === 'mailbox') return [0.28, 0.55, 0.28];
  if (category === 'creature') return [0.24, 0.22, 0.24];
  if (category === 'drawing') return [0.65, 0.28, 0.65];
  return [0.32, 0.32, 0.32];
}

const WALK_SPEED_VALUES: Record<WalkSpeedOption, number> = {
  relaxed: 1.65,
  normal: 2.15,
  lively: 2.8,
};

function safeNum(v: number | undefined, fallback: number, lo: number, hi: number): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) return fallback;
  return v < lo ? lo : v > hi ? hi : v;
}

function isVisibleInHierarchy(obj: THREE.Object3D): boolean {
  let cur: THREE.Object3D | null = obj;
  while (cur) {
    if (!cur.visible) return false;
    cur = cur.parent;
  }
  return true;
}

function isMiRigHitboxZone(val: unknown): val is MiRigHitboxZone {
  return (
    val === 'head' ||
    val === 'face' ||
    val === 'beret' ||
    val === 'hands' ||
    val === 'body'
  );
}

export function ChibiCharacter() {
  const mood = useWorldStore((s) => s.mood);
  const drawMode = useWorldStore((s) => s.drawMode);
  const isThinking = useWorldStore((s) => s.isThinking);
  const heartBurstSeq = useWorldStore((s) => s.heartBurstSeq);
  const { camera, gl, scene, size } = useThree();

  // Instantiate MiCharacterRig once and dispose cleanly on unmount
  const miRig = useMemo(() => new MiCharacterRig(), []);

  // Dedicated First-Person Head-Mounted Eye Camera (FOV 72, aspect 1, near 0.08, far 60)
  // Positioned forward of Mi's eyes inside headPivot; rotated Y=Math.PI because Mi's face
  // points along headPivot local +Z while Three.js cameras look down local -Z.
  const miEyeCamera = useMemo(() => {
    const cam = new THREE.PerspectiveCamera(72, 1, 0.08, 60);
    cam.name = 'mi_first_person_eye_camera';
    cam.position.set(0, 0.28, 0.28);
    cam.rotation.set(0, Math.PI, 0);
    return cam;
  }, []);

  const eyeRenderTarget = useMemo(
    () =>
      new THREE.WebGLRenderTarget(FIRST_PERSON_CAPTURE_SIZE, FIRST_PERSON_CAPTURE_SIZE, {
        minFilter: THREE.LinearFilter,
        magFilter: THREE.LinearFilter,
        format: THREE.RGBAFormat,
        type: THREE.UnsignedByteType,
        depthBuffer: true,
        stencilBuffer: false,
      }),
    [],
  );
  const eyeRawPixels = useMemo(
    () => new Uint8Array(FIRST_PERSON_CAPTURE_SIZE * FIRST_PERSON_CAPTURE_SIZE * 4),
    [],
  );
  const lastSocialCortexNudgeRef = useRef<number>(0);
  const eyeFlippedPixels = useMemo(
    () => new Uint8ClampedArray(FIRST_PERSON_CAPTURE_SIZE * FIRST_PERSON_CAPTURE_SIZE * 4),
    [],
  );
  // Pre-allocated scratch buffers for zero-GC adaptive Live Eyes & 16x16 static-frame diff
  const eyeDispatchBuffer = useMemo(
    () => new Uint8ClampedArray(FIRST_PERSON_CAPTURE_SIZE * FIRST_PERSON_CAPTURE_SIZE * 4),
    [],
  );
  const prevLuma256 = useMemo(() => new Uint8Array(256), []);
  const currLuma256 = useMemo(() => new Uint8Array(256), []);
  const hasPrevLumaRef = useRef(false);
  const lastEmbeddedAtMsRef = useRef(0);
  const lastEmbedLatencyMsRef = useRef(0);
  const liveEyesReadyForNextRef = useRef(true);
  const liveEyesCooldownTimerRef = useRef<number | null>(null);

  const lastVisionStreamMsRef = useRef(0);
  const lastAutoClipMsRef = useRef(0);
  const pendingGlanceReasonRef = useRef<string | null>(null);
  const scheduledArrivalGlanceAtRef = useRef(0);
  const wasMovingForVisionRef = useRef(false);
  const lastPropCountRef = useRef(worldStore.getState().props.length);

  useEffect(() => {
    // Contact shadow lies flat on the floor — prevent it from intercepting clicks meant for open floor
    miRig.contactShadow.raycast = () => {};
    miFirstPersonVision.bindGlanceTrigger((reason) => {
      pendingGlanceReasonRef.current = reason;
    });
    return () => {
      if (liveEyesCooldownTimerRef.current !== null) {
        clearTimeout(liveEyesCooldownTimerRef.current);
        liveEyesCooldownTimerRef.current = null;
      }
      miFirstPersonVision.bindGlanceTrigger(null);
      eyeRenderTarget.dispose();
      miRig.dispose();
    };
  }, [miRig, eyeRenderTarget]);

  const editMode = useWorldEditStore().editMode;

  // Keep Mi's touch hitboxes raycastable by R3F while completely invisible (0 pixels, 0 depth writes)
  // Disabled automatically in drawMode or Edit Mode so sketching or editing near Mi is never blocked
  useEffect(() => {
    for (let i = 0; i < miRig.hitboxes.length; i++) {
      const mat = miRig.hitboxes[i].material as THREE.MeshBasicMaterial;
      mat.visible = !drawMode && !editMode;
      mat.transparent = true;
      mat.opacity = 0;
      mat.depthWrite = false;
      mat.colorWrite = false;
    }
  }, [miRig, drawMode, editMode]);

  const rootRef = useRef<THREE.Group>(null);
  const petHeartsRef = useRef<THREE.Group>(null);
  const heartMatRefs = useRef<(THREE.SpriteMaterial | null)[]>([]);
  const musicNotesRef = useRef<THREE.Group>(null);
  const moodCloudRef = useRef<THREE.Group>(null);
  const stormCloudMatRef = useRef<THREE.SpriteMaterial | null>(null);
  const rainDropsRef = useRef<THREE.Group>(null);
  const sparkRef = useRef<THREE.Group>(null);

  const rainLineMat = useMemo(
    () =>
      new THREE.MeshBasicMaterial({
        color: '#222026',
        transparent: true,
        opacity: 0.85,
        toneMapped: false,
      }),
    [],
  );

  useEffect(() => {
    return () => {
      rainLineMat.dispose();
    };
  }, [rainLineMat]);

  const petBurstStartRef = useRef(-10);
  const prevHeartSeqRef = useRef(heartBurstSeq);
  const prevPokeSeqRef = useRef(worldStore.anim.pokeReactionSeq);
  const prevCaressSquishSeqRef = useRef(worldStore.anim.caressSquishSeq);
  const moodCloudScaleRef = useRef(mood === 'sad' ? 1 : 0);
  const sitLiftRef = useRef(0);
  const touchMachineRef = useRef(createMiTouchMachineState());
  const tapHistoryRef = useRef<number[]>([]);

  // 6 FPS line-boil sprite frames for sketchy hearts & gloomy raincloud
  const heartBoilFrames = useMemo(() => getCharmHeartBoilFrames(), []);
  const stormCloudBoilFrames = useMemo(() => getStormCloudBoilFrames(), []);
  const noteTex = useMemo(() => getMusicNoteTexture(), []);
  const sparkTex = useMemo(() => getMoodSparkTexture(), []);

  const headingRef = useRef(0);
  const prevHeadingRef = useRef(0);
  const prevHorizSpeedRef = useRef(0);
  const prevBodyRecoilSeqRef = useRef(0);
  const chatTiltSignRef = useRef(1);
  const prevChatEngagedRef = useRef(false);
  const prevHugPhaseRef = useRef(avatarHugState.phase);
  const walkSpeedRampRef = useRef({ value: 0, vel: { value: 0 } });
  const bankRollSpringRef = useRef({ value: 0, vel: { value: 0 } });
  const bodyYawSpringRef = useRef(createSpring1D(0));
  const poutStateRef = useRef(createPoutTurnAwayState());
  const prevPoutSeqRef = useRef(0);
  const prevHopSeqRef = useRef(0);
  const poutOutRef = useRef({ active: false, targetBodyYaw: 0, targetHeadLocalYaw: 0 });
  const gazeHysteresisRef = useRef(createGazeHysteresisState());
  const gazeContinuityRef = useRef(createGazeContinuityState());
  const gazeContinuityInRef = useRef<GazeContinuityInput>({
    dt: 0.016,
    cameraAzimuthRad: 0,
    cameraPos: _camPosTuple,
    canNoticeCameraOrbit: true,
    explicitTarget: null,
    explicitTilt: 0,
    shouldLingerOnRelease: false,
  });
  const gazeContinuityOutRef = useRef<GazeContinuityOutput>({
    target: null,
    tilt: 0,
    isLingering: false,
    isNoticingCamera: false,
  });
  const handClampOutRef = useRef({ x: 0, y: 0, z: 0 });

  // Zero-allocation Yumi micro-behavior state & scratch outputs
  const eyesFirstGazeRef = useRef(createEyesFirstGazeState());
  const eyesFirstOutRef = useRef<EyesFirstGazeOutput>({
    eyeYaw: 0,
    eyePitch: 0,
    headYaw: 0,
    headPitch: 0,
    torsoYaw: 0,
    eyeGazeX: 0,
    eyeGazeY: 0,
  });
  const shyGazeRef = useRef(createShyGazeAversionState(0.4));
  const shyGazeInRef = useRef<ShyGazeAversionInput>({
    dt: 0.016,
    userDistM: 5,
    userInFront: false,
    isIdleStanding: true,
    isWalking: false,
    isHugging: false,
    shyness: 0.25,
    isBlushing: false,
    hasActiveChatReaction: false,
  });
  const shyGazeOutRef = useRef<ShyGazeAversionOutput>({
    phase: 'watching',
    eyeYawOffsetRad: 0,
    eyePitchOffsetRad: 0,
    chinDipPitchRad: 0,
    shoulderTuck: 0,
    requestShyMicroExpression: false,
  });
  const blinkCadenceRef = useRef(createBlinkCadenceState(3.2));
  const blinkInRef = useRef<BlinkCadenceInput>({
    dt: 0.016,
    targetYawRad: 0,
    targetPitchRad: 0,
    isSleepyOrLonelyOrTwilight: false,
    isCuriousOrStartled: false,
    isNapping: false,
    blinkRateScale: 1,
    userDistM: 5,
  });
  const blinkOutRef = useRef<BlinkCadenceOutput>({
    blinkAmount: 0,
    phase: 'open',
    triggeredByGazeShift: false,
    isDoubleBlink: false,
    blinkDurationSec: 0.115,
  });
  const prevBlinkClosedRef = useRef(0);
  const thinkingTellRef = useRef(createThinkingTellState());
  const thinkingOutRef = useRef<ThinkingTellOutput>({
    blend: 0,
    headRollRad: 0,
    headPitchRad: 0,
    eyeYawBiasRad: 0,
    eyePitchBiasRad: 0,
    torsoShiftRollRad: 0,
    handHeightOffset: 0,
    handAsymmetry: 0,
  });
  const walkPolishRef = useRef(createWalkMotionPolishState());
  const walkPolishInRef = useRef<WalkMotionPolishInput>({
    dt: 0.016,
    wantsMove: false,
    isKeyWalking: false,
    grudgeScore: 0,
    shyness: 0.2,
    currentSpeed: 0,
  });
  const walkPolishOutRef = useRef<WalkMotionPolishOutput>({
    phase: 'idle',
    holdStride: false,
    anticipationLeanRad: 0,
    sideGlanceYawRad: 0,
    settleForwardPitchRad: 0,
    settleScaleYOffset: 0,
  });
  const startleFlinchRef = useRef(createStartleFlinchState());
  const startleOutRef = useRef<StartleFlinchOutput>({
    active: false,
    isStartleFlashNow: false,
    shoulderHikeOffset: 0,
    torsoRecoilPitchRad: 0,
  });
  const listeningBodyRef = useRef(createListeningBodyState());
  const listeningOutRef = useRef<ListeningBodyOutput>({
    blend: 0,
    leanFwdRad: 0,
    nodPitchRad: 0,
    handClaspHeight: 0,
    handSpreadDelta: 0,
    blinkRateScale: 1,
  });
  const snowCatchRef = useRef(createSnowflakeCatchState(14));
  const snowCatchOutRef = useRef<SnowflakeCatchOutput>({
    blend: 0,
    headPitchUpRad: 0,
    headRollRad: 0,
    handHeightOffset: 0,
    handAsymmetry: 0,
  });
  const ballRecoilRef = useRef(createBallRecoilState());
  // Zero-GC rolling-ball smooth pursuit tracker: [prevBallX, prevBallZ, pursueUntilPerfMs]
  const ballPursuitRef = useRef<[number, number, number]>([99, 99, 0]);
  const ballRecoilOutRef = useRef<BallRecoilOutput>({
    justTriggered: false,
    blend: 0,
    pitchDownRad: 0,
    hopBoost: 0,
  });
  const moodPhysicsInRef = useRef<MoodMotionPhysicsInput>({
    mood: 'curious',
    dominantEmotion: 'neutral',
    isTwilightOrNight: false,
    isLonely: false,
  });
  const moodPhysicsTargetRef = useRef<MoodMotionPhysics>({
    breathRateScale: 1,
    springStiffnessScale: 1,
    springDampingScale: 1,
    baselineChinDipRad: 0,
    bounceScale: 1,
    postureSlumpOffset: 0,
  });
  const smoothMoodPhysicsRef = useRef<MoodMotionPhysics>({
    breathRateScale: 1,
    springStiffnessScale: 1,
    springDampingScale: 1,
    baselineChinDipRad: 0,
    bounceScale: 1,
    postureSlumpOffset: 0,
  });
  const idleFidgetRef = useRef(createIdleFidgetSchedulerState(5.4));
  const idleFidgetInRef = useRef<IdleFidgetInput>({
    dt: 0.016,
    canRun: true,
    isTwilightOrShyOrLonely: false,
    propCount: 0,
  });
  const idleFidgetOutRef = useRef<IdleFidgetOutput>({
    activeKind: 'none',
    weightShiftRollRad: 0,
    toeSwayPhase: 0,
    shyTuckAmount: 0,
    peripheralGlanceActive: false,
    peripheralGlancePropIndex: -1,
    peripheralGlanceHeadWeight: 0.35,
  });
  const postDrawInRef = useRef<PostDrawingVulnerabilityInput>({
    nowMs: 0,
    lastEaselDrawCompletedAtMs: 0,
    miDistToEaselM: 99,
    userDistToMiM: 99,
    isIdleStanding: false,
    hasActiveChatReaction: false,
    elapsedSec: 0,
  });
  const postDrawOutRef = useRef<PostDrawingVulnerabilityOutput>({
    active: false,
    peekAtUser: false,
    chinDipRad: 0,
    shoulderTuck: 0,
    requestShyMicroExpression: false,
  });

  const exprPriorityInRef = useRef<ExpressionPriorityInput>({
    nowMs: 0,
    manualOverride: null,
    isBonkedNow: false,
    isStartleFlashNow: false,
    isPokeReactionNow: false,
    pokeEmotionKind: 'pouty',
    pokeEmoteKind: 'exclaim',
    isCaressReactionNow: false,
    caressEmotionKind: 'happy',
    isCaressHeartActive: false,
    isStartledNow: false,
    reactionEmotion: null,
    reactionExpiresAt: 0,
    reactionEmoteGlyph: null,
    isQuestionEmoteNow: false,
    showEmoteGlyphs: true,
    microExpression: null,
    isNapping: false,
    isDrawing: false,
    isThinking: false,
    isWindingCarousel: false,
    isSwingingNet: false,
    isWatchingButterfly: false,
    isWatchingDrawing: false,
    isInspecting: false,
    isLateNightLowEnergy: false,
    isWalking: false,
  });
  const exprPriorityOutRef = useRef<ExpressionPriorityResult>({
    emotion: 'neutral',
    tier: 'resting',
    immediate: false,
    emoteOverride: undefined,
    reactionExpired: false,
    wantStormCloud: false,
  });
  const expressionRigRef = useRef<MiExpressionRigEngine | null>(null);
  if (!expressionRigRef.current) {
    expressionRigRef.current = new MiExpressionRigEngine();
  }
  const exprRigInputRef = useRef<ExpressionRigUpdateInput>({
    dt: 0.016,
    elapsed: 0,
    baseExpression: 'neutral',
    primaryReaction: null,
    secondaryTint: null,
    secondaryWeight: 0,
    moeWeights: null,
    gazeX: 0,
    gazeY: 0,
    isWalking: false,
    isInspecting: false,
    isThinking: false,
    isNapping: false,
    isLateNight: false,
    isSpeaking: false,
    speechChar: '',
    speechCharIndex: 0,
    expressionIntensity: 1.0,
    asymmetricBrowsEyes: true,
    idleMicroHabitsFreq: 'subtle',
    speechLipSyncEnabled: true,
    sketchbookFaceFxEnabled: true,
    blinkIntervalSec: 3.8,
    blinkRateScale: 1.0,
    focusChangeSeq: 0,
    handPoseOverride: null,
    transitionSmoothing: 0.55,
    allowMicroHabits: true,
    isSharpFlinch: false,
  });
  const emotionResRef = useRef<EffectiveEmotionResolution>({
    preset: 'neutral',
    layer: 'resting',
    urgent: false,
    handPose: null,
    emoteGlyph: null,
    secondaryTint: null,
    secondaryWeight: 0,
    allowMicroHabits: true,
    isSharpFlinch: false,
  });
  const prevExprTierRef = useRef<'reaction' | 'resting'>('resting');
  const prevHeadYawRef = useRef(0);
  const walkCycleRef = useRef(0);
  const lastStepBeatRef = useRef(0);
  const lastBoilIdxRef = useRef(-1);

  // Quiet, observant multi-point world-scanning gaze controller
  const idleGlanceTimerRef = useRef(2.4);
  const idleGazeQueueRef = useRef<GazeWaypoint[]>([]);
  const idleGazeElapsedRef = useRef(0);
  const animGazeElapsedRef = useRef(0);
  const idleGlanceCurrentRef = useRef<[number, number]>([0, 0]);
  const prevThinkingRef = useRef(isThinking);
  const prevSurprisedRef = useRef(false);
  const prevGestureStartRef = useRef(0);
  const emotionTransitionRef = useRef(createEmotionTransitionState('neutral'));
  const prevManualOverrideRef = useRef<string | null>(null);
  const smoothFaceRef = useRef({
    eyelidDroop: 0,
    eyeSquintHappy: 0,
    browTilt: 0,
    mouthCurve: 0,
    blushIntensity: 0.28,
    blinkRateScale: 1,
  });

  const keysPressedRef = useRef<Set<string>>(new Set());

  useEffect(() => {
    const moveKeys = new Set([
      'KeyW',
      'KeyA',
      'KeyS',
      'KeyD',
      'ArrowUp',
      'ArrowDown',
      'ArrowLeft',
      'ArrowRight',
    ]);
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.isContentEditable)
      ) {
        return;
      }
      if (moveKeys.has(e.code)) {
        keysPressedRef.current.add(e.code);
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      keysPressedRef.current.delete(e.code);
    };
    const onBlur = () => keysPressedRef.current.clear();

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onBlur);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onBlur);
    };
  }, []);

  // Direct raycasting against miRig.hitboxes (`userData.touchZone`)
  const resolveHitboxZone = (e: ThreeEvent<PointerEvent>): MiRigHitboxZone | null => {
    _hitboxRaycaster.ray.copy(e.ray);
    // Ensure matrices are up-to-date and temporarily enable hitbox materials solely for synchronous raycast
    // (Three.js Mesh.raycast skips meshes whose material.visible === false)
    miRig.root.updateMatrixWorld(true);
    const prevVis: boolean[] = [];
    let hits: THREE.Intersection[] = [];
    try {
      for (let i = 0; i < miRig.hitboxes.length; i++) {
        const mat = miRig.hitboxes[i].material as THREE.Material;
        prevVis.push(mat.visible);
        mat.visible = true;
      }
      hits = _hitboxRaycaster.intersectObjects(miRig.hitboxes, false);
    } finally {
      for (let i = 0; i < miRig.hitboxes.length; i++) {
        (miRig.hitboxes[i].material as THREE.Material).visible = prevVis[i] ?? false;
      }
    }
    const candidates = hits
      .filter((h) => isMiRigHitboxZone(h.object.userData?.touchZone))
      .map((h) => ({
        zone: h.object.userData.touchZone as MiRigHitboxZone,
        distance: h.distance,
        visible: isVisibleInHierarchy(h.object),
      }));
    const best = selectBestRigHitbox(candidates);
    if (best) return best;

    if (isMiRigHitboxZone(e.object?.userData?.touchZone)) {
      return e.object.userData.touchZone;
    }
    return 'body';
  };

  // Zero-allocation screen-space check: is the pointer still on/near Mi's head or body?
  const isScreenPointNearMi = (clientX: number, clientY: number): boolean => {
    const rect = gl.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return false;
    const pos = worldStore.anim.position;
    _miScreenProj.set(pos[0], pos[1] + 0.06, pos[2]).project(camera);
    _miScreenProjTop.set(pos[0], pos[1] + 1.88, pos[2]).project(camera);
    if (_miScreenProj.z >= 1 || _miScreenProj.z <= -1) return false;

    const feetX = rect.left + ((_miScreenProj.x + 1) * 0.5) * rect.width;
    const feetY = rect.top + ((-_miScreenProj.y + 1) * 0.5) * rect.height;
    const topX = rect.left + ((_miScreenProjTop.x + 1) * 0.5) * rect.width;
    const topY = rect.top + ((-_miScreenProjTop.y + 1) * 0.5) * rect.height;

    const miHeightPx = Math.max(110, Math.abs(feetY - topY));
    const cx = (feetX + topX) * 0.5;
    const cy = (feetY + topY) * 0.5;
    const halfW = Math.max(96, miHeightPx * 0.58);
    const halfH = Math.max(118, miHeightPx * 0.74);

    return Math.abs(clientX - cx) <= halfW && Math.abs(clientY - cy) <= halfH;
  };

  // Single authoritative mutually exclusive touch controller (pending_mi -> caressing OR poke)
  useEffect(() => {
    const onWindowPointerMove = (ev: PointerEvent) => {
      const machine = touchMachineRef.current;
      if (machine.phase === 'idle' || machine.phase === 'orbiting') return;
      if (
        worldStore.getState().drawMode ||
        worldEditStore.isEditMode() ||
        isMultiTouchNavigationActive()
      ) {
        onMiPointerUpOrCancel(machine, performance.now(), true);
        worldStore.anim.caressOrbitLocked = false;
        return;
      }

      const now = performance.now();
      const nearMi = isScreenPointNearMi(ev.clientX, ev.clientY);
      const outcome = onMiPointerMove(
        machine,
        now,
        ev.clientX,
        ev.clientY,
        nearMi,
        _touchMoveOut,
      );

      worldStore.anim.caressOrbitLocked = outcome.lockOrbit;
      if (outcome.lockOrbit) {
        worldStore.lastCharacterPointerAt = now;
      }
      if (outcome.emitCaressParticle) {
        miBrainRuntime.recordTouchGesture('head_pat', {
          allowSpeech: outcome.emitCaressSpeech,
          leanDir: outcome.leanDir,
        });
      }
    };

    const finishGesture = (isCancel: boolean) => {
      const machine = touchMachineRef.current;
      if (machine.phase === 'idle') return;
      const now = performance.now();
      const rel = onMiPointerUpOrCancel(machine, now, isCancel);
      worldStore.anim.caressOrbitLocked = false;
      worldStore.lastCharacterPointerAt = now;

      if (rel.action === 'beret_tap') {
        miRig.triggerPop(0.095);
        miBrainRuntime.recordTouchGesture('beret_tap');
        return;
      }

      if (rel.action === 'poke') {
        tapHistoryRef.current = tapHistoryRef.current.filter((ts) => now - ts < 2000);
        tapHistoryRef.current.push(now);
        const isRapid = tapHistoryRef.current.length >= 3;
        if (isRapid) {
          tapHistoryRef.current = [];
        }
        miRig.triggerPop(isRapid ? 0.14 : 0.11);
        miBrainRuntime.recordTouchGesture(isRapid ? 'rapid_poke' : 'head_tap');
      }
      // If `rel.action === 'caress_end'` or `'none'`: end cleanly and NEVER trigger poke!
    };

    const onWindowPointerUp = () => finishGesture(false);
    const onWindowPointerCancel = () => finishGesture(true);

    window.addEventListener('pointermove', onWindowPointerMove);
    window.addEventListener('pointerup', onWindowPointerUp);
    window.addEventListener('pointercancel', onWindowPointerCancel);
    return () => {
      worldStore.anim.caressOrbitLocked = false;
      window.removeEventListener('pointermove', onWindowPointerMove);
      window.removeEventListener('pointerup', onWindowPointerUp);
      window.removeEventListener('pointercancel', onWindowPointerCancel);
    };
  }, [miRig, camera, gl]);

  const handleRigPointerOver = (e: ThreeEvent<PointerEvent>) => {
    if (worldStore.getState().drawMode || worldEditStore.isEditMode()) return;
    e.stopPropagation();
    const rigZone = resolveHitboxZone(e);
    if (!rigZone) return;
    document.body.style.cursor = 'pointer';
    worldStore.setHoveredLabel(getRigZoneHoverLabel(rigZone));
  };

  const handleRigPointerOut = () => {
    document.body.style.cursor = 'auto';
    worldStore.setHoveredLabel(null);
  };

  const handleRigPointerDown = (e: ThreeEvent<PointerEvent>) => {
    if (
      worldStore.getState().drawMode ||
      worldEditStore.isEditMode() ||
      isMultiTouchNavigationActive()
    ) {
      return;
    }
    e.stopPropagation();
    const now = performance.now();
    worldStore.lastCharacterPointerAt = now;
    soundEngine.unlock();
    const rigZone = resolveHitboxZone(e) ?? 'body';
    const zone = mapRigZoneToTouchZone(rigZone);
    const touchZone = zone === 'floor' ? 'body' : zone;
    // Enter `'pending_mi'` — NEVER fire poke, caress, hearts, or speech on pointerdown!
    onMiPointerDown(touchMachineRef.current, now, e.clientX, e.clientY, touchZone);
  };

  const handleRigPointerMove = (e: ThreeEvent<PointerEvent>) => {
    if (worldStore.getState().drawMode || worldEditStore.isEditMode()) return;
    if (touchMachineRef.current.phase !== 'idle') return;
    // Update hover tooltip only when idle (active touch/caress moves are tracked on window)
    const rigZone = resolveHitboxZone(e);
    if (rigZone) {
      document.body.style.cursor = 'pointer';
      worldStore.setHoveredLabel(getRigZoneHoverLabel(rigZone));
    }
  };

  const handleRigPointerUp = (e: ThreeEvent<PointerEvent>) => {
    if (worldEditStore.isEditMode()) return;
    if (touchMachineRef.current.phase !== 'idle') {
      e.stopPropagation();
      worldStore.lastCharacterPointerAt = performance.now();
    }
  };

  const handleRigClick = (e: ThreeEvent<MouseEvent>) => {
    if (worldStore.getState().drawMode || worldEditStore.isEditMode()) return;
    e.stopPropagation();
    worldStore.lastCharacterPointerAt = performance.now();
    if (miAgencyEngine.isOfferingHug()) {
      miAgencyEngine.acceptHugOffer();
    }
  };

  useFrame((state, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    const t = state.clock.elapsedTime;
    const anim = worldStore.anim;
    const storeState = worldStore.getState();

    const rig = anim.neuralRig;
    const expr = anim.neuralExpr;
    const domEmotion = (anim.dominantEmotion || 'curious') as MiEmotionId;

    const tune = miConfigRef.current;
    const prevX = anim.position[0];
    const prevZ = anim.position[2];
    const baseWalkSpeed =
      (WALK_SPEED_VALUES[storeState.settings.walkSpeed] ?? 1.65) * tune.bodyAudio.walkSpeedScale;
    const strideCadence = safeNum(rig.walkStrideCadence, 1, 0.65, 1.45);
    const hesitation = safeNum(rig.walkHesitation, 0, 0, 1);
    const hesWave = 0.5 + 0.5 * Math.sin(t * 1.15 + Math.sin(t * 0.43) * 2.1);
    const hesitationMult =
      hesitation > 0.48 && hesWave > 0.78 ? Math.max(0.28, 1 - hesitation * 0.72) : 1;
    const agencyBoost = miAgencyEngine.getSnapshot().speedBoostMultiplier;
    const carryWeightNow = carouselLiveRef.enabled ? carouselLiveRef.carryWeight : 0;
    const walkSpeed =
      baseWalkSpeed *
      strideCadence *
      hesitationMult *
      agencyBoost *
      (1.0 - carryWeightNow * 0.24) *
      (anim.isNapping ? 0.6 : 1);

    // 1a. Direct WASD / Arrow-Key strolling
    let keyInputX = 0;
    let keyInputZ = 0;
    const keys = keysPressedRef.current;
    if (!storeState.drawMode && !worldEditStore.isEditMode() && keys.size > 0) {
      if (keys.has('KeyW') || keys.has('ArrowUp')) keyInputZ += 1;
      if (keys.has('KeyS') || keys.has('ArrowDown')) keyInputZ -= 1;
      if (keys.has('KeyD') || keys.has('ArrowRight')) keyInputX += 1;
      if (keys.has('KeyA') || keys.has('ArrowLeft')) keyInputX -= 1;
    }

    // Keep Mi's internal headingRef synchronized with hug-committed facing so she never snaps away after a hug ends
    const hugPhaseNow = avatarHugState.phase;
    if (
      hugPhaseNow === 'embrace' ||
      hugPhaseNow === 'embrace_resist' ||
      hugPhaseNow === 'release'
    ) {
      headingRef.current = anim.facingAngle;
      bodyYawSpringRef.current.pos = anim.facingAngle;
      bodyYawSpringRef.current.vel = 0;
    } else if (prevHugPhaseRef.current !== 'none' && hugPhaseNow === 'none') {
      headingRef.current = anim.facingAngle;
      bodyYawSpringRef.current.pos = anim.facingAngle;
      bodyYawSpringRef.current.vel = 0;
    }
    prevHugPhaseRef.current = hugPhaseNow;

    const moeWeightsLive = miBrainRuntime.getExpertWeightsRef();
    const grudgeLive = miEmotionState.getGrudgeScore();
    // Float32Array expert order: [0]=playful, [1]=shy, [2]=lonely, [3]=mischievous, [4]=dreamy, [5]=quirky
    const shynessLive = moeWeightsLive[1] ?? 0.2;
    const lonelinessLive = moeWeightsLive[2] ?? 0.15;
    const isTwilightLive =
      storeState.settings.timeOfDay === 'twilight' || computeNightFactor(anim.ambientLightLevel) > 0.5;

    // Mood-weighted motion physics (smoothly damped: breathing rate, spring stiffness/damping, chin dip, bounce)
    const mpIn = moodPhysicsInRef.current;
    mpIn.mood = mood;
    mpIn.dominantEmotion = domEmotion;
    mpIn.isTwilightOrNight = isTwilightLive;
    mpIn.isLonely = lonelinessLive >= 0.45;
    const mpTarget = computeMoodMotionPhysics(mpIn, moodPhysicsTargetRef.current);
    const smMood = smoothMoodPhysicsRef.current;
    smMood.breathRateScale = THREE.MathUtils.damp(smMood.breathRateScale, mpTarget.breathRateScale, 2.8, dt);
    smMood.springStiffnessScale = THREE.MathUtils.damp(smMood.springStiffnessScale, mpTarget.springStiffnessScale, 2.8, dt);
    smMood.springDampingScale = THREE.MathUtils.damp(smMood.springDampingScale, mpTarget.springDampingScale, 2.8, dt);
    smMood.baselineChinDipRad = THREE.MathUtils.damp(smMood.baselineChinDipRad, mpTarget.baselineChinDipRad, 2.8, dt);
    smMood.bounceScale = THREE.MathUtils.damp(smMood.bounceScale, mpTarget.bounceScale, 2.8, dt);
    smMood.postureSlumpOffset = THREE.MathUtils.damp(smMood.postureSlumpOffset, mpTarget.postureSlumpOffset, 2.8, dt);

    const isKeyWalking = keyInputX !== 0 || keyInputZ !== 0;
    let headLeadAngle = 0;

    // Pre-Walk Anticipation & Stop Settle (220–360ms beat, 500–650ms when grumpy/shy, +4° lean, damped stop settle)
    const wpIn = walkPolishInRef.current;
    wpIn.dt = dt;
    wpIn.wantsMove = isKeyWalking || anim.isMoving;
    wpIn.isKeyWalking = isKeyWalking;
    wpIn.grudgeScore = grudgeLive;
    wpIn.shyness = shynessLive;
    wpIn.currentSpeed = walkSpeedRampRef.current.value;
    const walkPolish = stepWalkMotionPolish(walkPolishRef.current, wpIn, walkPolishOutRef.current);

    // Gentle critically-damped walk speed ramp (no robotic 0 -> max snap on start or stop)
    const distToTarget = anim.isMoving
      ? Math.hypot(anim.targetPosition[0] - anim.position[0], anim.targetPosition[2] - anim.position[2])
      : 0;
    const arriveEase =
      anim.isMoving && distToTarget < 0.65 ? Math.max(0.32, distToTarget / 0.65) : 1.0;
    const desiredWalkSpeed = isKeyWalking
      ? walkSpeed
      : anim.isMoving && !walkPolish.holdStride
        ? walkSpeed * arriveEase
        : 0;
    const smoothWalkSpeed = dampSpring(
      walkSpeedRampRef.current.value,
      desiredWalkSpeed,
      walkSpeedRampRef.current.vel,
      desiredWalkSpeed > walkSpeedRampRef.current.value ? 0.16 : 0.13,
      dt,
    );
    walkSpeedRampRef.current.value = Math.max(0, smoothWalkSpeed);
    const activeStepSpeed = Math.max(0.28, walkSpeedRampRef.current.value);

    if (isKeyWalking) {
      camera.getWorldDirection(_camFwd);
      _camFwd.y = 0;
      if (_camFwd.lengthSq() < 1e-4) _camFwd.set(0, 0, -1);
      _camFwd.normalize();
      _camRight.crossVectors(_camFwd, _upVec).normalize();

      const dx = _camFwd.x * keyInputZ + _camRight.x * keyInputX;
      const dz = _camFwd.z * keyInputZ + _camRight.z * keyInputX;
      const len = Math.hypot(dx, dz) || 1;
      const clamped = clampToIsland(
        anim.position[0] + (dx / len) * activeStepSpeed * dt,
        anim.position[2] + (dz / len) * activeStepSpeed * dt,
      );
      anim.position[0] = clamped.x;
      anim.position[2] = clamped.z;
      anim.targetPosition[0] = clamped.x;
      anim.targetPosition[2] = clamped.z;
      anim.isSitting = false;
      anim.isCrouching = false;
      anim.isMoving = false;
      anim.lookTarget = null;

      const targetHeading = Math.atan2(dx / len, dz / len);
      let dAngle = targetHeading - headingRef.current;
      while (dAngle > Math.PI) dAngle -= Math.PI * 2;
      while (dAngle < -Math.PI) dAngle += Math.PI * 2;
      headLeadAngle = THREE.MathUtils.clamp(dAngle * 0.55, -0.35, 0.35);
      headingRef.current += dAngle * (1 - Math.exp(-5.4 * dt));

      walkCycleRef.current += dt * (activeStepSpeed * 3.8);
      const beat = Math.floor(walkCycleRef.current / Math.PI);
      if (beat !== lastStepBeatRef.current) {
        lastStepBeatRef.current = beat;
        soundEngine.playFootstep(carryWeightNow);
        if (activeStepSpeed > 0.5) {
          footstepPuffBus.emit(anim.position[0], anim.position[2], (dx / len) * activeStepSpeed, (dz / len) * activeStepSpeed, 0.9);
        }
      }
    } else if (anim.isMoving) {
      if (walkPolish.holdStride) {
        // Pre-walk anticipation beat: eyes & body orient toward destination before stepping out
        const toDx = anim.targetPosition[0] - anim.position[0];
        const toDz = anim.targetPosition[2] - anim.position[2];
        if (Math.hypot(toDx, toDz) > 0.05) {
          const destHeading = Math.atan2(toDx, toDz);
          let dAngle = destHeading - headingRef.current;
          while (dAngle > Math.PI) dAngle -= Math.PI * 2;
          while (dAngle < -Math.PI) dAngle += Math.PI * 2;
          headLeadAngle = THREE.MathUtils.clamp(dAngle * 0.65, -0.5, 0.5);
          headingRef.current = stepAngleSpring(
            bodyYawSpringRef.current,
            destHeading,
            BODY_YAW_SPRING_STIFFNESS * 1.15 * smMood.springStiffnessScale,
            BODY_YAW_SPRING_DAMPING * 1.1 * smMood.springDampingScale,
            dt,
          );
        }
      } else {
        // 1b. Deliberate waddle toward destination with obstacle avoidance
        const ignoreId = anim.isSitting ? 'bench' : undefined;
        const step = computeAvoidanceStep(
          { x: anim.position[0], z: anim.position[2] },
          { x: anim.targetPosition[0], z: anim.targetPosition[2] },
          activeStepSpeed * dt,
          storeState.props,
          ignoreId,
        );
        anim.position[0] = step.next.x;
        anim.position[2] = step.next.z;

        let dAngle = step.heading - headingRef.current;
        while (dAngle > Math.PI) dAngle -= Math.PI * 2;
        while (dAngle < -Math.PI) dAngle += Math.PI * 2;
        headLeadAngle = THREE.MathUtils.clamp(dAngle * 0.58, -0.45, 0.45);
        headingRef.current = stepAngleSpring(
          bodyYawSpringRef.current,
          step.heading,
          BODY_YAW_SPRING_STIFFNESS * 1.6 * smMood.springStiffnessScale,
          BODY_YAW_SPRING_DAMPING * 1.15 * smMood.springDampingScale,
          dt,
        );

        walkCycleRef.current += dt * (activeStepSpeed * 3.8);
        const beat = Math.floor(walkCycleRef.current / Math.PI);
        if (beat !== lastStepBeatRef.current) {
          lastStepBeatRef.current = beat;
          soundEngine.playFootstep(carryWeightNow);
          if (activeStepSpeed > 0.55) {
            footstepPuffBus.emit(
              anim.position[0],
              anim.position[2],
              Math.sin(headingRef.current) * activeStepSpeed,
              Math.cos(headingRef.current) * activeStepSpeed,
              0.88,
            );
          }
        }

        if (step.arrived) {
          anim.isMoving = false;
        }
      }
    }

    const safeDt = Math.max(dt, 0.001);
    anim.velocity[0] = (anim.position[0] - prevX) / safeDt;
    anim.velocity[1] = (anim.position[2] - prevZ) / safeDt;
    const horizSpeed = Math.hypot(anim.velocity[0], anim.velocity[1]);
    // Real acceleration/deceleration inertia pitch (lean forward on start, carry momentum & settle on stop!)
    const rawAccelFwd = (horizSpeed - prevHorizSpeedRef.current) / safeDt;
    prevHorizSpeedRef.current = horizSpeed;
    const bodyAccelPitch = THREE.MathUtils.clamp(rawAccelFwd * 0.032, -0.12, 0.14);

    // Expire transient lift/throw effort phase cleanly & trigger body recoil impulses (bumps, bonks, heaves)
    const nowPhysMs = performance.now();
    if (
      carouselLiveRef.carryEffortPhase !== 'none' &&
      carouselLiveRef.carryEffortPhase !== 'holding' &&
      nowPhysMs >= carouselLiveRef.carryEffortUntil
    ) {
      carouselLiveRef.carryEffortPhase =
        carouselLiveRef.carriedObject !== 'none' ? 'holding' : 'none';
    }
    if (carouselLiveRef.bodyRecoilSeq !== prevBodyRecoilSeqRef.current) {
      prevBodyRecoilSeqRef.current = carouselLiveRef.bodyRecoilSeq;
      miRig.triggerPop(carouselLiveRef.bodyRecoilSquash || -0.09);
    }

    // Compute subtle velocity-driven forward lean (±4°) and turn banking (±4°)
    let dHeading = headingRef.current - prevHeadingRef.current;
    while (dHeading > Math.PI) dHeading -= Math.PI * 2;
    while (dHeading < -Math.PI) dHeading += Math.PI * 2;
    prevHeadingRef.current = headingRef.current;
    const headingRate = dHeading / safeDt;
    const motionTilt = computeVelocityTiltAndBank(horizSpeed, baseWalkSpeed, headingRate);
    bankRollSpringRef.current.value = dampSpring(
      bankRollSpringRef.current.value,
      THREE.MathUtils.clamp(motionTilt.bankRollRad * 1.25, -0.10, 0.10),
      bankRollSpringRef.current.vel,
      0.13,
      dt,
    );

    // Zero-GC rolling-ball smooth pursuit detection (locks Mi's eyes onto a kicked/tossed ball!)
    let ballPursuitActive = false;
    const bTrack = anim.ballWorldPos;
    if (bTrack && carouselLiveRef.enabled && carouselLiveRef.carriedObject !== 'ball') {
      const bp = ballPursuitRef.current;
      if (bp[0] < 90) {
        const bMoveSpeed = Math.hypot(bTrack[0] - bp[0], bTrack[2] - bp[1]) / safeDt;
        const bDistToMi = Math.hypot(bTrack[0] - anim.position[0], bTrack[2] - anim.position[2]);
        if (bMoveSpeed > 0.55 && bDistToMi < 6.5) {
          bp[2] = nowPhysMs + 1350;
        }
      }
      bp[0] = bTrack[0];
      bp[1] = bTrack[2];
      ballPursuitActive = nowPhysMs < bp[2];
    }

    const walkingNow = (anim.isMoving || isKeyWalking) && horizSpeed >= 0.05;
    const seatedNow = anim.isSitting && !walkingNow;
    const sittingOnGroundNow = seatedNow && anim.isSittingOnGround;
    const musicPlayingNow =
      storeState.carouselSpinning ||
      storeState.props.some((p) => p.kind === 'music_box' && p.active);

    // Pout Turn-Away trigger (150°–180° away from camera -> 1.2s hold -> ~45° shoulder peek)
    if (anim.poutTurnAwaySeq !== prevPoutSeqRef.current) {
      prevPoutSeqRef.current = anim.poutTurnAwaySeq;
      const camYaw = Math.atan2(
        camera.position.x - anim.position[0],
        camera.position.z - anim.position[2],
      );
      triggerPoutTurnAway(poutStateRef.current, camYaw, anim.poutTurnAwaySeq % 2 === 0 ? 1 : -1);
    }

    // Impulse hop triggers ONLY on real startle (!), block bonk (!!), or sudden excited reactions
    if (anim.hopTriggerSeq !== prevHopSeqRef.current) {
      prevHopSeqRef.current = anim.hopTriggerSeq;
      miRig.triggerHop(anim.hopTriggerStrength || 1.0);
    }

    // Strictly separated poke flinch (90ms shoulder hike + torso recoil + 350ms startled_pinprick flash) vs. gentle caress squish
    if (anim.pokeReactionSeq !== prevPokeSeqRef.current) {
      prevPokeSeqRef.current = anim.pokeReactionSeq;
      petBurstStartRef.current = -10;
      miRig.triggerPop(0.11);
      triggerStartleFlinch(startleFlinchRef.current);
    }
    const startleOut = stepStartleFlinch(startleFlinchRef.current, dt, startleOutRef.current);
    if (anim.caressSquishSeq !== prevCaressSquishSeqRef.current) {
      prevCaressSquishSeqRef.current = anim.caressSquishSeq;
      miRig.triggerPop(-0.07);
    }

    if (anim.gestureStartedAt !== prevGestureStartRef.current) {
      prevGestureStartRef.current = anim.gestureStartedAt;
      if (anim.activeGesture === 'hop') {
        miRig.triggerHop(0.95);
      } else if (anim.activeGesture !== 'none') {
        miRig.triggerPop(0.06);
      }
    }

    const isSurprisedNow = domEmotion === 'startled';
    if (isSurprisedNow && !prevSurprisedRef.current) {
      miRig.triggerHop(0.92);
    }
    prevSurprisedRef.current = isSurprisedNow;

    // Thinking floor scan / world survey gaze queue
    if (isThinking && !prevThinkingRef.current) {
      if (storeState.floorDataUrl || storeState.canvasDirtySinceTurn.floor) {
        anim.gazeQueue = buildFloorScanSequence(2.35, true);
        animGazeElapsedRef.current = 0;
      } else {
        anim.gazeQueue = buildWorldSurveySequence(
          storeState.props.map((p) => p.position),
          t,
        );
        animGazeElapsedRef.current = 0;
      }
    }
    prevThinkingRef.current = isThinking;

    // 2. Reaction gestures (hops handled strictly inside miRig so contactShadow stays glued to floor)
    const gestureAge = (performance.now() - anim.gestureStartedAt) / 1000;
    let gestureSpin = 0;
    let gestureTilt = 0;
    let waveAmount = 0;
    let shrugAmount = 0;

    if (anim.activeGesture === 'spin' && gestureAge < 0.95) {
      gestureSpin = (gestureAge / 0.95) * Math.PI * 2;
    } else if (anim.activeGesture === 'tilt' && gestureAge < 2.2) {
      gestureTilt = Math.sin(Math.min(1, gestureAge * 2.0) * Math.PI * 0.5) * 0.22;
    } else if (anim.activeGesture === 'wave' && gestureAge < 1.5) {
      waveAmount = 1;
    } else if (anim.activeGesture === 'shrug' && gestureAge < 1.1) {
      shrugAmount = Math.sin((gestureAge / 1.1) * Math.PI);
    }

    // 3. Bench seating lift (strictly grounded y=0 whenever walking or away from bench!)
    const distToBenchSeat = Math.hypot(
      anim.position[0] - LANDMARKS.benchSeat.x,
      anim.position[2] - LANDMARKS.benchSeat.z,
    );
    const benchSeatedNow =
      seatedNow &&
      !sittingOnGroundNow &&
      !anim.isMoving &&
      !isKeyWalking &&
      distToBenchSeat < 1.15;
    if (walkingNow || anim.isMoving || isKeyWalking || !benchSeatedNow) {
      // Smooth fast release (no 1-frame teleport snap when stepping off the bench!)
      const dropRate = walkingNow || anim.isMoving || isKeyWalking ? 24 : 18;
      sitLiftRef.current = THREE.MathUtils.damp(sitLiftRef.current, 0, dropRate, dt);
      if (sitLiftRef.current < 0.004) sitLiftRef.current = 0;
    } else {
      sitLiftRef.current = THREE.MathUtils.damp(sitLiftRef.current, 0.5, 10, dt);
    }
    const sitLift = sitLiftRef.current;

    // 4. World/butterfly/cursor gaze target & decoupled Head-First Look (with 2.2s autonomous gaze lock + linger)
    let rawLookPoint: [number, number, number] | null = null;
    let rawWaypointTilt = 0;
    let immediateGaze = false;
    let shouldLingerGaze = false;
    const isReadingMailNow =
      storeState.mailboxOpen ||
      (carouselLiveRef.enabled && carouselLiveRef.hasActiveMail) ||
      (anim.heldProp === 'letter' && !walkingNow && !anim.isDrawing);

    const isUserEngagedInChat =
      Boolean(anim.chatFocused) ||
      (anim.userTypingAt ? Date.now() - anim.userTypingAt < 14_000 : false) ||
      anim.isTypingSpeech ||
      storeState.isThinking ||
      storeState.speechVisible;

    if (isUserEngagedInChat && idleGazeQueueRef.current.length > 0) {
      idleGazeQueueRef.current = [];
    }

    let miGazeIsOnAvatar = false;
    let rawGazeSource: typeof anim.liveGazeSource = 'idle';
    if (
      tune.avatar.avatarEnabled &&
      userAvatarState.active &&
      avatarHugState.phase !== 'none'
    ) {
      // Active Hug: keep Mi's gaze gently anchored on your avatar's face/eyes
      _gazeWorldTuple[0] = userAvatarState.headPos[0];
      _gazeWorldTuple[1] = userAvatarState.headPos[1];
      _gazeWorldTuple[2] = userAvatarState.headPos[2];
      rawLookPoint = _gazeWorldTuple;
      immediateGaze = true;
      miGazeIsOnAvatar = true;
      rawGazeSource = 'hug';
    } else if (walkPolish.holdStride && anim.isMoving) {
      // Eyes-first pre-walk anticipation: snap eyes immediately toward walk destination
      _walkLookTuple[0] = anim.targetPosition[0];
      _walkLookTuple[1] = 0.72;
      _walkLookTuple[2] = anim.targetPosition[2];
      rawLookPoint = _walkLookTuple;
      immediateGaze = true;
      rawGazeSource = 'walk_dest';
    } else if (anim.gazeQueue.length > 0 && !isUserEngagedInChat) {
      const res = advanceGazeQueue(anim.gazeQueue, animGazeElapsedRef.current, dt);
      animGazeElapsedRef.current = res.nextElapsed;
      if (res.active) {
        rawLookPoint = res.active.target;
        rawWaypointTilt = res.active.tilt ?? 0;
        immediateGaze = true;
        rawGazeSource = 'look_target';
      }
    } else if (anim.lookTarget && !anim.chatFocused) {
      rawLookPoint = anim.lookTarget;
      immediateGaze = true;
      rawGazeSource = 'look_target';
      if (
        tune.avatar.avatarEnabled &&
        userAvatarState.active &&
        Math.hypot(
          anim.lookTarget[0] - userAvatarState.headPos[0],
          anim.lookTarget[2] - userAvatarState.headPos[2],
        ) < 0.75
      ) {
        miGazeIsOnAvatar = true;
        rawGazeSource = 'user_avatar';
      }
    } else if (!walkingNow && anim.butterflyFocusPos && anim.butterflyPerchOnMi && !isUserEngagedInChat) {
      rawLookPoint = anim.butterflyFocusPos;
      rawGazeSource = 'butterfly_perch';
    } else if (
      tune.senses.lookAtUserWhileChatting &&
      isUserEngagedInChat &&
      !anim.isDrawing &&
      !anim.isNapping
    ) {
      // Pinpoint 3D world eye contact while user is typing or conversing: calmly face you with zero fidgeting
      if (tune.avatar.avatarEnabled && userAvatarState.active) {
        _gazeWorldTuple[0] = userAvatarState.headPos[0];
        _gazeWorldTuple[1] = userAvatarState.headPos[1];
        _gazeWorldTuple[2] = userAvatarState.headPos[2];
        miGazeIsOnAvatar = true;
        rawGazeSource = 'user_avatar';
      } else {
        _gazeWorldTuple[0] = camera.position.x;
        _gazeWorldTuple[1] = Math.max(0.85, camera.position.y);
        _gazeWorldTuple[2] = camera.position.z;
        rawGazeSource = 'user_camera';
      }
      rawLookPoint = _gazeWorldTuple;
      immediateGaze = true;
    } else if (isReadingMailNow && !walkingNow && !anim.isDrawing && !anim.isNapping) {
      // Softly look down toward the folded mail card held between her hands
      const fwdX = Math.sin(headingRef.current);
      const fwdZ = Math.cos(headingRef.current);
      _mailLookTuple[0] = anim.position[0] + fwdX * 0.44;
      _mailLookTuple[1] = 0.54;
      _mailLookTuple[2] = anim.position[2] + fwdZ * 0.44;
      rawLookPoint = _mailLookTuple;
      rawWaypointTilt = 0.07;
      immediateGaze = true;
      shouldLingerGaze = true;
      rawGazeSource = 'mail';
    } else if (
      anim.focusTarget &&
      (storeState.cameraFocus === 'focus' || performance.now() - anim.focusUpdatedAt < 14_000)
    ) {
      // Exact 3D world Box3 center of the tapped/focused prop or landmark
      const cached = getCachedPropBounds(anim.focusTarget.id);
      if (cached) {
        _gazeWorldTuple[0] = cached.center[0];
        _gazeWorldTuple[1] = cached.center[1];
        _gazeWorldTuple[2] = cached.center[2];
      } else {
        _gazeWorldTuple[0] = anim.focusTarget.position[0];
        _gazeWorldTuple[1] = anim.focusTarget.position[1] + anim.focusTarget.lookHeight;
        _gazeWorldTuple[2] = anim.focusTarget.position[2];
      }
      rawLookPoint = _gazeWorldTuple;
      immediateGaze = true;
      shouldLingerGaze = true;
      rawGazeSource = 'focus_target';
    } else if (
      tune.avatar.avatarEnabled &&
      userAvatarState.active &&
      !anim.isDrawing &&
      !anim.isNapping &&
      Math.hypot(
        userAvatarState.x - anim.position[0],
        userAvatarState.z - anim.position[2],
      ) <= 5.2
    ) {
      // Natural social presence: when your avatar strolls within 5.2m of Mi, she meets your eyes
      _gazeWorldTuple[0] = userAvatarState.headPos[0];
      _gazeWorldTuple[1] = userAvatarState.headPos[1];
      _gazeWorldTuple[2] = userAvatarState.headPos[2];
      rawLookPoint = _gazeWorldTuple;
      miGazeIsOnAvatar = true;
      rawGazeSource = 'user_avatar';
    } else if (
      carouselLiveRef.shootingStarActive &&
      !walkingNow &&
      !isUserEngagedInChat &&
      !anim.isDrawing &&
      !anim.isNapping
    ) {
      _gazeWorldTuple[0] = carouselLiveRef.shootingStarPos[0];
      _gazeWorldTuple[1] = carouselLiveRef.shootingStarPos[1];
      _gazeWorldTuple[2] = carouselLiveRef.shootingStarPos[2];
      rawLookPoint = _gazeWorldTuple;
      immediateGaze = true;
      shouldLingerGaze = true;
      rawGazeSource = 'look_target';
    } else if (
      ballPursuitActive &&
      bTrack &&
      !walkingNow &&
      !isUserEngagedInChat &&
      !anim.isDrawing &&
      !anim.isNapping
    ) {
      _ballPursuitTuple[0] = bTrack[0];
      _ballPursuitTuple[1] = Math.max(0.24, bTrack[1]);
      _ballPursuitTuple[2] = bTrack[2];
      rawLookPoint = _ballPursuitTuple;
      immediateGaze = true;
      shouldLingerGaze = true;
      rawGazeSource = 'focus_target';
    } else if (!walkingNow && anim.butterflyFocusPos) {
      rawLookPoint = anim.butterflyFocusPos;
      rawGazeSource = 'butterfly';
    } else if (!walkingNow) {
      if (idleGazeQueueRef.current.length > 0) {
        const res = advanceGazeQueue(idleGazeQueueRef.current, idleGazeElapsedRef.current, dt);
        idleGazeElapsedRef.current = res.nextElapsed;
        if (res.active) {
          rawLookPoint = res.active.target;
          rawWaypointTilt = res.active.tilt ?? 0;
          rawGazeSource = 'survey';
        }
      } else {
        idleGlanceTimerRef.current -= dt;
        if (idleGlanceTimerRef.current <= 0) {
          idleGlanceTimerRef.current = carouselLiveRef.enabled
            ? 9.5 + Math.random() * 7.0
            : 2.6 + Math.random() * 3.8;
          const floorBridge = worldStore.canvases.floor;
          const floorHasInk = floorBridge ? floorBridge.hasInk() : false;
          const floorCentroid = floorHasInk ? floorBridge?.getInkCentroidWorld() ?? null : null;
          if (floorHasInk && Math.random() < 0.38) {
            idleGazeQueueRef.current = buildFloorScanSequence(
              floorCentroid ? floorCentroid[2] : 2.35,
              false,
            );
          } else {
            idleGazeQueueRef.current = buildWorldSurveySequence(
              storeState.props.map((p) => p.position),
              t + Math.random() * 10,
              floorCentroid,
            );
          }
          idleGazeElapsedRef.current = 0;
        }
      }
    }

    // Post-focus/mail gaze linger (1.15s soft hold on release) + deliberate camera-orbit notice
    _camPosTuple[0] = camera.position.x;
    _camPosTuple[1] = camera.position.y;
    _camPosTuple[2] = camera.position.z;
    const camAz = Math.atan2(
      camera.position.x - anim.position[0],
      camera.position.z - anim.position[2],
    );
    const gcIn = gazeContinuityInRef.current;
    gcIn.dt = dt;
    gcIn.cameraAzimuthRad = camAz;
    gcIn.cameraPos = _camPosTuple;
    gcIn.canNoticeCameraOrbit =
      !walkingNow &&
      !anim.isDrawing &&
      !anim.isNapping &&
      !anim.isWindingCarousel &&
      !anim.isSwingingNet &&
      avatarHugState.phase === 'none';
    gcIn.explicitTarget = rawLookPoint;
    gcIn.explicitTilt = rawWaypointTilt;
    gcIn.shouldLingerOnRelease = shouldLingerGaze || isUserEngagedInChat;
    const gazeCont = stepGazeContinuity(
      gazeContinuityRef.current,
      gcIn,
      gazeContinuityOutRef.current,
    );

    const hysteresisScale = 2.2 / Math.max(0.5, tune.senses.gazeLockHysteresisSec);
    const stabilizedGaze = stepGazeHysteresis(
      gazeHysteresisRef.current,
      gazeCont.target,
      gazeCont.tilt,
      dt * hysteresisScale,
      immediateGaze || walkingNow || gazeCont.isLingering || gazeCont.isNoticingCamera,
    );
    const activeLookPoint = stabilizedGaze.target;
    const waypointTilt = stabilizedGaze.tilt;

    const cursorTrackOn =
      storeState.settings.cursorTracking &&
      !activeLookPoint &&
      anim.gazeQueue.length === 0 &&
      !anim.isDrawing &&
      !walkingNow;
    const [pNdcX, pNdcY] = worldStore.pointerNdc;

    let targetHeadYaw = headLeadAngle;
    let targetHeadPitch = 0;
    let computedGazeX = 0;
    let computedGazeY = 0;

    // Sync bodyRoot transform & world matrix BEFORE world-to-local gaze math
    if (rootRef.current) {
      rootRef.current.position.set(
        anim.position[0],
        Math.max(0, sitLift),
        anim.position[2],
      );
      rootRef.current.rotation.y = headingRef.current + gestureSpin;
      rootRef.current.updateWorldMatrix(true, false);
    }

    // Sample Pout Turn-Away override first (if active & not walking)
    const poutSample = walkingNow
      ? (poutOutRef.current.active = false, poutOutRef.current)
      : samplePoutTurnAway(poutStateRef.current, dt, poutOutRef.current);

    if (poutSample.active) {
      headingRef.current = stepAngleSpring(
        bodyYawSpringRef.current,
        poutSample.targetBodyYaw,
        BODY_YAW_SPRING_STIFFNESS * 1.4,
        BODY_YAW_SPRING_DAMPING,
        dt,
      );
      targetHeadYaw = poutSample.targetHeadLocalYaw;
      computedGazeX = THREE.MathUtils.clamp(targetHeadYaw * 0.9, -0.85, 0.85);
    } else if (activeLookPoint && rootRef.current) {
      // Exact 3D world-to-local transform relative to bodyRoot and headPivot
      _localTarget.set(activeLookPoint[0], activeLookPoint[1], activeLookPoint[2]);
      rootRef.current.worldToLocal(_localTarget);
      computeLocalHeadLookAngles(_localTarget, miRig.headPivot.position, _localLookOut);

      // Body follow-through whenever |rawYaw| exceeds live bodyFollowThroughDeg or during active interaction
      const bodyFollowRad = (tune.bodyAudio.bodyFollowThroughDeg * Math.PI) / 180;
      if (
        !walkingNow &&
        !benchSeatedNow &&
        (Math.abs(_localLookOut.rawYaw) > bodyFollowRad ||
          isUserEngagedInChat ||
          anim.isDrawing ||
          anim.isWindingCarousel)
      ) {
        const worldAng = Math.atan2(
          activeLookPoint[0] - anim.position[0],
          activeLookPoint[2] - anim.position[2],
        );
        headingRef.current = stepAngleSpring(
          bodyYawSpringRef.current,
          worldAng,
          BODY_YAW_SPRING_STIFFNESS,
          BODY_YAW_SPRING_DAMPING,
          dt,
        );
        rootRef.current.rotation.y = headingRef.current + gestureSpin;
        rootRef.current.updateWorldMatrix(true, false);
        _localTarget.set(activeLookPoint[0], activeLookPoint[1], activeLookPoint[2]);
        rootRef.current.worldToLocal(_localTarget);
        computeLocalHeadLookAngles(_localTarget, miRig.headPivot.position, _localLookOut);
      } else if (!walkingNow) {
        bodyYawSpringRef.current.pos = headingRef.current;
      }

      targetHeadYaw = _localLookOut.targetHeadYaw;
      targetHeadPitch = _localLookOut.targetHeadPitch;
      computedGazeX = THREE.MathUtils.clamp(targetHeadYaw * 0.95, -0.96, 0.96);
      computedGazeY = THREE.MathUtils.clamp(targetHeadPitch * 0.92, -0.7, 0.88);
    } else if (cursorTrackOn || anim.neuralGazeFinger > 0.42) {
      const fingerBlend = cursorTrackOn
        ? Math.max(0.55, anim.neuralGazeFinger)
        : anim.neuralGazeFinger * 0.8;
      targetHeadYaw = THREE.MathUtils.clamp(
        targetHeadYaw + pNdcX * 0.46 * fingerBlend,
        -YUMI_HEAD_YAW_MAX_RAD,
        YUMI_HEAD_YAW_MAX_RAD,
      );
      targetHeadPitch = THREE.MathUtils.clamp(
        -pNdcY * 0.22 * fingerBlend,
        -YUMI_HEAD_PITCH_MAX_RAD,
        YUMI_HEAD_PITCH_MAX_RAD,
      );
      computedGazeX = THREE.MathUtils.clamp(pNdcX * 0.88 * fingerBlend, -0.88, 0.88);
      computedGazeY = THREE.MathUtils.clamp(-pNdcY * 0.65 * fingerBlend, -0.62, 0.62);
    } else if (!walkingNow) {
      // Keep bodyYawSpring synchronized when idle
      bodyYawSpringRef.current.pos = headingRef.current;
    }

    anim.facingAngle = headingRef.current;
    // Publish zero-GC live gaze telemetry for top-right Focus/Gaze HUD
    anim.liveGazeHeadYaw = headingRef.current + targetHeadYaw;
    if (anim.isNapping) {
      anim.liveGazeSource = 'nap';
    } else if (poutSample.active) {
      anim.liveGazeSource = 'pout_away';
    } else if (anim.isDrawing) {
      anim.liveGazeSource = 'drawing';
    } else if (anim.isWindingCarousel) {
      anim.liveGazeSource = 'carousel';
    } else if (anim.isSwingingNet) {
      anim.liveGazeSource = 'butterfly';
    } else if (gazeCont.isNoticingCamera) {
      anim.liveGazeSource = 'user_camera';
    } else if (rawGazeSource !== 'idle') {
      anim.liveGazeSource = rawGazeSource;
    } else if (cursorTrackOn && (Math.abs(pNdcX) > 0.04 || Math.abs(pNdcY) > 0.04)) {
      anim.liveGazeSource = 'cursor';
    } else {
      anim.liveGazeSource = 'idle';
    }
    if (activeLookPoint) {
      anim.liveGazeWorldX = activeLookPoint[0];
      anim.liveGazeWorldY = activeLookPoint[1];
      anim.liveGazeWorldZ = activeLookPoint[2];
    } else if (walkingNow) {
      anim.liveGazeWorldX = anim.targetPosition[0];
      anim.liveGazeWorldY = 0.72;
      anim.liveGazeWorldZ = anim.targetPosition[2];
    } else {
      const lookYaw = headingRef.current + targetHeadYaw;
      anim.liveGazeWorldX = anim.position[0] + Math.sin(lookYaw) * 2.4;
      anim.liveGazeWorldY = 0.92;
      anim.liveGazeWorldZ = anim.position[2] + Math.cos(lookYaw) * 2.4;
    }
    if (rootRef.current) {
      rootRef.current.position.set(
        anim.position[0],
        Math.max(0, sitLift),
        anim.position[2],
      );
      rootRef.current.rotation.y = headingRef.current + gestureSpin;
      rootRef.current.rotation.z = walkingNow ? bankRollSpringRef.current.value : bankRollSpringRef.current.value * 0.25;
    }

    const rigHeadYaw = safeNum(rig.headYawOffset, 0, -0.45, 0.45);
    const rigHeadPitch = safeNum(rig.headPitchOffset, 0, -0.3, 0.35);
    const rigHeadRoll = safeNum(rig.headTiltRollZ, 0, -0.32, 0.32);
    const rigEyeDartX = safeNum(rig.eyeDartX, 0, -0.85, 0.85);
    const rigEyeDartY = safeNum(rig.eyeDartY, 0, -0.65, 0.65);
    const gazeAvoid = safeNum(rig.gazeAvoidance, 0, 0, 1);

    // Only apply ambient MoE head/eye wander when NOT locked onto an exact 3D focus point
    const wanderScale = isUserEngagedInChat ? 0.0 : carouselLiveRef.enabled ? 0.28 : 0.85;
    if (!anim.isDrawing && !activeLookPoint && wanderScale > 0.01) {
      targetHeadYaw = THREE.MathUtils.clamp(
        targetHeadYaw + rigHeadYaw * wanderScale,
        -HEAD_YAW_CLAMP_RAD,
        HEAD_YAW_CLAMP_RAD,
      );
      targetHeadPitch = THREE.MathUtils.clamp(
        targetHeadPitch + rigHeadPitch * wanderScale,
        HEAD_PITCH_MIN_RAD,
        HEAD_PITCH_MAX_RAD,
      );
      computedGazeX = THREE.MathUtils.clamp(computedGazeX + rigEyeDartX * wanderScale * 0.86, -0.96, 0.96);
      computedGazeY = THREE.MathUtils.clamp(computedGazeY + rigEyeDartY * wanderScale * 0.8, -0.8, 0.88);
    }

    if (gazeAvoid > 0.32 && !anim.isDrawing && !activeLookPoint) {
      const shyStrength = (gazeAvoid - 0.32) / 0.68;
      targetHeadYaw = THREE.MathUtils.clamp(
        targetHeadYaw + shyStrength * 0.28,
        -HEAD_YAW_CLAMP_RAD,
        HEAD_YAW_CLAMP_RAD,
      );
      targetHeadPitch = THREE.MathUtils.clamp(
        targetHeadPitch + shyStrength * 0.18,
        HEAD_PITCH_MIN_RAD,
        HEAD_PITCH_MAX_RAD,
      );
      computedGazeX = THREE.MathUtils.clamp(computedGazeX + shyStrength * 0.44, -0.96, 0.96);
      computedGazeY = THREE.MathUtils.clamp(computedGazeY + shyStrength * 0.36, -0.8, 0.88);
    }

    // Context-Unique Weighted Head Tilts & Attentive Torso Leans (unique tilt & lean for every situation!)
    if (isUserEngagedInChat && !prevChatEngagedRef.current) {
      // Fresh gentle tilt direction each time a conversation starts so listening feels personal!
      chatTiltSignRef.current = Math.random() < 0.5 ? 1 : -1;
    }
    prevChatEngagedRef.current = isUserEngagedInChat;

    const focusId = anim.focusTarget?.id?.toLowerCase() ?? '';
    const isMirrorFocus = focusId.includes('mirror');
    const isFloorPropFocus =
      focusId.includes('ball') ||
      focusId.includes('block') ||
      focusId.includes('cup') ||
      focusId.includes('shell') ||
      focusId.includes('tic') ||
      focusId.includes('garden') ||
      focusId.includes('flower') ||
      focusId.includes('carousel');
    const isTallFocus =
      focusId.includes('tree') ||
      focusId.includes('pine') ||
      focusId.includes('butterfl') ||
      focusId.includes('mailbox') ||
      focusId.includes('sky');

    let contextTiltRad = 0;
    let contextLeanFwd = 0;
    let contextLeanSide = 0;

    if (isMirrorFocus && !walkingNow) {
      // Ep 11 Mirror Test: deep alternating quizzical tilt (slowly switches side every ~3.6s as if testing reflection!)
      const mirrorSide = Math.sin(t * 0.85) >= 0 ? 1 : -1;
      contextTiltRad = mirrorSide * 0.22;
      contextLeanFwd = 0.075;
      contextLeanSide = -mirrorSide * 0.032;
    } else if (isUserEngagedInChat && !anim.isDrawing && !anim.isNapping) {
      // Warm attentive listening lean + steady personal head tilt while talking/typing
      contextTiltRad = chatTiltSignRef.current * 0.095;
      contextLeanFwd = 0.052;
      contextLeanSide = -chatTiltSignRef.current * 0.022;
    } else if (isFloorPropFocus && !walkingNow) {
      // Peering down curiously at a small prop on the disc
      contextTiltRad = 0.155;
      contextLeanFwd = 0.088;
      contextLeanSide = -0.025;
    } else if (isTallFocus && !walkingNow) {
      // Wonder tilt looking up at pine tree / butterflies / mailbox
      contextTiltRad = -0.135;
      contextLeanFwd = -0.042;
      contextLeanSide = 0.028;
    } else if (musicPlayingNow && !walkingNow) {
      // Dreamy slow weighted sway-tilt listening to Carousel 01
      const waltzPulse = Math.sin(t * 1.65);
      contextTiltRad = waltzPulse * 0.145;
      contextLeanSide = -waltzPulse * 0.038;
      contextLeanFwd = 0.022;
    }

    // Emotion-weighted head tilt & torso lean overlays (synced 1:1 with live Brain Observatory mood!)
    let moodTilt = contextTiltRad;
    if (mood === 'confused' || domEmotion === 'curious') {
      moodTilt += contextTiltRad === 0 ? 0.165 : 0.04;
      contextLeanFwd += 0.038;
    } else if (mood === 'smug' || domEmotion === 'smug' || domEmotion === 'mischievous') {
      moodTilt = -0.115;
      contextLeanSide += 0.052;
      contextLeanFwd -= 0.03;
    } else if (mood === 'annoyed' || domEmotion === 'pouty' || domEmotion === 'sulky') {
      moodTilt = -0.135;
      contextLeanSide -= 0.042;
      contextLeanFwd += 0.032;
    } else if (mood === 'sad' || domEmotion === 'lonely' || domEmotion === 'wistful') {
      moodTilt = 0.125;
      contextLeanFwd += 0.068;
      contextLeanSide -= 0.024;
    } else if (mood === 'surprised' || domEmotion === 'startled') {
      moodTilt = 0.11;
      contextLeanFwd -= 0.078;
    }

    const moodPitch =
      anim.isDrawing && anim.drawingCanvas === 'floor'
        ? 0.34
        : anim.isDrawing && anim.drawingCanvas === 'easel'
          ? 0.08
          : anim.isNapping
            ? 0.26 + sampleAperiodicWave(t, 3.2) * 0.03
            : mood === 'sad' || domEmotion === 'lonely' || domEmotion === 'wistful'
              ? 0.135
              : mood === 'annoyed' || domEmotion === 'pouty' || domEmotion === 'sulky'
                ? 0.095
                : mood === 'smug' || domEmotion === 'smug'
                  ? -0.065
                  : mood === 'sleepy' || domEmotion === 'sleepy_drowsy'
                    ? 0.18 + sampleAperiodicWave(t, 4.4) * 0.045
                    : 0;

    const nowPerfMs = performance.now();
    const nowWallMs = Date.now();

    // Zero-GC Phase 4 embodied presence: listening posture, winter snowflake catch, ball recoil
    const listeningOut = stepListeningBodyLanguage(
      listeningBodyRef.current,
      Boolean(anim.chatFocused),
      anim.userTypingAt ?? 0,
      nowPerfMs,
      walkingNow || anim.isDrawing || anim.isNapping,
      dt,
      listeningOutRef.current,
    );
    const canCatchWinterSnow =
      carouselLiveRef.enabled &&
      carouselLiveRef.era === 'ep12_winter' &&
      !walkingNow &&
      !isUserEngagedInChat &&
      !anim.isDrawing &&
      !anim.isNapping &&
      !anim.isSitting &&
      carouselLiveRef.carriedObject === 'none';
    const snowOut = stepSnowflakeCatchGesture(
      snowCatchRef.current,
      canCatchWinterSnow,
      dt,
      snowCatchOutRef.current,
    );
    const bPosNow = anim.ballWorldPos;
    const ballRecoilOut = stepBallProximityRecoil(
      ballRecoilRef.current,
      anim.position[0],
      anim.position[2],
      bPosNow ? bPosNow[0] : 99,
      bPosNow ? bPosNow[2] : 99,
      carouselLiveRef.carriedObject === 'ball',
      nowPerfMs,
      dt,
      ballRecoilOutRef.current,
    );
    if (ballRecoilOut.justTriggered && !isUserEngagedInChat && !anim.isDrawing) {
      worldStore.triggerTimedReaction('startled_pinprick', 1100, 'exclaim');
    }
    contextLeanFwd += listeningOut.leanFwdRad;

    // Live "Thinking" tell (gentle ±9° roll, +4° upward pitch, eyes up-and-away, subtle weight shift & hand fidget)
    const thinkingOut = stepThinkingTell(
      thinkingTellRef.current,
      storeState.isThinking,
      anim.isTypingSpeech,
      dt,
      thinkingOutRef.current,
    );

    // User proximity & facing check (zero allocations) for Shy Gaze Aversion & Post-Drawing Vulnerability
    const avatarOnLive = tune.avatar.avatarEnabled && userAvatarState.active;
    const userPosX = avatarOnLive ? userAvatarState.x : camera.position.x;
    const userPosZ = avatarOnLive ? userAvatarState.z : camera.position.z;
    const toUserDx = userPosX - anim.position[0];
    const toUserDz = userPosZ - anim.position[2];
    const userDistM = Math.hypot(toUserDx, toUserDz);
    const miFwdX = Math.sin(headingRef.current);
    const miFwdZ = Math.cos(headingRef.current);
    const userInFront =
      userDistM > 0.05 && (toUserDx * miFwdX + toUserDz * miFwdZ) / userDistM > 0.35;

    const isIdleStandingNow =
      !walkingNow &&
      !anim.isMoving &&
      !isKeyWalking &&
      !seatedNow &&
      !anim.isDrawing &&
      !anim.isNapping &&
      !anim.isWindingCarousel &&
      !anim.isSwingingNet &&
      !anim.isCrouching &&
      avatarHugState.phase === 'none';

    const hasActiveChatOrReactionNow =
      isUserEngagedInChat ||
      nowPerfMs < anim.bonkedUntil ||
      nowPerfMs < anim.pokeReactionUntil ||
      nowPerfMs < anim.caressEmotionUntil ||
      nowPerfMs < anim.startledUntil ||
      Boolean(anim.reactionEmotion && nowPerfMs < anim.reactionExpiresAt);

    // Shy Gaze Aversion (sustained close stare within 2.2m -> avert 1.4–2.4s -> peek_back 0.7–1.2s)
    const sgIn = shyGazeInRef.current;
    sgIn.dt = dt;
    sgIn.userDistM = userDistM;
    sgIn.userInFront = userInFront;
    sgIn.isIdleStanding = isIdleStandingNow;
    sgIn.isWalking = walkingNow;
    sgIn.isHugging = avatarHugState.phase !== 'none';
    sgIn.shyness = shynessLive;
    sgIn.isBlushing = smoothFaceRef.current.blushIntensity >= 0.45;
    sgIn.hasActiveChatReaction = hasActiveChatOrReactionNow;
    const shyOut = stepShyGazeAversion(shyGazeRef.current, sgIn, shyGazeOutRef.current);

    // Post-Easel Drawing Vulnerability (within 45s after easel sketch, <= 2.0m of easel, user <= 2.4m)
    const pdIn = postDrawInRef.current;
    pdIn.nowMs = nowWallMs;
    pdIn.lastEaselDrawCompletedAtMs = miAutonomousLife.getLastEaselDrawCompletedAtMs();
    pdIn.miDistToEaselM = Math.hypot(
      anim.position[0] - LANDMARKS.easelFront.x,
      anim.position[2] - LANDMARKS.easelFront.z,
    );
    pdIn.userDistToMiM = userDistM;
    pdIn.isIdleStanding = isIdleStandingNow;
    pdIn.hasActiveChatReaction = hasActiveChatOrReactionNow;
    pdIn.elapsedSec = t;
    const postDrawOut = evaluatePostDrawingVulnerability(pdIn, postDrawOutRef.current);

    // Irregular 4.5–9.0s Idle Fidgets & Peripheral Glances (never interrupts chat or actions)
    const ifIn = idleFidgetInRef.current;
    ifIn.dt = dt;
    ifIn.canRun =
      isIdleStandingNow &&
      !hasActiveChatOrReactionNow &&
      shyOut.phase === 'watching' &&
      !postDrawOut.active;
    ifIn.isTwilightOrShyOrLonely = isTwilightLive || shynessLive >= 0.45 || lonelinessLive >= 0.45;
    ifIn.propCount = storeState.props.length;
    const idleFidget = stepIdleFidgetScheduler(idleFidgetRef.current, ifIn, idleFidgetOutRef.current);

    // Peripheral glance toward a nearby dynamic prop (eyes + 35% head turn) or post-drawing peek
    let peripheralEyeYawBias = 0;
    let peripheralEyePitchBias = 0;
    if (idleFidget.peripheralGlanceActive && rootRef.current && storeState.props.length > 0) {
      const propIdx = idleFidget.peripheralGlancePropIndex % storeState.props.length;
      const targetProp = storeState.props[propIdx];
      if (targetProp) {
        _peripheralGlanceTuple[0] = targetProp.position[0];
        _peripheralGlanceTuple[1] = Math.max(0.42, targetProp.position[1] + 0.32);
        _peripheralGlanceTuple[2] = targetProp.position[2];
        _localTarget.set(_peripheralGlanceTuple[0], _peripheralGlanceTuple[1], _peripheralGlanceTuple[2]);
        rootRef.current.worldToLocal(_localTarget);
        computeLocalHeadLookAngles(_localTarget, miRig.headPivot.position, _peripheralLookOut);
        targetHeadYaw = THREE.MathUtils.clamp(
          targetHeadYaw + _peripheralLookOut.targetHeadYaw * idleFidget.peripheralGlanceHeadWeight,
          -HEAD_YAW_CLAMP_RAD,
          HEAD_YAW_CLAMP_RAD,
        );
        targetHeadPitch = THREE.MathUtils.clamp(
          targetHeadPitch + _peripheralLookOut.targetHeadPitch * idleFidget.peripheralGlanceHeadWeight,
          HEAD_PITCH_MIN_RAD,
          HEAD_PITCH_MAX_RAD,
        );
        peripheralEyeYawBias = _peripheralLookOut.targetHeadYaw * (1 - idleFidget.peripheralGlanceHeadWeight);
        peripheralEyePitchBias = _peripheralLookOut.targetHeadPitch * (1 - idleFidget.peripheralGlanceHeadWeight);
      }
    } else if (postDrawOut.active && rootRef.current && !postDrawOut.peekAtUser) {
      // Gently peek back at her fresh easel drawing
      _localTarget.set(_easelLookTuple[0], _easelLookTuple[1], _easelLookTuple[2]);
      rootRef.current.worldToLocal(_localTarget);
      computeLocalHeadLookAngles(_localTarget, miRig.headPivot.position, _peripheralLookOut);
      targetHeadYaw = THREE.MathUtils.clamp(
        _peripheralLookOut.targetHeadYaw * 0.55,
        -HEAD_YAW_CLAMP_RAD,
        HEAD_YAW_CLAMP_RAD,
      );
      targetHeadPitch = THREE.MathUtils.clamp(
        _peripheralLookOut.targetHeadPitch * 0.55,
        HEAD_PITCH_MIN_RAD,
        HEAD_PITCH_MAX_RAD,
      );
      peripheralEyeYawBias = _peripheralLookOut.targetHeadYaw * 0.45;
      peripheralEyePitchBias = _peripheralLookOut.targetHeadPitch * 0.45;
    }

    const caressLeanRemMs = Math.max(0, anim.caressLeanUntil - nowPerfMs);
    const caressLeanRoll =
      caressLeanRemMs > 0
        ? anim.caressLeanDir * 0.16 * Math.min(1, caressLeanRemMs / 280)
        : 0;
    const fidgetCalmScale = isUserEngagedInChat ? 0.0 : carouselLiveRef.enabled ? 0.25 : 1.0;
    const microLean = sampleMicroShift(t, 1.4) * fidgetCalmScale;
    const targetHeadRoll = THREE.MathUtils.clamp(
      moodTilt +
        thinkingOut.headRollRad +
        snowOut.headRollRad +
        gestureTilt +
        waypointTilt +
        caressLeanRoll +
        microLean * 0.035 +
        rigHeadRoll * fidgetCalmScale,
      -0.45,
      0.45,
    );
    const hasPitchOverride =
      anim.headPitchOverride !== null && nowPerfMs < anim.headPitchOverrideUntil;
    if (anim.headPitchOverride !== null && !hasPitchOverride) {
      anim.headPitchOverride = null;
    }
    const extraChinPitch =
      smMood.baselineChinDipRad +
      shyOut.chinDipPitchRad +
      postDrawOut.chinDipRad +
      thinkingOut.headPitchRad +
      listeningOut.nodPitchRad +
      snowOut.headPitchUpRad +
      ballRecoilOut.pitchDownRad;
    const clampedPitch = hasPitchOverride
      ? THREE.MathUtils.clamp(anim.headPitchOverride!, HEAD_PITCH_MIN_RAD, 0.52)
      : activeLookPoint
        ? THREE.MathUtils.clamp(targetHeadPitch + extraChinPitch, HEAD_PITCH_MIN_RAD, 0.52)
        : THREE.MathUtils.clamp(
            targetHeadPitch + moodPitch + extraChinPitch,
            HEAD_PITCH_MIN_RAD,
            0.52,
          );

    // Eyes-First Saccades (fast eye spring leading head by ~120–180ms + slow torso follow)
    const totalEyeYawBias =
      shyOut.eyeYawOffsetRad +
      thinkingOut.eyeYawBiasRad +
      walkPolish.sideGlanceYawRad +
      peripheralEyeYawBias;
    const totalEyePitchBias =
      shyOut.eyePitchOffsetRad + thinkingOut.eyePitchBiasRad + peripheralEyePitchBias;
    const eyesFirstOut = stepEyesFirstGaze(
      eyesFirstGazeRef.current,
      targetHeadYaw,
      clampedPitch,
      dt,
      smMood.springStiffnessScale,
      smMood.springDampingScale,
      totalEyeYawBias,
      totalEyePitchBias,
      eyesFirstOutRef.current,
    );

    // Subtle body weight shift / toe-sway roll overlay when idle
    if (rootRef.current) {
      const idleRollOverlay =
        (walkingNow ? bankRollSpringRef.current.value : bankRollSpringRef.current.value * 0.25) +
        thinkingOut.torsoShiftRollRad +
        (idleFidget.weightShiftRollRad + idleFidget.toeSwayPhase * 0.022) * fidgetCalmScale;
      rootRef.current.rotation.z = idleRollOverlay;
    }

    const effectiveGazeX = THREE.MathUtils.clamp(
      computedGazeX * 0.35 + eyesFirstOut.eyeGazeX * 0.78,
      -1,
      1,
    );
    const effectiveGazeY = hasPitchOverride
      ? THREE.MathUtils.clamp(-anim.headPitchOverride! * 0.9, -0.45, 0.45)
      : THREE.MathUtils.clamp(computedGazeY * 0.35 + eyesFirstOut.eyeGazeY * 0.78, -0.88, 0.92);

    idleGlanceCurrentRef.current[0] = THREE.MathUtils.damp(
      idleGlanceCurrentRef.current[0],
      effectiveGazeX,
      55.0,
      dt,
    );
    idleGlanceCurrentRef.current[1] = THREE.MathUtils.damp(
      idleGlanceCurrentRef.current[1],
      effectiveGazeY,
      55.0,
      dt,
    );

    const speakOpen = computeSpeakOpenPulse(
      anim.isTypingSpeech,
      anim.speechChar,
      anim.speechCharIndex,
    );
    const manualOverride = anim.manualEmotionOverride;
    const manualChanged = manualOverride !== prevManualOverrideRef.current;
    prevManualOverrideRef.current = manualOverride;

    // 5. Strict 2-Tier Expression Priority Stack (zero allocations, zero setState)
    const isCarryingCarouselObjNow =
      carouselLiveRef.enabled &&
      (carouselLiveRef.carriedObject !== 'none' || storeState.portableLanternCarried);
    const activeHeldProp = anim.isDrawing
      ? 'brush'
      : isCarryingCarouselObjNow
        ? 'none'
        : (storeState.mailboxOpen || (carouselLiveRef.enabled && carouselLiveRef.hasActiveMail)) &&
            anim.heldProp === 'none'
          ? 'letter'
          : anim.heldProp === 'letter' &&
              carouselLiveRef.enabled &&
              !carouselLiveRef.hasActiveMail &&
              !storeState.mailboxOpen
            ? 'none'
            : anim.heldProp;
    const isBonkedNow = nowPerfMs < anim.bonkedUntil;
    const isPokeReactionNow = nowPerfMs < anim.pokeReactionUntil;
    const isCaressReactionNow = !isPokeReactionNow && nowPerfMs < anim.caressEmotionUntil;
    const isCaressHeartActive = isCaressReactionNow && nowPerfMs < anim.caressHeartUntil;
    const isHeartsSuppressed = isPokeReactionNow || nowPerfMs < anim.suppressHeartsUntil;
    const isStartledNow = nowPerfMs < anim.startledUntil;
    const isSpeechOpenNow = storeState.speechVisible || anim.isTypingSpeech;
    const isQuestionEmoteNow = !isSpeechOpenNow && nowPerfMs < anim.questionEmoteUntil;
    const isWatchingButterflyNow =
      anim.butterflyPerchOnMi !== 'none' ||
      anim.butterflyFocusPos !== null ||
      Boolean(anim.focusTarget && anim.focusTarget.id.includes('butterfly'));
    const isInspectingNow =
      anim.isWatchingDrawing ||
      anim.isCrouching ||
      Boolean(anim.focusTarget && !walkingNow && anim.focusTarget.id !== 'sky') ||
      Boolean(anim.lookTarget && !walkingNow && (mood === 'curious' || storeState.mailboxOpen));
    const energyLive = miBrainRuntime.getEnergyLevel();
    const dreamyLive = moeWeightsLive[4] ?? 0.15;
    // Never force sleep expression solely from real-world wall clock when she isn't genuinely dreamy/low-energy!
    const isLateNightLowEnergy = carouselLiveRef.enabled
      ? carouselLiveRef.era === 'twilight' && (energyLive < 0.28 || dreamyLive >= 0.38)
      : (anim.circadianHour >= 22.0 || anim.circadianHour < 5.5) &&
        anim.ambientLightLevel < 0.35 &&
        energyLive < 0.42;
    const isHurryingNow = walkingNow && walkSpeed > 2.35;

    // 1:1 Single-Source-of-Truth Emotion Sync between Brain Observatory (`domEmotion`) and 3D Face!
    // Prevents Brain Observatory showing "lonely" / "pouty" while her face smiles, AND never forces
    // closed sleeping eyes unless she is genuinely napping or very dreamy/low-energy!
    const brainMoodSyncPreset: MiExpressionPresetId | null =
      carouselLiveRef.enabled && carouselLiveRef.era === 'white_void'
        ? 'lonely_wistful'
        : domEmotion === 'lonely' || domEmotion === 'wistful' || domEmotion === 'sad'
          ? 'lonely_wistful'
          : domEmotion === 'melancholy'
            ? 'gloomy_shadow'
            : domEmotion === 'nostalgic'
              ? 'daydreaming'
              : domEmotion === 'sulky'
                ? 'huffy_glare'
                : domEmotion === 'tsundere'
                  ? 'tsundere_avert'
                  : domEmotion === 'pouty'
                    ? 'pouty_cheeks'
                    : domEmotion === 'sleepy_drowsy' &&
                        (anim.isNapping || energyLive < 0.30 || dreamyLive >= 0.38)
                      ? anim.isNapping
                        ? 'sleepy_heavy'
                        : 'daydreaming'
                      : domEmotion === 'shy' || domEmotion === 'bashful_flustered'
                        ? 'shy_avert'
                        : domEmotion === 'smug' || domEmotion === 'mischievous'
                          ? 'smug_cat'
                          : domEmotion === 'playful_cheeky'
                            ? 'cheeky_blep'
                            : domEmotion === 'proud'
                              ? 'proud_puff'
                              : domEmotion === 'giggling'
                                ? 'giggling_squint'
                                : domEmotion === 'affectionate'
                                  ? 'adore_brief'
                                  : domEmotion === 'relieved'
                                    ? 'cozy_warm'
                                    : domEmotion === 'serene'
                                      ? 'zen_peaceful'
                                      : domEmotion === 'skeptical'
                                        ? 'skeptical_squint'
                                        : domEmotion === 'vulnerable_teary'
                                          ? 'touched_teary'
                                          : domEmotion === 'starry_eyed'
                                            ? 'fascinated_sparkle'
                                            : null;

    const restingBase: MiExpressionPresetId = anim.isNapping
      ? 'sleepy_heavy'
      : anim.isDrawing || storeState.isThinking
        ? 'listening_intently'
        : isWatchingButterflyNow || isInspectingNow || anim.isSwingingNet || anim.isWindingCarousel
          ? 'curious_headtilt'
          : isLateNightLowEnergy
            ? 'daydreaming'
            : brainMoodSyncPreset ?? 'neutral';

    // Tick two-tier emotional continuity engine (Layer A acute + Layer B lingering grudge/afterglow + anti-jitter dwell)
    const emoRes = miEmotionState.tick(
      dt,
      Date.now(),
      restingBase,
      isLateNightLowEnergy,
      emotionResRef.current,
    );

    const rawLingering =
      emoRes.layer === 'lingering' || emoRes.layer === 'acute' ? emoRes.preset : null;
    const isBrainLowOrNegative =
      brainMoodSyncPreset === 'lonely_wistful' ||
      brainMoodSyncPreset === 'pouty_cheeks' ||
      brainMoodSyncPreset === 'huffy_glare' ||
      brainMoodSyncPreset === 'sleepy_heavy';
    const isStaleWarmLingering =
      rawLingering === 'gentle_smile' ||
      rawLingering === 'soft_content' ||
      rawLingering === 'beaming_joy' ||
      rawLingering === 'adore_brief' ||
      rawLingering === 'cozy_warm';
    const syncedLingering =
      isBrainLowOrNegative && (!rawLingering || isStaleWarmLingering)
        ? brainMoodSyncPreset
        : rawLingering ?? brainMoodSyncPreset;

    const epIn = exprPriorityInRef.current;
    epIn.nowMs = nowPerfMs;
    epIn.manualOverride = manualOverride;
    epIn.isBonkedNow = isBonkedNow;
    epIn.isStartleFlashNow = startleOut.isStartleFlashNow;
    epIn.isPokeReactionNow = isPokeReactionNow;
    epIn.pokeEmotionKind = anim.pokeEmotionKind;
    epIn.pokeEmoteKind = anim.pokeEmoteKind;
    epIn.isCaressReactionNow = isCaressReactionNow;
    epIn.caressEmotionKind = anim.caressEmotionKind;
    epIn.isCaressHeartActive = isCaressHeartActive;
    epIn.isStartledNow = isStartledNow;
    epIn.reactionEmotion = anim.reactionEmotion;
    epIn.reactionExpiresAt = anim.reactionExpiresAt;
    epIn.reactionEmoteGlyph = anim.reactionEmoteGlyph;
    epIn.isQuestionEmoteNow = isQuestionEmoteNow;
    epIn.showEmoteGlyphs = storeState.settings.showEmoteGlyphs;
    epIn.lingeringEmotion = syncedLingering;
    epIn.microExpression =
      shyOut.requestShyMicroExpression || postDrawOut.requestShyMicroExpression ? 'shy' : null;
    epIn.isNapping = anim.isNapping;
    epIn.isDrawing = anim.isDrawing;
    epIn.isThinking = storeState.isThinking;
    epIn.isWindingCarousel = anim.isWindingCarousel;
    epIn.isSwingingNet = anim.isSwingingNet;
    epIn.isWatchingButterfly = isWatchingButterflyNow;
    epIn.isWatchingDrawing = anim.isWatchingDrawing;
    epIn.isInspecting = isInspectingNow;
    epIn.isLateNightLowEnergy = isLateNightLowEnergy;
    epIn.isWalking = walkingNow;

    const exprPriority = resolveExpressionPriority(epIn, exprPriorityOutRef.current);
    if (exprPriority.reactionExpired) {
      anim.reactionEmotion = null;
      anim.reactionExpiresAt = 0;
      anim.reactionEmoteGlyph = null;
      anim.reactionHandPose = null;
    }
    const exitedReaction =
      prevExprTierRef.current === 'reaction' && exprPriority.tier === 'resting';
    prevExprTierRef.current = exprPriority.tier;

    const minDwellSec = tune.brain.minDwellHysteresisSec ?? 2.4;
    const transition = stepEmotionTransition(
      emotionTransitionRef.current,
      exprPriority.emotion,
      dt,
      exprPriority.immediate || manualChanged || exprPriority.reactionExpired || exitedReaction,
      minDwellSec,
    );
    const liveEmotion = transition.emotion;
    anim.liveRigEmotion = liveEmotion;

    // Publish 100% synced live nuanced emotion (Status Card = Brain Observatory = 3D Face!)
    const affect4D = miBrainRuntime.getAffective4DRef();
    const syncedMood = miEmotionState.publishLiveSyncedMood({
      facePreset: liveEmotion,
      brainDominant: domEmotion,
      brainSecondary: miBrainRuntime.getSecondaryEmotion(),
      attitude: miBrainRuntime.getAttitudeStance(),
      rawLayer: exprPriority.tier === 'reaction' ? 'acute' : emoRes.layer,
      arousal: affect4D.arousal,
      valence: affect4D.valence,
      nowMs: Date.now(),
    });

    if (manualOverride && manualChanged) {
      miRig.triggerPop(0.05);
    }

    const faceTargets = resolveRigFaceChannels({
      emotion: liveEmotion,
      manualOverride: Boolean(manualOverride) || exprPriority.tier === 'reaction',
      isTypingSpeech: anim.isTypingSpeech,
      isNapping: anim.isNapping,
      rawExpr: expr,
    });

    const smoothNorm = tune.brain.emotionTransitionSmoothing ?? 0.55;
    const faceDamp = emoRes.isSharpFlinch
      ? 20.0
      : exprPriority.tier === 'reaction'
        ? 11.5 - smoothNorm * 3.5
        : 8.5 - smoothNorm * 2.8;
    const sf = smoothFaceRef.current;
    sf.eyelidDroop = THREE.MathUtils.damp(sf.eyelidDroop, faceTargets.eyelidDroop, faceDamp, dt);
    sf.eyeSquintHappy = THREE.MathUtils.damp(
      sf.eyeSquintHappy,
      faceTargets.eyeSquintHappy,
      faceDamp,
      dt,
    );
    sf.browTilt = THREE.MathUtils.damp(sf.browTilt, faceTargets.browTilt, faceDamp, dt);
    sf.mouthCurve = THREE.MathUtils.damp(sf.mouthCurve, faceTargets.mouthCurve, faceDamp, dt);
    sf.blushIntensity = THREE.MathUtils.damp(
      sf.blushIntensity,
      faceTargets.blushIntensity,
      faceDamp,
      dt,
    );
    sf.blinkRateScale = THREE.MathUtils.damp(
      sf.blinkRateScale,
      faceTargets.blinkRateScale,
      faceDamp,
      dt,
    );

    const wantStormCloud = exprPriority.wantStormCloud;
    const emoteOverride = exprPriority.emoteOverride;

    const emoteTriggerSeq =
      anim.hopTriggerSeq +
      anim.questionEmoteSeq +
      anim.pokeReactionSeq +
      anim.caressSquishSeq +
      heartBurstSeq +
      Math.floor(anim.gestureStartedAt / 100);

    // 5b. Step Continuous Asymmetric 28-Channel Expression Rig (ZERO per-frame allocations!)
    let poseOverride: MiHandPoseId | null = null;
    const activeHugPhase = avatarHugState.phase;
    if (activeHugPhase === 'embrace' || miAgencyEngine.isOfferingHug()) {
      poseOverride = 'hands_hug_embrace';
    } else if (activeHugPhase === 'embrace_resist') {
      poseOverride = 'hands_shy_fidget';
    } else if (waveAmount > 0) {
      poseOverride = 'hands_wave_greet';
    } else if (shrugAmount > 0.1) {
      poseOverride = 'hands_shrug_idk';
    } else if (isPokeReactionNow) {
      poseOverride = anim.pokeHandPose;
    } else if (isCaressReactionNow) {
      poseOverride = anim.caressHandPose;
    } else if (exprPriority.tier === 'reaction' && !manualOverride && anim.reactionHandPose) {
      poseOverride = anim.reactionHandPose;
    } else if (!manualOverride && emoRes.layer === 'lingering' && emoRes.handPose) {
      poseOverride = emoRes.handPose;
    }

    const rIn = exprRigInputRef.current;
    rIn.dt = dt;
    rIn.elapsed = t;
    rIn.baseExpression = emoRes.layer === 'lingering' ? emoRes.preset : restingBase;
    rIn.primaryReaction =
      activeHugPhase !== 'none' && avatarHugState.activeExpression
        ? avatarHugState.activeExpression
        : exprPriority.tier === 'reaction'
          ? exprPriority.emotion
          : null;
    // Resolve exact live secondary emotional undertone (manual override > emotional-continuity blend > preset pair)
    const livePair = mapPresetToEmotionPair(
      exprPriority.tier === 'reaction' ? exprPriority.emotion : (emoRes.layer === 'lingering' ? emoRes.preset : restingBase),
      domEmotion,
      miBrainRuntime.getSecondaryEmotion(),
      miEmotionState.getGrudgeScore(),
    );
    const activeSecondaryTint = anim.manualSecondaryEmotion
      ? anim.manualSecondaryEmotion
      : emoRes.secondaryTint ?? livePair.secondaryPreset;
    const activeSecondaryWeight = anim.manualSecondaryEmotion
      ? 0.45
      : emoRes.secondaryTint
        ? emoRes.secondaryWeight
        : livePair.secondaryWeight;

    rIn.secondaryTint = activeSecondaryTint;
    rIn.secondaryWeight = activeSecondaryTint ? activeSecondaryWeight : 0;
    rIn.moeWeights = miBrainRuntime.getExpertWeightsRef();
    rIn.gazeX = idleGlanceCurrentRef.current[0];
    rIn.gazeY = idleGlanceCurrentRef.current[1];
    rIn.isWalking = walkingNow;
    rIn.isInspecting = isInspectingNow;
    rIn.isThinking = storeState.isThinking;
    rIn.isNapping = anim.isNapping;
    rIn.isLateNight = isLateNightLowEnergy;
    rIn.isSpeaking = anim.isTypingSpeech;
    rIn.speechChar = anim.speechChar;
    rIn.speechCharIndex = anim.speechCharIndex;
    rIn.expressionIntensity = tune.bodyAudio.expressionIntensity;
    rIn.asymmetricBrowsEyes = tune.bodyAudio.asymmetricBrowsEyes;
    rIn.idleMicroHabitsFreq = tune.bodyAudio.idleMicroHabitsFreq;
    rIn.speechLipSyncEnabled = tune.bodyAudio.speechLipSyncEnabled;
    rIn.sketchbookFaceFxEnabled = tune.bodyAudio.sketchbookFaceFxEnabled;
    rIn.blinkIntervalSec = tune.bodyAudio.blinkIntervalSec;
    rIn.blinkRateScale = sf.blinkRateScale;
    rIn.focusChangeSeq = anim.focusUpdatedAt;
    rIn.handPoseOverride = poseOverride;
    rIn.transitionSmoothing = smoothNorm;
    rIn.allowMicroHabits = emoRes.allowMicroHabits;
    rIn.isSharpFlinch = emoRes.isSharpFlinch;

    const rigView = expressionRigRef.current!.step(rIn);

    // Blink Coupling & Irregular Cadence (triggers on >25° gaze shift, jittered 2.4–5.8s, double-blink, 1.4x slower in sleepy/lonely/twilight)
    const bIn = blinkInRef.current;
    bIn.dt = dt;
    bIn.targetYawRad = targetHeadYaw + totalEyeYawBias;
    bIn.targetPitchRad = clampedPitch + totalEyePitchBias;
    bIn.isSleepyOrLonelyOrTwilight =
      isTwilightLive ||
      lonelinessLive >= 0.45 ||
      mood === 'sleepy' ||
      domEmotion === 'sleepy_drowsy' ||
      domEmotion === 'lonely' ||
      liveEmotion === 'sleepy_drowsy' ||
      liveEmotion === 'sleepy_heavy';
    bIn.isCuriousOrStartled =
      mood === 'curious' ||
      mood === 'surprised' ||
      isStartledNow ||
      startleOut.isStartleFlashNow ||
      isInspectingNow;
    bIn.isNapping = anim.isNapping;
    bIn.blinkRateScale = sf.blinkRateScale;
    bIn.userDistM = userDistM;
    const blinkOut = stepBlinkCadence(blinkCadenceRef.current, bIn, blinkOutRef.current);
    const combinedBlink = Math.max(rigView.blinkClosed, blinkOut.blinkAmount);
    if (Math.abs(combinedBlink - prevBlinkClosedRef.current) > 0.002) {
      rigView.blinkClosed = combinedBlink;
      rigView.dirty = true;
      prevBlinkClosedRef.current = combinedBlink;
    } else {
      rigView.blinkClosed = combinedBlink;
    }

    const totalShoulderTuck = Math.max(
      shyOut.shoulderTuck,
      idleFidget.shyTuckAmount,
      postDrawOut.shoulderTuck,
    );

    const effectiveWearHat = carouselLiveRef.enabled
      ? carouselLiveRef.yumiWearHat
      : storeState.settings.wearHat;

    // Sync portable lantern carry weight cleanly with carouselLiveRef
    const effectiveCarriedWorldObj =
      carouselLiveRef.enabled && carouselLiveRef.carriedObject !== 'none'
        ? carouselLiveRef.carriedObject
        : carouselLiveRef.enabled && storeState.portableLanternCarried
          ? 'lantern'
          : 'none';

    // Never let a paper letter stay stuck in Yumi's hands once she grabs something else or closes the mail!
    if (
      (anim.heldProp === 'letter' || storeState.heldProp === 'letter') &&
      (effectiveCarriedWorldObj !== 'none' ||
        anim.isDrawing ||
        anim.isWindingCarousel ||
        anim.isSwingingNet ||
        (carouselLiveRef.enabled && !carouselLiveRef.hasActiveMail && !storeState.mailboxOpen))
    ) {
      worldStore.clearHeldPropSilently('letter');
    }

    const effectiveCarryWeight =
      effectiveCarriedWorldObj === 'lantern' && carouselLiveRef.carriedObject === 'none'
        ? 0.65
        : carouselLiveRef.carryWeight;

    miRig.update(dt, {
      emotion: liveEmotion,
      isWalking: walkingNow,
      walkSpeed: horizSpeed,
      isHurrying: isHurryingNow,
      isSitting: seatedNow,
      isSittingOnGround: sittingOnGroundNow,
      isCrouching: anim.isCrouching,
      isNapping: anim.isNapping,
      isCarouselSwaying: musicPlayingNow && !walkingNow,
      isInspecting: isInspectingNow,
      isDrawing: anim.isDrawing,
      drawingCanvas: anim.drawingCanvas,
      isCarrying: anim.isCarrying || effectiveCarriedWorldObj !== 'none',
      isWindingCarousel: anim.isWindingCarousel,
      isSwingingNet: anim.isSwingingNet,
      heldProp:
        effectiveCarriedWorldObj !== 'none'
          ? 'none'
          : anim.heldProp === 'none' && carouselLiveRef.enabled && carouselLiveRef.hasActiveMail
            ? 'letter'
            : activeHeldProp === 'letter' &&
                carouselLiveRef.enabled &&
                !carouselLiveRef.hasActiveMail &&
                !storeState.mailboxOpen
              ? 'none'
              : activeHeldProp,
      carriedWorldObject: effectiveCarriedWorldObj,
      carryWeight: effectiveCarryWeight,
      carryEffortPhase: carouselLiveRef.carryEffortPhase,
      bodyAccelPitch,
      contextLeanFwd,
      contextLeanSide,
      emoteGlyphOverride:
        carouselLiveRef.enabled && storeState.isThinking ? 'none' : emoteOverride,
      emoteTriggerSeq,
      isThinking: storeState.isThinking,
      isSpeaking: anim.isTypingSpeech,
      speakOpen,
      speechChar: anim.speechChar,
      speechCharIndex: anim.speechCharIndex,
      isConversing: isUserEngagedInChat,
      isTrackingMovingTarget:
        carouselLiveRef.shootingStarActive ||
        ballPursuitActive ||
        anim.liveGazeSource === 'butterfly' ||
        anim.liveGazeSource === 'butterfly_perch' ||
        anim.liveGazeSource === 'cursor' ||
        (anim.liveGazeSource === 'user_avatar' && userAvatarState.speed > 0.12) ||
        carouselLiveRef.userDraggingProp ||
        ballRecoilOut.blend > 0.05,
      isWinterBreeze:
        (carouselLiveRef.enabled &&
          (carouselLiveRef.season === 'winter' ||
            carouselLiveRef.season === 'autumn' ||
            carouselLiveRef.twilightMode ||
            nowPerfMs < carouselLiveRef.windGustUntil)),

      cloakStyle: carouselLiveRef.enabled ? 'split' : storeState.settings.cloakStyle,
      wearHat: effectiveWearHat,
      hatStyle: carouselLiveRef.enabled ? 'sunhat' : storeState.settings.hatStyle,
      halftoneEnabled: carouselLiveRef.enabled ? true : storeState.settings.halftoneEnabled,
      showEmoteGlyphs: storeState.settings.showEmoteGlyphs,
      outfitTheme: carouselLiveRef.enabled ? 'plum' : storeState.settings.outfitTheme,
      hairColorHex: carouselLiveRef.enabled
        ? '#35356d'
        : mapHairColorToHex(storeState.settings.hairColor),
      outlineThickness: tune.world.inkOutlineThickness,
      carouselMode: carouselLiveRef.enabled,
      secondaryEmotion: syncedMood.secondary,
      secondaryWeight: syncedMood.secondaryWeight,
      isDizzy:
        carouselLiveRef.enabled &&
        (nowPerfMs < carouselLiveRef.yumiDizzyUntil || isBonkedNow),
      isPeeking:
        carouselLiveRef.enabled && nowPerfMs < carouselLiveRef.yumiPeekingUntil,
      isCheering:
        carouselLiveRef.enabled && nowPerfMs < carouselLiveRef.yumiCheeringUntil,
      nightFactor: carouselLiveRef.enabled
        ? carouselLiveRef.era === 'twilight'
          ? 0.48
          : carouselLiveRef.era === 'ep12_winter'
            ? 0.08
            : 0.0
        : computeNightFactor(anim.ambientLightLevel),

      headYawOffset: eyesFirstOut.headYaw,
      headPitchOffset: eyesFirstOut.headPitch,
      headTiltRollZ: targetHeadRoll,
      eyeDartX: idleGlanceCurrentRef.current[0],
      eyeDartY: idleGlanceCurrentRef.current[1],
      eyelidDroop: sf.eyelidDroop,
      eyeSquintHappy: sf.eyeSquintHappy,
      browTilt: sf.browTilt,
      mouthCurve: sf.mouthCurve,
      mouthOpen: faceTargets.mouthOpen,
      blushIntensity: sf.blushIntensity,
      blinkRateScale: sf.blinkRateScale * listeningOut.blinkRateScale,

      torsoLeanForward: THREE.MathUtils.clamp(
        safeNum(rig.torsoLeanForward, 0, -0.24, 0.28) +
          motionTilt.forwardLeanRad +
          walkPolish.anticipationLeanRad +
          walkPolish.settleForwardPitchRad +
          startleOut.torsoRecoilPitchRad,
        -0.22,
        0.26,
      ),
      torsoSlump: THREE.MathUtils.clamp(
        safeNum(rig.torsoSlump, 0, -0.12, 0.25) +
          smMood.postureSlumpOffset +
          totalShoulderTuck * 0.045 -
          walkPolish.settleScaleYOffset * 0.6,
        -0.12,
        0.28,
      ),
      shoulderAngleAway: THREE.MathUtils.clamp(
        safeNum(rig.shoulderAngleAway, 0, -0.55, 0.55) + eyesFirstOut.torsoYaw * 0.65,
        -0.55,
        0.55,
      ),
      walkBounceAmp:
        safeNum(rig.walkBounceAmp, 1, 0.45, 1.75) *
        tune.bodyAudio.stepBounceScale *
        smMood.bounceScale,
      walkStrideCadence: strideCadence,
      handHeightOffset:
        safeNum(rig.handHeightOffset, 0, -0.16, 0.2) +
        shrugAmount * 0.12 +
        thinkingOut.handHeightOffset +
        listeningOut.handClaspHeight +
        snowOut.handHeightOffset +
        startleOut.shoulderHikeOffset +
        totalShoulderTuck * 0.04,
      handSpread:
        safeNum(rig.handSpread, 0, -0.2, 0.26) +
        shrugAmount * 0.14 +
        listeningOut.handSpreadDelta -
        totalShoulderTuck * 0.09,
      handAsymmetry: THREE.MathUtils.clamp(
        safeNum(rig.handAsymmetry, 0, -1, 1) +
          thinkingOut.handAsymmetry +
          snowOut.handAsymmetry,
        -1,
        1,
      ),
      cloakSwayAmp: safeNum(rig.cloakSwayAmp, 1, 0.4, 1.8),
      breathSpeed: THREE.MathUtils.clamp(
        safeNum(rig.breathSpeed, 1, 0.55, 1.65) * smMood.breathRateScale,
        0.48,
        1.75,
      ),
      headTurnSpeed: tune.bodyAudio.headTurnSpeed,
      maxCloakTiltDeg: tune.bodyAudio.maxCloakTiltDeg,
      blinkIntervalSec: tune.bodyAudio.blinkIntervalSec,
      expressionRig: rigView,
      handPose: rigView.handPose,
      hasActiveTimedReaction: exprPriority.tier === 'reaction',
    });

    // Keep contact shadow flush on the floor at y=0.005 even during bench sit
    miRig.contactShadow.position.y = 0.005 - Math.max(0, sitLift);
    if (sitLift > 0.05) {
      const sh = Math.max(0.62, 1 - sitLift * 0.35);
      miRig.contactShadow.scale.set(sh, sh, 1);
    }

    // 5c. Publish live throttled (~4 Hz or on transition) UserAvatarPresence snapshot
    const nowPresenceMs = performance.now();
    const avatarLive = tune.avatar.avatarEnabled && userAvatarState.active;
    let sharedPropNearby: SharedPropKind = null;
    if (avatarLive) {
      const ax = userAvatarState.x;
      const az = userAvatarState.z;
      const propChecks: ReadonlyArray<[SharedPropKind, number, number]> = [
        ['picnic', LANDMARKS.picnic.x, LANDMARKS.picnic.z],
        ['bench', LANDMARKS.benchSeat.x, LANDMARKS.benchSeat.z],
        ['easel', LANDMARKS.easelFront.x, LANDMARKS.easelFront.z],
        ['chimes', LANDMARKS.chimes.x, LANDMARKS.chimes.z],
        ['telescope', LANDMARKS.telescope.x, LANDMARKS.telescope.z],
        ['carousel', LANDMARKS.carousel.x, LANDMARKS.carousel.z],
        ['puddle', LANDMARKS.puddle.x, LANDMARKS.puddle.z],
      ];
      let bestPropDist = 3.2;
      for (let i = 0; i < propChecks.length; i++) {
        const [kind, px, pz] = propChecks[i];
        const d = Math.hypot(ax - px, az - pz);
        if (d < bestPropDist) {
          bestPropDist = d;
          sharedPropNearby = kind;
        }
      }
      if (anim.ballWorldPos) {
        const bd = Math.hypot(ax - anim.ballWorldPos[0], az - anim.ballWorldPos[2]);
        if (bd < bestPropDist) {
          sharedPropNearby = 'ball';
        }
      }
    }

    const activeUserGesture: ActiveUserGesture =
      avatarHugState.phase !== 'none'
        ? 'hug'
        : userAvatarState.posture === 'sit'
          ? 'sit'
          : userAvatarState.activeGesture === 'none'
            ? 'idle'
            : userAvatarState.activeGesture;

    const presenceSnap = computeUserAvatarPresenceSnapshot({
      avatarActive: avatarLive,
      avatarX: userAvatarState.x,
      avatarZ: userAvatarState.z,
      avatarFacingYaw: userAvatarState.heading,
      avatarSpeed: userAvatarState.speed,
      isUserSitting: userAvatarState.posture === 'sit',
      isFirstPerson: userAvatarState.firstPerson,
      fpYaw: userAvatarState.fpYaw,
      miX: anim.position[0],
      miZ: anim.position[2],
      miFacingYaw: anim.facingAngle,
      miGazeAtUser: miGazeIsOnAvatar,
      isMiSitting: seatedNow || sittingOnGroundNow,
      isMiMoving: walkingNow,
      activeUserGesture,
      hugPhase: avatarHugState.phase,
      hugHudLabel: avatarHugState.hudLabel,
      sharedPropNearby,
      followMeActive: userAvatarState.followMeActive,
      isMiDrawing: anim.isDrawing,
      isNightSky: storeState.settings.timeOfDay === 'twilight',
      recentHugCount: avatarHugState.recentHugCount,
      lastHugAtMs: avatarHugState.lastHugAtMs,
      nowMs: nowPresenceMs,
    });
    publishUserAvatarPresence(presenceSnap);

    // Gentle periodic social warmth nudge to built-in neural cortex while walking/sitting close
    if (
      avatarLive &&
      presenceSnap.distanceToMi <= 3.6 &&
      nowPresenceMs - lastSocialCortexNudgeRef.current > 15_000
    ) {
      lastSocialCortexNudgeRef.current = nowPresenceMs;
      miBuiltInCortex.processEvent({
        text: presenceSnap.isUserSitting && presenceSnap.isMiSitting
          ? 'sitting peacefully beside each other in the meadow'
          : 'walking together close in the meadow',
        eventLabel: 'avatar_social_presence',
        drives: { affection: 0.78, curiosity: 0.45 },
        storeInHopfield: false,
        emitUi: false,
      });
    }

    // Expressive right-hand overrides only when v6 isn't driving carousel cranking, net swing, tea, or watering can
    const canOverrideRightHand =
      !anim.isWindingCarousel &&
      !anim.isSwingingNet &&
      (activeHeldProp === 'none' || activeHeldProp === 'brush');
    if (canOverrideRightHand && waveAmount > 0) {
      const clamped = clampOrbHandPosition(
        0.38,
        0.88 + Math.sin(t * 10) * 0.05,
        0.32,
        handClampOutRef.current,
      );
      miRig.rightHand.position.set(clamped.x, clamped.y, clamped.z);
    } else if (canOverrideRightHand && anim.handDrawWorldPos && rootRef.current) {
      _vecA.set(
        anim.handDrawWorldPos[0],
        anim.handDrawWorldPos[1],
        anim.handDrawWorldPos[2],
      );
      rootRef.current.worldToLocal(_vecA);
      const clamped = clampOrbHandPosition(
        THREE.MathUtils.clamp(_vecA.x * 0.42, -0.2, 0.36) + Math.sin(t * 15) * 0.025,
        anim.drawingCanvas === 'floor' ? 0.52 : 0.7 + Math.cos(t * 13) * 0.025,
        0.44,
        handClampOutRef.current,
      );
      miRig.rightHand.position.set(clamped.x, clamped.y, clamped.z);
    } else if (canOverrideRightHand && anim.soloActionPose !== 'none') {
      if (anim.soloActionPose === 'chime_tap') {
        const tap = Math.sin(t * 8.5);
        const clamped = clampOrbHandPosition(
          0.26 + Math.cos(t * 3.1) * 0.14,
          0.74 + tap * 0.08,
          0.38,
          handClampOutRef.current,
        );
        miRig.rightHand.position.set(clamped.x, clamped.y, clamped.z);
      } else if (anim.soloActionPose === 'kicking') {
        const swing = Math.sin(t * 12) * 0.12;
        const clamped = clampOrbHandPosition(
          0.34,
          0.56 + Math.abs(swing) * 0.5,
          0.28 + swing,
          handClampOutRef.current,
        );
        miRig.rightHand.position.set(clamped.x, clamped.y, clamped.z);
      } else if (anim.soloActionPose === 'telescope_peer') {
        // Gentle forward lean & hands resting near eyepiece while peering skyward
        miRig.headPivot.rotation.x -= 0.18;
        const clamped = clampOrbHandPosition(0.24, 0.72, 0.34, handClampOutRef.current);
        miRig.rightHand.position.set(clamped.x, clamped.y, clamped.z);
      } else if (anim.soloActionPose === 'cozy_sit') {
        const clamped = clampOrbHandPosition(
          0.24,
          0.42 + Math.sin(t * 1.4) * 0.015,
          0.24,
          handClampOutRef.current,
        );
        miRig.rightHand.position.set(clamped.x, clamped.y, clamped.z);
      }
    }

    // Export live world-space perch anchors & exact head gaze origin/target (zero allocations, zero setState)
    if (rootRef.current) {
      rootRef.current.updateMatrixWorld(true);
      miRig.hatPerchAnchor.getWorldPosition(_vecA);
      anim.hatPerchWorldPos[0] = _vecA.x;
      anim.hatPerchWorldPos[1] = _vecA.y;
      anim.hatPerchWorldPos[2] = _vecA.z;
      miRig.handPerchAnchor.getWorldPosition(_vecA);
      anim.handPerchWorldPos[0] = _vecA.x;
      anim.handPerchWorldPos[1] = _vecA.y;
      anim.handPerchWorldPos[2] = _vecA.z;

      // Exact live midpoint between Yumi's left & right white sphere hands for physical 3D object carrying!
      miRig.leftHand.getWorldPosition(_vecA);
      miRig.rightHand.getWorldPosition(_headWorldPos);
      carouselLiveRef.carryAnchorWorldPos[0] = (_vecA.x + _headWorldPos.x) * 0.5;
      carouselLiveRef.carryAnchorWorldPos[1] = (_vecA.y + _headWorldPos.y) * 0.5;
      carouselLiveRef.carryAnchorWorldPos[2] = (_vecA.z + _headWorldPos.z) * 0.5;

      // Exact live eye/head gaze origin matching Mi's 3D headPivot orientation
      miRig.headPivot.getWorldPosition(_headWorldPos);
      miRig.headPivot.getWorldQuaternion(_headWorldQuat);
      _headWorldForward.set(0, 0, 1).applyQuaternion(_headWorldQuat).normalize();
      anim.headGazeOrigin[0] = _headWorldPos.x + _headWorldForward.x * 0.16;
      anim.headGazeOrigin[1] = _headWorldPos.y + 0.18 + _headWorldForward.y * 0.16;
      anim.headGazeOrigin[2] = _headWorldPos.z + _headWorldForward.z * 0.16;

      if (activeLookPoint) {
        anim.activeGazeWorldTarget[0] = activeLookPoint[0];
        anim.activeGazeWorldTarget[1] = activeLookPoint[1];
        anim.activeGazeWorldTarget[2] = activeLookPoint[2];
        anim.hasActiveGazeWorldTarget = true;
      } else {
        // Project a clean forward gaze point 2.4m along Mi's true head forward axis
        anim.activeGazeWorldTarget[0] = anim.headGazeOrigin[0] + _headWorldForward.x * 2.4;
        anim.activeGazeWorldTarget[1] = Math.max(
          0.12,
          anim.headGazeOrigin[1] + _headWorldForward.y * 2.4,
        );
        anim.activeGazeWorldTarget[2] = anim.headGazeOrigin[2] + _headWorldForward.z * 2.4;
        anim.hasActiveGazeWorldTarget = true;
      }
    }

    // 6. 6 FPS Hand-Drawn "Line Boil" FX (floating crayon-pink hearts + gloomy storm cloud + ink rain)
    const boilIdx = Math.floor(t * 6) % 3;
    if (boilIdx !== lastBoilIdxRef.current) {
      lastBoilIdxRef.current = boilIdx;
      const heartTexNow = heartBoilFrames[boilIdx];
      for (let i = 0; i < heartMatRefs.current.length; i++) {
        const m = heartMatRefs.current[i];
        if (m) {
          m.map = heartTexNow;
          m.needsUpdate = true;
        }
      }
      if (stormCloudMatRef.current) {
        stormCloudMatRef.current.map = stormCloudBoilFrames[boilIdx];
        stormCloudMatRef.current.needsUpdate = true;
      }
    }

    const showGlyphs = storeState.settings.showEmoteGlyphs;
    const singleEmoteSlotBusy = miRig.isEmoteActive() || storeState.isThinking;

    // Floating hearts respond STRICTLY to explicit one-shot `heartBurstSeq` triggers
    // (active caress stroke tick, affectionate chat reply, or gift) — NEVER continuously!
    if (heartBurstSeq !== prevHeartSeqRef.current) {
      prevHeartSeqRef.current = heartBurstSeq;
      if (!isHeartsSuppressed) {
        petBurstStartRef.current = t;
      }
    }
    if (isHeartsSuppressed) {
      petBurstStartRef.current = -10;
    }
    if (petHeartsRef.current) {
      const elapsed = t - petBurstStartRef.current;
      const showBurstHearts =
        !isHeartsSuppressed &&
        !storeState.isThinking &&
        showGlyphs &&
        elapsed >= 0 &&
        elapsed < 2.0;
      if (showBurstHearts) {
        petHeartsRef.current.visible = true;
        const p = elapsed / 2.0;
        petHeartsRef.current.children.forEach((child, idx) => {
          const ang = (idx / 4) * Math.PI * 2 + 0.55;
          const spread = 0.26 + p * 0.44;
          child.position.set(
            Math.cos(ang) * spread,
            1.54 + p * 0.85 + (idx % 2) * 0.14,
            Math.sin(ang) * spread * 0.45,
          );
          const sc = Math.sin(p * Math.PI) * 0.3;
          child.scale.setScalar(Math.max(0.001, sc));
        });
      } else {
        petHeartsRef.current.visible = false;
      }
    }

    // 6b. Subtle ink musical notes when spinning (yields to single emote slot)
    if (musicNotesRef.current) {
      const showNotes =
        !singleEmoteSlotBusy && showGlyphs && anim.activeGesture === 'spin' && gestureAge < 2.0;
      musicNotesRef.current.visible = showNotes;
      if (showNotes) {
        musicNotesRef.current.children.forEach((child, idx) => {
          const phase = (t * 0.52 + idx * 0.48) % 1;
          child.position.set(
            0.38 + Math.sin(t * 2.2 + idx * 2.3) * 0.14,
            1.45 + phase * 0.75,
            0.12,
          );
          const sc = Math.sin(phase * Math.PI) * 0.22;
          child.scale.setScalar(Math.max(0.001, sc));
        });
      }
    }

    // 6c. Iconic 6 FPS boiling hand-drawn gloomy raincloud + stepped falling ink raindrops
    // Yields immediately whenever the single active emote slot is occupied so two icons never stack.
    if (singleEmoteSlotBusy) {
      moodCloudScaleRef.current = 0;
    } else {
      moodCloudScaleRef.current = THREE.MathUtils.damp(
        moodCloudScaleRef.current,
        wantStormCloud ? 1 : 0,
        5.5,
        dt,
      );
    }
    if (moodCloudRef.current) {
      const cs = moodCloudScaleRef.current;
      moodCloudRef.current.visible = !singleEmoteSlotBusy && cs > 0.025;
      if (cs > 0.025) {
        const cloudBaseY = effectiveWearHat ? 2.02 : 1.84;
        moodCloudRef.current.position.set(
          Math.sin(t * 1.1) * 0.03,
          cloudBaseY + Math.sin(t * 1.8) * 0.025,
          0.04,
        );
        moodCloudRef.current.scale.setScalar(cs);
      }
    }
    if (rainDropsRef.current && moodCloudScaleRef.current > 0.15) {
      const tStepped = Math.floor(t * 6) / 6;
      rainDropsRef.current.children.forEach((drop, idx) => {
        const phase = (tStepped * 1.8 + idx * 0.24) % 1;
        const xOff = (idx - 1.5) * 0.135;
        drop.position.set(xOff, -0.17 - phase * 0.36, 0.02);
        const dropAlpha = Math.sin(phase * Math.PI);
        drop.scale.set(1, 0.55 + dropAlpha * 0.75, 1);
      });
    }

    // 6d. Minimal ink sparkles (only while actively drawing so they never collide with comic emotes)
    if (sparkRef.current) {
      const showSpark = !singleEmoteSlotBusy && showGlyphs && anim.isDrawing;
      sparkRef.current.visible = showSpark;
      if (showSpark) {
        sparkRef.current.children.forEach((child, idx) => {
          const pulse = 0.55 + 0.45 * Math.sin(t * 4.2 + idx * 2.4);
          child.position.set(
            (idx === 0 ? -0.44 : 0.44) + Math.sin(t * 1.8 + idx) * 0.03,
            1.64 + idx * 0.1,
            0.12,
          );
          child.scale.setScalar(0.11 + pulse * 0.07);
        });
      }
    }

    // 7. Project head top -> 2D screen anchor cleanly >= +0.42u higher above headGroup than comic emotes
    const cloudLift = moodCloudScaleRef.current > 0.15 ? 0.44 * moodCloudScaleRef.current : 0;
    _proj.set(
      anim.position[0],
      sitLift + (effectiveWearHat ? 2.52 : 2.32) + cloudLift,
      anim.position[2],
    );
    _proj.project(camera);
    const screenX = ((_proj.x + 1) / 2) * size.width;
    const screenY = ((-_proj.y + 1) / 2) * size.height;
    const inFront = _proj.z < 1.0 && _proj.z > -1.0;
    worldStore.updateSpeechAnchor(screenX, screenY, inFront);

    // 8. Clean First-Person Vision (`miEyeCamera`) + 3D Focus Line (Zero Self-Occlusion)
    const nowMs = performance.now();
    const isMovingNow = anim.isMoving;
    const headTurning = Math.abs(targetHeadYaw - prevHeadYawRef.current) > 0.08;
    prevHeadYawRef.current = THREE.MathUtils.damp(prevHeadYawRef.current, targetHeadYaw, 4, dt);

    if (wasMovingForVisionRef.current && !isMovingNow) {
      scheduledArrivalGlanceAtRef.current = nowMs + 300;
    }
    wasMovingForVisionRef.current = isMovingNow;

    const currentPropCount = storeState.props.length;
    if (currentPropCount !== lastPropCountRef.current) {
      lastPropCountRef.current = currentPropCount;
      scheduledArrivalGlanceAtRef.current = nowMs + 300;
    }

    const isSceneHidden = typeof document !== 'undefined' && document.hidden;
    const isSettingsOpen = storeState.activeDrawer === 'settings';
    const isOnnxBusy = onnxSenses.isAnyModelBusy();
    const isLlmBusy = tune.senses.pauseLiveEyesDuringReply && miNativeSenses.isLlmBusy();
    const visionInFlight = miNativeSenses.isVisionInFlight();
    const isNativeEyesReady = miNativeSenses.isReady();
    const liveEyesPrefOn = tune.senses.liveEyesEnabled && miNativeSenses.isLiveEyesEnabled();
    const isLiveEyesOn = isNativeEyesReady && liveEyesPrefOn;
    const visionStreamOpen = !isSceneHidden && !isSettingsOpen && miFirstPersonVision.isVisionStreamNeeded();

    const isCameraRecentlyMoving = nowMs - anim.cameraMovingAt < 1200;
    const isUserRecentlyActive = Date.now() - storeState.lastActivityAt < LIVE_EYES_ACTIVITY_WINDOW_MS;
    const isLiveEyesActive =
      isMovingNow || headTurning || isCameraRecentlyMoving || isUserRecentlyActive || visionStreamOpen;

    // Priority Yielding: skip capture while Slot 1 LLM is busy (when enabled) or tab/app is hidden.
    const canDispatchEmbed =
      !isSceneHidden &&
      !isSettingsOpen &&
      !isOnnxBusy &&
      !isLlmBusy &&
      !visionInFlight &&
      liveEyesReadyForNextRef.current;

    const dueManual = !isSceneHidden && !isLlmBusy && !visionInFlight && pendingGlanceReasonRef.current !== null;
    const dueArrival =
      canDispatchEmbed &&
      (isLiveEyesOn || visionStreamOpen) &&
      scheduledArrivalGlanceAtRef.current > 0 &&
      nowMs >= scheduledArrivalGlanceAtRef.current;
    const duePeriodicClip = canDispatchEmbed && isLiveEyesOn;

    const streamIntervalMs = isLiveEyesActive
      ? tune.senses.activeScanIntervalMs
      : tune.senses.idleScanIntervalMs;
    const needsInitialPreviewFrame = visionStreamOpen && !miFirstPersonVision.getLatestFrameRgba();
    const dueStreamFrame =
      visionStreamOpen &&
      (liveEyesPrefOn || needsInitialPreviewFrame) &&
      !isLlmBusy &&
      nowMs - lastVisionStreamMsRef.current >= streamIntervalMs;

    const shouldRunClip = dueManual || dueArrival || duePeriodicClip;
    const shouldCaptureEye = !isSceneHidden && !isSettingsOpen && !isLlmBusy && (dueStreamFrame || shouldRunClip);

    if (shouldCaptureEye && rootRef.current) {
      lastVisionStreamMsRef.current = nowMs;
      let clipReason = 'periodic';
      if (dueManual) {
        clipReason = pendingGlanceReasonRef.current ?? 'manual';
        pendingGlanceReasonRef.current = null;
      } else if (dueArrival) {
        clipReason = 'arrival';
        scheduledArrivalGlanceAtRef.current = 0;
      }

      // Sync exact headPivot world pose and align miEyeCamera directly along Mi's true gaze
      rootRef.current.updateWorldMatrix(true, true);
      miRig.headPivot.getWorldPosition(_headWorldPos);
      miRig.headPivot.getWorldQuaternion(_headWorldQuat);
      _headWorldForward.set(0, 0, 1).applyQuaternion(_headWorldQuat).normalize();
      miEyeCamera.position.copy(_headWorldPos).addScaledVector(_headWorldForward, 0.26);
      miEyeCamera.position.y += 0.22;

      if (activeLookPoint) {
        _toFocusFromEye
          .set(activeLookPoint[0], activeLookPoint[1], activeLookPoint[2])
          .sub(miEyeCamera.position);
        const distToFocus = _toFocusFromEye.length();
        if (distToFocus > 0.25 && _toFocusFromEye.dot(_headWorldForward) / distToFocus > 0.35) {
          miEyeCamera.lookAt(activeLookPoint[0], activeLookPoint[1], activeLookPoint[2]);
        } else {
          _eyeLookTarget.copy(miEyeCamera.position).addScaledVector(_headWorldForward, 4.0);
          miEyeCamera.lookAt(_eyeLookTarget);
        }
      } else {
        _eyeLookTarget.copy(miEyeCamera.position).addScaledVector(_headWorldForward, 4.0);
        miEyeCamera.lookAt(_eyeLookTarget);
      }
      miEyeCamera.updateMatrixWorld(true);
      miEyeCamera.updateProjectionMatrix();

      // Hide ALL of Mi (meshes, puff hands, shadow, FX sprites) before offscreen POV render
      const prevRootVisible = rootRef.current.visible;
      rootRef.current.visible = false;

      const prevTarget = gl.getRenderTarget();
      gl.setRenderTarget(eyeRenderTarget);
      gl.clear();
      gl.render(scene, miEyeCamera);
      gl.readRenderTargetPixels(
        eyeRenderTarget,
        0,
        0,
        FIRST_PERSON_CAPTURE_SIZE,
        FIRST_PERSON_CAPTURE_SIZE,
        eyeRawPixels,
      );
      gl.setRenderTarget(prevTarget);

      // Immediately restore visibility before the main user frame renders (zero flicker!)
      rootRef.current.visible = prevRootVisible;

      // Vertical Y-flip (WebGL bottom-to-top -> top-to-bottom 2D canvas / CLIP RawImage) + linear->sRGB
      flipRgbaRowsVertically(
        eyeRawPixels,
        FIRST_PERSON_CAPTURE_SIZE,
        FIRST_PERSON_CAPTURE_SIZE,
        eyeFlippedPixels,
      );
      for (let p = 0; p < eyeFlippedPixels.length; p += 4) {
        eyeFlippedPixels[p] = LINEAR_TO_SRGB_LUT[eyeFlippedPixels[p]];
        eyeFlippedPixels[p + 1] = LINEAR_TO_SRGB_LUT[eyeFlippedPixels[p + 1]];
        eyeFlippedPixels[p + 2] = LINEAR_TO_SRGB_LUT[eyeFlippedPixels[p + 2]];
        eyeFlippedPixels[p + 3] = 255;
      }

      // Project all live 3D world objects through miEyeCamera into 224x224 bounding boxes
      miEyeCamera.getWorldPosition(_eyeWorldPos);
      miEyeCamera.getWorldDirection(_eyeForward);

      const perceived = miWorldModel.getPerceivedObjects();
      const { primaryFocus, lightingLabel, memoryMatchLabel } =
        miCortexRuntime.resolvePrimaryAttentionFocus();
      const projectedBoxes: ProjectedWorldBox[] = [];
      const cornerNdc: Array<{ x: number; y: number; z: number; inFront: boolean }> = [];

      for (let i = 0; i < perceived.length; i++) {
        const obj = perceived[i];
        if (!obj.visible || obj.distance > 18) continue;
        const [hx, hy, hz] = getWorldObjectHalfExtents(obj.id, obj.category);
        const [ox, oy, oz] = obj.position;
        cornerNdc.length = 0;

        for (let sx = -1; sx <= 1; sx += 2) {
          for (let sy = -1; sy <= 1; sy += 2) {
            for (let sz = -1; sz <= 1; sz += 2) {
              _cornerWorld.set(ox + sx * hx, Math.max(0.02, oy + sy * hy), oz + sz * hz);
              _toCorner.copy(_cornerWorld).sub(_eyeWorldPos);
              const inFrontOfEye = _toCorner.dot(_eyeForward) > 0.12;
              _cornerWorld.project(miEyeCamera);
              cornerNdc.push({
                x: _cornerWorld.x,
                y: _cornerWorld.y,
                z: _cornerWorld.z,
                inFront: inFrontOfEye && _cornerWorld.z >= -1 && _cornerWorld.z <= 1,
              });
            }
          }
        }

        const proj = projectBoxToCanvas224(
          cornerNdc,
          FIRST_PERSON_CAPTURE_SIZE,
          FIRST_PERSON_CAPTURE_SIZE,
        );
        if (!proj.inView) continue;

        const isTaught = Boolean(obj.taughtNickname) || obj.category === 'drawing';
        const salPct = miCortexRuntime.computeObjectSaliencePct(
          i,
          obj.distance,
          obj.relativeDir,
          obj.liveState,
          isTaught,
        );
        projectedBoxes.push({
          objectId: obj.id,
          label: obj.taughtNickname || obj.canonicalName,
          canonicalName: obj.canonicalName,
          taughtNickname: obj.taughtNickname,
          category: obj.category,
          distance: obj.distance,
          relativeDir: obj.relativeDir,
          liveState: obj.liveState,
          saliencePct: salPct,
          isPrimaryFocus: primaryFocus?.objectId === obj.id,
          isTaught,
          worldPos: obj.position,
          rect: proj.rect,
        });
      }

      // Ensure at least one visible box is marked primaryFocus if primaryFocus is behind Mi
      if (projectedBoxes.length > 0 && !projectedBoxes.some((b) => b.isPrimaryFocus)) {
        let bestIdx = 0;
        for (let i = 1; i < projectedBoxes.length; i++) {
          if (projectedBoxes[i].saliencePct > projectedBoxes[bestIdx].saliencePct) bestIdx = i;
        }
        projectedBoxes[bestIdx].isPrimaryFocus = true;
      }

      miFirstPersonVision.publishRenderedFrame({
        flippedRgba: eyeFlippedPixels,
        projectedBoxes,
        primaryFocus,
        lightingLabel,
        memoryMatchLabel,
      });

      if (shouldRunClip && !miNativeSenses.isVisionInFlight()) {
        // Zero-allocation 16x16 luma diff static-frame protection (< 0.6% within 2.5s skips embedImage)
        const diffRatio = computeLuma16x16DiffRatio(
          eyeFlippedPixels,
          FIRST_PERSON_CAPTURE_SIZE,
          FIRST_PERSON_CAPTURE_SIZE,
          prevLuma256,
          currLuma256,
          hasPrevLumaRef.current,
        );
        const msSinceLastEmbed = nowMs - lastEmbeddedAtMsRef.current;

        const skipThreshold = tune.senses.staticSkipSensitivityPct / 100;
        const shouldSkipStatic =
          !dueManual &&
          (skipThreshold > 0
            ? diffRatio < skipThreshold && msSinceLastEmbed < 2500
            : shouldSkipStaticLiveEyesFrame(diffRatio, msSinceLastEmbed));

        const computeTunedDelay = (activeFlag: boolean, latencyMs: number) => {
          const base = activeFlag
            ? tune.senses.activeScanIntervalMs
            : tune.senses.idleScanIntervalMs;
          const dutyFloor = Math.round(latencyMs * tune.senses.dutyCycleMultiplier);
          return Math.max(
            base,
            dutyFloor,
            computeAdaptiveLiveEyesDelayMs(activeFlag, latencyMs) * 0.5,
          );
        };

        if (shouldSkipStatic) {
          // Static frame: skip redundant Slot 2 embed while scheduling next adaptive check cleanly
          liveEyesReadyForNextRef.current = false;
          if (liveEyesCooldownTimerRef.current !== null) {
            clearTimeout(liveEyesCooldownTimerRef.current);
          }
          const skipDelay = computeTunedDelay(isLiveEyesActive, lastEmbedLatencyMsRef.current);
          liveEyesCooldownTimerRef.current = window.setTimeout(() => {
            liveEyesCooldownTimerRef.current = null;
            liveEyesReadyForNextRef.current = true;
          }, skipDelay);
        } else {
          prevLuma256.set(currLuma256);
          hasPrevLumaRef.current = true;
          eyeDispatchBuffer.set(eyeFlippedPixels);
          lastAutoClipMsRef.current = nowMs;

          const reasonForGlance = clipReason;
          miNativeSenses.setVisionInFlight(true);
          liveEyesReadyForNextRef.current = false;
          if (liveEyesCooldownTimerRef.current !== null) {
            clearTimeout(liveEyesCooldownTimerRef.current);
            liveEyesCooldownTimerRef.current = null;
          }

          // Dispatch JPEG encoding + HTTP POST asynchronously OUTSIDE requestAnimationFrame,
          // and chain the next adaptive setTimeout inside finally {} with configurable duty floor.
          window.setTimeout(() => {
            const embedStartMs = performance.now();
            void miCortexRuntime
              .runFirstPersonClipGlance(eyeDispatchBuffer, reasonForGlance)
              .finally(() => {
                const embedLatencyMs = Math.max(0, performance.now() - embedStartMs);
                lastEmbedLatencyMsRef.current = embedLatencyMs;
                lastEmbeddedAtMsRef.current = performance.now();
                miNativeSenses.setVisionInFlight(false);

                const curState = worldStore.getState();
                const curAnim = worldStore.anim;
                const activeNow =
                  curAnim.isMoving ||
                  performance.now() - curAnim.cameraMovingAt < 1200 ||
                  Date.now() - curState.lastActivityAt < LIVE_EYES_ACTIVITY_WINDOW_MS ||
                  miFirstPersonVision.isVisionStreamNeeded();
                const nextDelayMs = computeTunedDelay(activeNow, embedLatencyMs);
                liveEyesCooldownTimerRef.current = window.setTimeout(() => {
                  liveEyesCooldownTimerRef.current = null;
                  liveEyesReadyForNextRef.current = true;
                }, nextDelayMs);
              });
          }, 0);
        }
      }
    }
  });

  return (
    <>
    <group
      ref={rootRef}
      name="mi_character_root"
      position={[0, 0, -0.6]}
    >
      {/* MiCharacterRig mounted directly in the Three.js scene with hitbox raycasting */}
      <primitive
        object={miRig.root}
        onPointerOver={handleRigPointerOver}
        onPointerOut={handleRigPointerOut}
        onPointerDown={handleRigPointerDown}
        onPointerMove={handleRigPointerMove}
        onPointerUp={handleRigPointerUp}
        onClick={handleRigClick}
      />

      {/* Forgiving invisible silhouette click-catcher so poking anywhere on Mi never leaks to the floor */}
      <mesh
        name="mi_click_catcher"
        position={[0, 0.76, 0]}
        visible={!drawMode && !editMode}
        onPointerOver={handleRigPointerOver}
        onPointerOut={handleRigPointerOut}
        onPointerDown={handleRigPointerDown}
        onPointerMove={handleRigPointerMove}
        onPointerUp={handleRigPointerUp}
        onClick={handleRigClick}
      >
        <capsuleGeometry args={[0.46, 0.74, 4, 10]} />
        <meshBasicMaterial
          transparent
          opacity={0}
          depthWrite={false}
          colorWrite={false}
        />
      </mesh>

      {/* 6 FPS boiling hand-drawn crayon-pink hearts */}
      <group ref={petHeartsRef} visible={false}>
        {[0, 1, 2, 3].map((idx) => (
          <sprite key={`pet_h_${idx}`} position={[0, 1.7, 0]}>
            <spriteMaterial
              ref={(m) => {
                heartMatRefs.current[idx] = m;
              }}
              map={heartBoilFrames[0]}
              transparent
              depthWrite={false}
              toneMapped={false}
            />
          </sprite>
        ))}
      </group>

      {/* Minimal ink musical notes */}
      <group ref={musicNotesRef} visible={false}>
        {[0, 1].map((idx) => (
          <sprite key={`note_h_${idx}`} position={[0.4, 1.6, 0]}>
            <spriteMaterial
              map={noteTex}
              transparent
              depthWrite={false}
              toneMapped={false}
            />
          </sprite>
        ))}
      </group>

      {/* 6 FPS boiling hand-drawn gloomy raincloud + stepped falling ink raindrops */}
      <group ref={moodCloudRef} position={[0, 1.94, 0]} visible={false}>
        <sprite scale={[0.96, 0.74, 1]}>
          <spriteMaterial
            ref={stormCloudMatRef}
            map={stormCloudBoilFrames[0]}
            transparent
            depthWrite={false}
            toneMapped={false}
          />
        </sprite>
        <group ref={rainDropsRef}>
          {[0, 1, 2, 3].map((idx) => (
            <mesh
              key={`rain_d_${idx}`}
              position={[(idx - 1.5) * 0.135, -0.24, 0.02]}
              rotation={[0, 0, -0.12]}
              material={rainLineMat}
            >
              <cylinderGeometry args={[0.011, 0.008, 0.125, 5]} />
            </mesh>
          ))}
        </group>
      </group>

      {/* Minimal drawing sparkles */}
      <group ref={sparkRef} visible={false}>
        {[0, 1].map((idx) => (
          <sprite key={`spark_${idx}`} position={[0.42, 1.7, 0.14]}>
            <spriteMaterial
              map={sparkTex}
              transparent
              depthWrite={false}
              toneMapped={false}
            />
          </sprite>
        ))}
      </group>
    </group>
    </>
  );
}

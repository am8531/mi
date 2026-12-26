import { useEffect, useRef, useState, useSyncExternalStore } from 'react';
import { Check, ChevronDown, ChevronUp, MoreHorizontal, Move, UserPlus, UserX, X } from 'lucide-react';
import {
  AVATAR_COAT_PALETTES,
  AVATAR_HAIR_PALETTES,
  AVATAR_SCARF_PALETTES,
  miConfigRef,
  miTuneStore,
  useMiTuneConfig,
  type AvatarHairStyle,
} from '../config/miTuneConfig';
import {
  getAvatarUiSnapshot,
  notifyAvatarLookChanged,
  subscribeAvatarUi,
  toggleAvatarFollowMe,
  toggleAvatarSit,
  triggerAvatarCallMi,
  triggerAvatarGesture,
  triggerAvatarSitTogether,
  triggerAvatarWave,
  userAvatarState,
} from '../character/userAvatarState';
import {
  AVATAR_ACTION_BY_ID,
  clampShortcutOffset,
  type AvatarActionId,
  type AvatarShortcutAnchor,
  type AvatarShortcutLayout,
  type AvatarShortcutStyle,
} from '../character/avatarActionRegistry';
import {
  getHugUiSnapshot,
  requestAvatarHug,
  subscribeHugUi,
} from '../character/avatarHugController';
import { useWorldStore, worldStore } from '../store/worldStore';
import { useWorldEditStore, worldEditStore } from '../store/worldEditStore';
import { CAROUSEL_ANCHORS, carouselLiveRef, useCarouselStore } from '../store/carouselStore';
import {
  setAvatarWalkModeEnabled,
  setFirstPersonPovEnabled,
} from '../ui/settings/AvatarCoPlayTab';
import { LANDMARKS } from '../utils/navigation';
import { soundEngine } from '../audio/soundEngine';
import { miEmotionState } from '../brain/miEmotionState';
import { miBuiltInCortex } from '../brain/miBuiltInCortex';
import { miBrainRuntime } from '../brain/miBrainRuntime';
import { miAutoSketcher } from '../character/miAutoSketcher';
import {
  MI_HUG_ACCEPT_RELIEF_LINES,
  evaluateMiConsentDecision,
  miAgencyEngine,
  type UserInitiatedRequestKind,
} from '../brain/miAgencyEngine';
import { pickFreshFromPool } from '../brain/miDialogueBank';
import { miBrainWorker } from '../brain/miBrainWorker';
import { clampToIsland } from '../utils/navigation';
import {
  AVATAR_ACTION_ICONS,
  AvatarActionsPanel,
  type AvatarPanelTab,
} from './AvatarActionsPanel';

const HAIR_STYLE_OPTIONS: ReadonlyArray<{ id: AvatarHairStyle; label: string }> = [
  { id: 'short_cropped', label: 'Short' },
  { id: 'messy_bob', label: 'Bob' },
  { id: 'long_wavy', label: 'Long' },
  { id: 'ponytail', label: 'Ponytail' },
];

const WARM_COMPLIMENTS = [
  {
    user: 'You always make this meadow feel cozy, Mi.',
    mi: 'ehh— really? …thank you. I like having you right here.',
  },
  {
    user: 'Your sketchbook drawings are really sweet.',
    mi: 'mhm! I’ll draw an extra nice one for you next.',
  },
  {
    user: 'I’m really glad we’re hanging out today.',
    mi: 'me too… the paper sky feels warmer when you’re around.',
  },
  {
    user: 'You’re doing wonderfully, Mi.',
    mi: 'o-oh! …that made my cloak feel all fluttery.',
  },
] as const;

const GENTLE_PAT_LINES = [
  'mhm… warm hand. thank you.',
  'oh— soft pat… I feel calm already.',
  'hehe… okay, maybe just a little longer.',
  'that’s really gentle… thank you.',
] as const;

// Lightweight event bus so Top Menu / Settings can open the panel directly
type OpenPanelListener = (tab: AvatarPanelTab) => void;
const openPanelListeners = new Set<OpenPanelListener>();

export function openAvatarActionsPanel(tab: AvatarPanelTab = 'actions'): void {
  for (const fn of openPanelListeners) fn(tab);
}

const LEGACY_TEST_ID_MAP: Partial<Record<AvatarActionId, string>> = {
  call_mi: 'avatar-call-mi-btn',
  hug: 'avatar-hug-btn',
  wave: 'avatar-wave-btn',
  sit: 'avatar-sit-btn',
  toggle_pov: 'avatar-pov-btn',
  look_customize: 'avatar-look-btn',
};

function getAnchorPositionClasses(
  anchor: AvatarShortcutAnchor,
  layout: AvatarShortcutLayout,
  showJoystick: boolean,
): string {
  const isRowMobileStrip = layout === 'row';
  const mobileBottomCls = 'bottom-[calc(max(0.85rem,env(safe-area-inset-bottom))+108px)]';
  switch (anchor) {
    case 'bottom_left':
      return isRowMobileStrip
        ? `${mobileBottomCls} sm:bottom-[156px] lg:bottom-6 left-3 right-3 sm:right-auto sm:left-5 items-start`
        : `${mobileBottomCls} sm:bottom-[156px] lg:bottom-6 left-3 sm:left-5 items-start`;
    case 'bottom_center':
      return isRowMobileStrip
        ? `${mobileBottomCls} sm:bottom-[156px] left-3 right-3 sm:right-auto sm:left-1/2 sm:-translate-x-1/2 items-center`
        : `${mobileBottomCls} sm:bottom-[156px] left-1/2 -translate-x-1/2 items-center`;
    case 'left_edge':
      return 'top-1/2 -translate-y-1/2 left-3 sm:left-4 items-start';
    case 'right_edge':
      return 'top-1/2 -translate-y-1/2 right-3 sm:right-4 items-end';
    case 'top_left':
      return 'top-[62px] sm:top-[68px] left-3 sm:left-5 items-start';
    case 'top_right':
      return 'top-[62px] sm:top-[68px] right-3 sm:right-5 items-end';
    case 'bottom_right':
    default:
      return isRowMobileStrip
        ? `${mobileBottomCls} sm:bottom-[156px] lg:bottom-6 ${showJoystick ? 'left-[132px]' : 'left-3'} right-3 sm:left-auto sm:right-5 items-end`
        : `${mobileBottomCls} sm:bottom-[156px] lg:bottom-6 right-3 sm:right-5 items-end`;
  }
}

function getLayoutContainerClasses(
  layout: AvatarShortcutLayout,
  anchor: AvatarShortcutAnchor,
): string {
  if (layout === 'column') {
    return 'flex flex-col gap-1.5';
  }
  if (layout === 'grid2') {
    return 'grid grid-cols-2 gap-1.5';
  }
  if (layout === 'dock') {
    return 'flex flex-nowrap items-center gap-1 p-1.5 rounded-full bg-[#fffdf8]/82 backdrop-blur-md border-[1.25px] border-[#1E2442]/35 shadow-[0_8px_22px_rgba(30,36,66,0.16)] max-w-[calc(100vw-24px)] overflow-x-auto [scrollbar-width:none] [&::-webkit-scrollbar]:hidden';
  }
  const justifyCls =
    anchor === 'bottom_center'
      ? 'sm:justify-center'
      : anchor === 'bottom_left' || anchor === 'left_edge' || anchor === 'top_left'
        ? 'justify-start'
        : 'sm:justify-end';
  const widthCls =
    anchor === 'bottom_right' || anchor === 'bottom_left' || anchor === 'bottom_center'
      ? 'w-full sm:w-auto max-w-full sm:max-w-[356px] xl:max-w-[400px]'
      : 'max-w-[min(calc(100vw-24px),356px)] xl:max-w-[400px]';
  return `flex flex-nowrap sm:flex-wrap ${justifyCls} items-center gap-1.5 py-0.5 pr-4 sm:pr-0 overflow-x-auto sm:overflow-visible [scrollbar-width:none] [&::-webkit-scrollbar]:hidden [mask-image:linear-gradient(to_right,black_0%,black_90%,transparent_100%)] sm:[mask-image:none] ${widthCls}`;
}

function getTransformOrigin(anchor: AvatarShortcutAnchor): string {
  if (anchor === 'bottom_left') return 'bottom left';
  if (anchor === 'bottom_center') return 'bottom center';
  if (anchor === 'left_edge') return 'center left';
  if (anchor === 'right_edge') return 'center right';
  if (anchor === 'top_left') return 'top left';
  if (anchor === 'top_right') return 'top right';
  return 'bottom right';
}

function resolveBenchAndPicnicCoords(): {
  bench: [number, number, number] | null;
  picnic: [number, number, number] | null;
} {
  if (carouselLiveRef.enabled) {
    return {
      bench: [CAROUSEL_ANCHORS.benchSeat[0], 0, CAROUSEL_ANCHORS.benchSeat[2]],
      picnic: null,
    };
  }
  const benchTr = worldEditStore.getBuiltInTransform('bench');
  const picnicTr = worldEditStore.getBuiltInTransform('picnic');
  const benchPos: [number, number, number] | null = benchTr.hidden
    ? null
    : [benchTr.x, benchTr.y, benchTr.z];
  const picnicPos: [number, number, number] | null = picnicTr.hidden
    ? null
    : [picnicTr.x, picnicTr.y, picnicTr.z];
  const resolvedBench: [number, number, number] | null = benchPos
    ? [benchPos[0], benchPos[1], benchPos[2]]
    : [LANDMARKS.benchSeat.x, 0, LANDMARKS.benchSeat.z];
  return { bench: resolvedBench, picnic: picnicPos };
}

/**
 * Full Customizable Mi Interaction Bar + expandable Mi Actions & Layout Customizer +
 * Drag-to-Move Bar mode + Quick Avatar Look popover.
 */
export function AvatarActionOverlay() {
  const [lookOpen, setLookOpen] = useState(false);
  const [panelOpen, setPanelOpen] = useState(false);
  const [panelTab, setPanelTab] = useState<AvatarPanelTab>('actions');
  const [isDraggingLayout, setIsDraggingLayout] = useState(false);
  const [dockCollapsed, setDockCollapsed] = useState(false);
  const complimentIdxRef = useRef(0);
  const patIdxRef = useRef(0);
  const barWrapRef = useRef<HTMLDivElement | null>(null);
  const dragSessionRef = useRef<{
    pointerId: number | null;
    startClientX: number;
    startClientY: number;
    baseOffsetX: number;
    baseOffsetY: number;
    liveX: number;
    liveY: number;
  }>({
    pointerId: null,
    startClientX: 0,
    startClientY: 0,
    baseOffsetX: 0,
    baseOffsetY: 0,
    liveX: 0,
    liveY: 0,
  });

  const tuneCfg = useMiTuneConfig();
  const carousel = useCarouselStore();
  const isCarouselHud = carousel.enabled && !carousel.showLegacyHud;
  const avatarCfg = tuneCfg.avatar;
  const showJoystick = tuneCfg.camera.showCameraJoystick;
  const drawMode = useWorldStore((s) => s.drawMode);
  const activeDrawer = useWorldStore((s) => s.activeDrawer);
  const cameraFocus = useWorldStore((s) => s.cameraFocus);
  const editMode = useWorldEditStore().editMode;
  const isFirstPerson = cameraFocus === 'first_person';
  const isTogetherCam = cameraFocus === 'together';

  const avatarUi = useSyncExternalStore(
    subscribeAvatarUi,
    getAvatarUiSnapshot,
    getAvatarUiSnapshot,
  );
  const hugUi = useSyncExternalStore(
    subscribeHugUi,
    getHugUiSnapshot,
    getHugUiSnapshot,
  );

  useEffect(() => {
    const listener: OpenPanelListener = (tab) => {
      setLookOpen(false);
      setIsDraggingLayout(false);
      setPanelTab(tab);
      setPanelOpen(true);
    };
    openPanelListeners.add(listener);
    return () => {
      openPanelListeners.delete(listener);
    };
  }, []);

  // Register live accept/decline handlers for Mi's autonomous 8s Hug Offer prompt
  useEffect(() => {
    miAgencyEngine.registerHugHandlers({
      onAccept: () => {
        if (!miConfigRef.current.avatar.avatarEnabled) {
          setAvatarWalkModeEnabled(true);
        }
        const miPos = worldStore.anim.position;
        const dist = Math.hypot(userAvatarState.x - miPos[0], userAvatarState.z - miPos[2]);
        const cortexSnap = miBuiltInCortex.getSnapshot();
        const st = worldStore.getState();
        const line = pickFreshFromPool(MI_HUG_ACCEPT_RELIEF_LINES);
        worldStore.triggerHeartBurst();
        soundEngine.playSoftChime(560);
        requestAvatarHug(
          {
            grudgeScore: miEmotionState.getGrudgeScore(),
            loneliness: cortexSnap.moeWeights.lonely ?? 0.15,
            shyness: cortexSnap.moeWeights.shy ?? 0.25,
            isFirstPerson: st.cameraFocus === 'first_person',
            isNightOrSleepy: st.settings.timeOfDay === 'twilight' || st.mood === 'sleepy',
            recentHugCount: getHugUiSnapshot().recentHugCount,
          },
          dist,
        );
        worldStore.typeSpeech(line, 'happy', {
          autoHideMs: 4200,
          priority: 'user',
          skipQueueCheck: true,
        });
        miBrainWorker.applyPlasticity(0.65, 'mi_hug_offer_accepted');
      },
      onDecline: (line, expr) => {
        worldStore.triggerTimedReaction(expr, 3400, 'none', 'hands_shy_fidget');
        worldStore.typeSpeech(line, 'curious', {
          autoHideMs: 3600,
          priority: 'ambient',
          expressionHint: expr,
        });
      },
    });
    return () => {
      miAgencyEngine.registerHugHandlers({
        onAccept: () => undefined,
        onDecline: () => undefined,
      });
    };
  }, []);

  useEffect(() => {
    if (drawMode || editMode || activeDrawer !== 'none') {
      setIsDraggingLayout(false);
    }
  }, [drawMode, editMode, activeDrawer]);

  const showBar =
    (avatarCfg.avatarEnabled ||
      avatarCfg.showInteractionBarWhenAvatarOff ||
      panelOpen) &&
    !editMode &&
    !drawMode &&
    activeDrawer === 'none' &&
    !(
      isCarouselHud &&
      (carousel.creatorDrawerOpen ||
        Boolean(carousel.activeMailCard) ||
        carousel.pineNotesOpen ||
        carousel.polaroidAlbumOpen)
    );

  if (!showBar) return null;

  const hugCooldownSec = Math.ceil(hugUi.cooldownRemainingMs / 1000);

  const ensureAvatarIfNeeded = (): boolean => {
    if (!miConfigRef.current.avatar.avatarEnabled) {
      setAvatarWalkModeEnabled(true);
      return true;
    }
    return false;
  };

  const runWithMiConsent = (
    requestKind: UserInitiatedRequestKind,
    performNow: () => void,
  ): void => {
    const workerDrives = miBrainWorker.getSnapshot().drives;
    const nowMs = Date.now();
    const decision = evaluateMiConsentDecision({
      request: requestKind,
      grudgeScore: miEmotionState.getGrudgeScore(),
      drives: workerDrives,
      isDrawing: miAutoSketcher.isSketching() || worldStore.anim.isDrawing,
      recentGrudgeRefusalAtMs: miAgencyEngine.getRecentGrudgeRefusalAtMs(),
      nowMs,
    });

    if (decision.outcome === 'grudge_refuse') {
      miEmotionState.softenGrudge(Math.abs(decision.grudgeDelta), nowMs);
      miAgencyEngine.recordGrudgeRefusal(nowMs);
      worldStore.triggerTimedReaction(decision.expression, 3600, 'none', 'hands_hips_pout');
      if (decision.speechLine) {
        worldStore.typeSpeech(decision.speechLine, 'annoyed', {
          autoHideMs: 4000,
          priority: 'user',
          expressionHint: decision.expression,
          skipQueueCheck: true,
        });
      }
      return;
    }

    if (decision.outcome === 'finish_stroke_first') {
      miAgencyEngine.setTransientAgencyStatus(
        decision.hudLabel || 'Finishing her doodle first',
        'Finishing one last sketchbook stroke before coming over',
        1.0,
      );
      worldStore.triggerTimedReaction(decision.expression, decision.delayMs, 'none');
      if (decision.speechLine) {
        worldStore.typeSpeech(decision.speechLine, 'curious', {
          autoHideMs: 3200,
          priority: 'user',
          expressionHint: decision.expression,
          skipQueueCheck: true,
        });
      }
      miAgencyEngine.scheduleDelayedConsentAction(decision.delayMs, () => {
        performNow();
      });
      return;
    }

    if (decision.outcome === 'playful_tease_then_accept') {
      const miPos = worldStore.anim.position;
      const sideAng = worldStore.anim.facingAngle + Math.PI * 0.5;
      const sidestep = clampToIsland(
        miPos[0] + Math.sin(sideAng) * 0.85,
        miPos[2] + Math.cos(sideAng) * 0.85,
      );
      worldStore.anim.targetPosition = [sidestep.x, 0, sidestep.z];
      worldStore.anim.isMoving = true;
      worldStore.triggerTimedReaction('playful_wink', 2400, 'sparkle', 'hands_happy_clap');
      if (decision.speechLine) {
        worldStore.typeSpeech(decision.speechLine, 'happy', {
          autoHideMs: 3400,
          priority: 'user',
          expressionHint: 'playful_wink',
          skipQueueCheck: true,
        });
      }
      miAgencyEngine.scheduleDelayedConsentAction(decision.delayMs, () => {
        performNow();
      });
      return;
    }

    if (decision.outcome === 'enthusiastic_accept') {
      miAgencyEngine.setTransientAgencyStatus(
        decision.hudLabel || 'Coming right over!',
        'Eager to be close to you',
        decision.speedMultiplier,
      );
      worldStore.triggerTimedReaction(decision.expression, 3200, 'sparkle', 'hands_happy_clap');
      if (decision.speechLine) {
        worldStore.typeSpeech(decision.speechLine, 'happy', {
          autoHideMs: 3400,
          priority: 'user',
          expressionHint: decision.expression,
          skipQueueCheck: true,
        });
      }
      window.setTimeout(() => miAgencyEngine.clearInitiativeState(), 3200);
    } else if (decision.outcome === 'grudge_reluctant_accept') {
      miAgencyEngine.clearGrudgeRefusal();
      if (decision.grudgeDelta < 0) {
        miEmotionState.softenGrudge(Math.abs(decision.grudgeDelta), nowMs);
      }
      if (decision.speechLine) {
        worldStore.typeSpeech(decision.speechLine, 'annoyed', {
          autoHideMs: 3600,
          priority: 'user',
          expressionHint: decision.expression,
          skipQueueCheck: true,
        });
      }
    }

    performNow();
  };

  const executeAvatarAction = (actionId: AvatarActionId) => {
    if (isDraggingLayout) return;
    soundEngine.unlock();
    const avatarOn = miConfigRef.current.avatar.avatarEnabled && userAvatarState.active;

    switch (actionId) {
      case 'call_mi': {
        runWithMiConsent('call_mi', () => {
          if (avatarOn) {
            triggerAvatarCallMi();
          } else {
            // Beckon Mi forward to the center greeting spot cleanly even when Avatar is off
            worldStore.pokeGround(0.2, 1.35);
            worldStore.triggerTimedReaction('gentle_smile', 3200, 'sparkle', 'hands_happy_clap');
            worldStore.typeSpeech('coming right over!', 'happy', {
              autoHideMs: 3200,
              priority: 'user',
              expressionHint: 'gentle_smile',
              skipQueueCheck: true,
            });
          }
          soundEngine.playPaperPop();
        });
        break;
      }
      case 'hug': {
        // If Mi is actively offering a hug right now, pressing Hug accepts immediately!
        if (miAgencyEngine.isOfferingHug()) {
          miAgencyEngine.acceptHugOffer();
          break;
        }
        runWithMiConsent('hug', () => {
          if (!avatarOn) {
            ensureAvatarIfNeeded();
          }
          const miPos = worldStore.anim.position;
          const dist = Math.hypot(userAvatarState.x - miPos[0], userAvatarState.z - miPos[2]);
          const cortexSnap = miBuiltInCortex.getSnapshot();
          const st = worldStore.getState();
          const res = requestAvatarHug(
            {
              grudgeScore: miEmotionState.getGrudgeScore(),
              loneliness: cortexSnap.moeWeights.lonely ?? 0.15,
              shyness: cortexSnap.moeWeights.shy ?? 0.25,
              isFirstPerson,
              isNightOrSleepy:
                st.settings.timeOfDay === 'twilight' || st.mood === 'sleepy',
              recentHugCount: hugUi.recentHugCount,
            },
            dist,
          );
          if (res.started) {
            soundEngine.playSoftChime(520);
          }
        });
        break;
      }
      case 'pet_head': {
        const outcome = miEmotionState.recordCaress(Date.now());
        if (miEmotionState.getGrudgeScore() >= 0.45) {
          miAgencyEngine.recordGrudgeRefusal();
        }
        miBrainRuntime.recordTouchGesture('head_pat', {
          worldPos: [
            worldStore.anim.position[0],
            worldStore.anim.position[1] + 1.05,
            worldStore.anim.position[2],
          ],
        });
        if (outcome.resisted) {
          worldStore.triggerTimedReaction('tsundere_avert', 3000, 'none', 'hands_tsundere_turn');
          worldStore.typeSpeech('h-hey, don’t just pat my head like that…!', 'annoyed', {
            autoHideMs: 3400,
            priority: 'user',
            expressionHint: 'tsundere_avert',
            skipQueueCheck: true,
          });
        } else {
          const line = GENTLE_PAT_LINES[patIdxRef.current % GENTLE_PAT_LINES.length];
          patIdxRef.current += 1;
          worldStore.triggerTimedReaction('blush_shy', 3400, 'sparkle', 'hands_happy_clap');
          worldStore.typeSpeech(line, 'happy', {
            autoHideMs: 3600,
            priority: 'user',
            expressionHint: 'blush_shy',
            skipQueueCheck: true,
          });
          soundEngine.playSoftChime(600);
        }
        break;
      }
      case 'follow_me':
        if (userAvatarState.followMeActive) {
          toggleAvatarFollowMe();
          soundEngine.playPaperPop();
        } else {
          runWithMiConsent('follow_me', () => {
            ensureAvatarIfNeeded();
            toggleAvatarFollowMe();
            soundEngine.playPaperPop();
          });
        }
        break;
      case 'wave':
        if (avatarOn) {
          triggerAvatarWave();
        } else {
          worldStore.triggerTimedReaction('gentle_smile', 3200, 'sparkle', 'hands_happy_clap');
          worldStore.typeSpeech('hello there!', 'happy', {
            autoHideMs: 3200,
            priority: 'user',
            expressionHint: 'gentle_smile',
            skipQueueCheck: true,
          });
        }
        soundEngine.playPaperPop();
        break;
      case 'sit': {
        ensureAvatarIfNeeded();
        const { bench, picnic } = resolveBenchAndPicnicCoords();
        toggleAvatarSit(bench, picnic);
        soundEngine.playPaperPop();
        break;
      }
      case 'sit_together': {
        runWithMiConsent('sit_together', () => {
          ensureAvatarIfNeeded();
          const { bench, picnic } = resolveBenchAndPicnicCoords();
          triggerAvatarSitTogether(bench, picnic);
          soundEngine.playPaperPop();
        });
        break;
      }
      case 'draw_here': {
        // Pick a fresh meadow spot right near the user's avatar (or Mi) and invite Mi to sketch there!
        const preferNear: [number, number] = avatarOn
          ? [
              userAvatarState.x + Math.sin(userAvatarState.heading) * 1.65,
              userAvatarState.z + Math.cos(userAvatarState.heading) * 1.65,
            ]
          : [worldStore.anim.position[0] + 1.2, worldStore.anim.position[2] + 1.4];
        setPanelOpen(false);
        miAutoSketcher.triggerMiDrawNow('floor', preferNear);
        soundEngine.playPaperPop();
        break;
      }
      case 'pass_ball': {
        const miPos = worldStore.anim.position;
        const ballPos = worldStore.anim.ballWorldPos;
        let dirX = 0.6;
        let dirZ = 0.8;
        if (ballPos) {
          const dx = miPos[0] - ballPos[0];
          const dz = miPos[2] - ballPos[2];
          const len = Math.hypot(dx, dz);
          if (len > 0.2) {
            dirX = dx / len;
            dirZ = dz / len;
          }
        } else if (avatarOn) {
          const dx = miPos[0] - userAvatarState.x;
          const dz = miPos[2] - userAvatarState.z;
          const len = Math.hypot(dx, dz);
          if (len > 0.1) {
            dirX = dx / len;
            dirZ = dz / len;
          }
        }
        worldStore.kickBall(dirX, dirZ, 6.2);
        worldStore.triggerTimedReaction('playful_wink', 2800, 'sparkle', 'hands_happy_clap');
        worldStore.typeSpeech('ooh, pass it here!', 'happy', {
          autoHideMs: 3000,
          priority: 'user',
          expressionHint: 'playful_wink',
          skipQueueCheck: true,
        });
        soundEngine.playPaperPop();
        break;
      }
      case 'compliment': {
        const pick = WARM_COMPLIMENTS[complimentIdxRef.current % WARM_COMPLIMENTS.length];
        complimentIdxRef.current += 1;
        worldStore.showUserSubtitle(pick.user);
        miEmotionState.recordCaress(Date.now(), 'shy');
        worldStore.triggerTimedReaction('blush_shy', 3800, 'sparkle', 'hands_happy_clap');
        worldStore.typeSpeech(pick.mi, 'happy', {
          autoHideMs: 4000,
          priority: 'user',
          expressionHint: 'blush_shy',
          skipQueueCheck: true,
        });
        soundEngine.playSoftChime(660);
        break;
      }
      case 'toggle_pov':
        setFirstPersonPovEnabled(!isFirstPerson);
        soundEngine.playPaperPop();
        break;
      case 'together_cam':
        ensureAvatarIfNeeded();
        if (isFirstPerson) {
          setFirstPersonPovEnabled(false);
        }
        worldStore.setCameraFocus(isTogetherCam ? 'avatar' : 'together');
        soundEngine.playPaperPop();
        break;
      case 'clap':
        if (avatarOn) {
          triggerAvatarGesture('clap');
        } else {
          worldStore.triggerTimedReaction('playful_wink', 2800, 'sparkle', 'hands_happy_clap');
        }
        soundEngine.playPaperPop();
        break;
      case 'bow_nod':
        if (avatarOn) {
          triggerAvatarGesture('nod');
        } else {
          worldStore.triggerTimedReaction('gentle_smile', 2600, 'none', 'hands_rest');
        }
        soundEngine.playPaperPop();
        break;
      case 'spin':
        ensureAvatarIfNeeded();
        triggerAvatarGesture('spin');
        soundEngine.playPaperPop();
        break;
      case 'toggle_joystick':
        miTuneStore.updateParam(
          'camera',
          'showCameraJoystick',
          !miConfigRef.current.camera.showCameraJoystick,
        );
        soundEngine.playPaperPop();
        break;
      case 'look_customize':
        ensureAvatarIfNeeded();
        setPanelOpen(false);
        setLookOpen((v) => !v);
        soundEngine.playPaperPop();
        break;
    }
  };

  const activeStates: Partial<Record<AvatarActionId, boolean>> = {
    hug: hugUi.isHugging,
    follow_me: avatarUi.followMeActive && avatarCfg.avatarEnabled,
    sit: avatarUi.isSitting && avatarCfg.avatarEnabled,
    toggle_pov: isFirstPerson,
    together_cam: isTogetherCam,
    toggle_joystick: showJoystick,
    look_customize: lookOpen,
  };

  const anchor = avatarCfg.shortcutAnchor;
  const layout = avatarCfg.shortcutLayout;
  const style: AvatarShortcutStyle = avatarCfg.shortcutStyle;
  const scale = avatarCfg.shortcutScale;
  const opacity = avatarCfg.shortcutOpacity;
  const offsetX = avatarCfg.shortcutOffsetX;
  const offsetY = avatarCfg.shortcutOffsetY;
  const isTopAnchor = anchor === 'top_right' || anchor === 'top_left';

  const buttonHeightCls =
    style === 'text_pills'
      ? 'h-8 px-2.5 text-[10.5px]'
      : style === 'icon_only'
        ? 'h-9 w-9 justify-center px-0'
        : 'h-8 sm:h-9 px-2.5 sm:px-3 text-[10.5px] sm:text-[11px]';

  // Direct DOM 60 FPS pointer drag for repositioning the Interaction Bar anywhere on screen
  const handleBarDragPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDraggingLayout) return;
    e.stopPropagation();
    e.currentTarget.setPointerCapture(e.pointerId);
    dragSessionRef.current = {
      pointerId: e.pointerId,
      startClientX: e.clientX,
      startClientY: e.clientY,
      baseOffsetX: offsetX,
      baseOffsetY: offsetY,
      liveX: offsetX,
      liveY: offsetY,
    };
  };

  const handleBarDragPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const sess = dragSessionRef.current;
    if (!isDraggingLayout || sess.pointerId !== e.pointerId) return;
    e.stopPropagation();
    const nextX = clampShortcutOffset(sess.baseOffsetX + (e.clientX - sess.startClientX));
    const nextY = clampShortcutOffset(sess.baseOffsetY + (e.clientY - sess.startClientY));
    sess.liveX = nextX;
    sess.liveY = nextY;
    if (barWrapRef.current) {
      barWrapRef.current.style.transform = `translate3d(${nextX}px, ${nextY}px, 0) scale(${scale})`;
    }
  };

  const handleBarDragPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    const sess = dragSessionRef.current;
    if (sess.pointerId !== e.pointerId) return;
    sess.pointerId = null;
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // ignore if already released
    }
    miTuneStore.updateCategory('avatar', {
      shortcutOffsetX: sess.liveX,
      shortcutOffsetY: sess.liveY,
    });
  };

  const pinnedBar = (
    <div
      ref={barWrapRef}
      data-testid="avatar-shortcut-bar"
      onPointerDown={handleBarDragPointerDown}
      onPointerMove={handleBarDragPointerMove}
      onPointerUp={handleBarDragPointerUp}
      onPointerCancel={handleBarDragPointerUp}
      style={{
        transform: `translate3d(${offsetX}px, ${offsetY}px, 0) scale(${scale})`,
        transformOrigin: getTransformOrigin(anchor),
        opacity,
        touchAction: isDraggingLayout ? 'none' : undefined,
      }}
      className={`${getLayoutContainerClasses(layout, anchor)} ${
        isDraggingLayout
          ? 'cursor-grab active:cursor-grabbing ring-2 ring-[#b84c65] ring-offset-2 rounded-2xl p-1.5 bg-[#fffdf8]/75'
          : ''
      }`}
    >
      {isDraggingLayout && (
        <button
          type="button"
          data-testid="shortcut-drag-done-btn"
          onPointerDown={(e) => e.stopPropagation()}
          onClick={() => setIsDraggingLayout(false)}
          className="h-8 px-2.5 rounded-full bg-[#b84c65] text-[#fffdf8] border border-[#8c3248] font-sketch-mono text-[10.5px] font-semibold inline-flex items-center gap-1 whitespace-nowrap cursor-pointer shadow-sm"
        >
          <Move className="w-3 h-3" />
          <span>Drag bar · Done</span>
          <Check className="w-3 h-3" />
        </button>
      )}

      {dockCollapsed && !isDraggingLayout ? (
        <button
          type="button"
          data-testid="avatar-dock-collapse-btn"
          aria-label="Expand Mi action shortcuts"
          title="Expand Mi actions"
          onClick={() => {
            soundEngine.unlock();
            soundEngine.playPaperPop();
            setDockCollapsed(false);
          }}
          className={`${buttonHeightCls} rounded-full backdrop-blur-md border-[1.25px] shadow-[0_4px_14px_rgba(30,36,66,0.14)] inline-flex items-center gap-1.5 font-sketch-mono font-medium whitespace-nowrap cursor-pointer bg-[#fffdf8]/90 hover:bg-[#fffdf8] text-[#1E2442] border-[#1E2442]/65 transition-colors`}
        >
          <ChevronUp className="w-3.5 h-3.5 shrink-0" />
          <span>Actions</span>
        </button>
      ) : (
        <>
      {avatarCfg.pinnedShortcuts.map((id) => {
        const meta = AVATAR_ACTION_BY_ID[id];
        if (!meta) return null;
        const Icon = AVATAR_ACTION_ICONS[id];
        const isActive = Boolean(activeStates[id]);
        const isHug = id === 'hug';
        const hugCooling = isHug && !hugUi.isHugging && hugCooldownSec > 0;

        const labelText =
          isHug && hugUi.isHugging
            ? 'Hugging…'
            : hugCooling
              ? `${hugCooldownSec}s`
              : id === 'toggle_pov' && isFirstPerson
                ? style === 'text_pills'
                  ? '3rd POV'
                  : '3rd Person'
                : id === 'sit' && avatarUi.isSitting && avatarCfg.avatarEnabled
                  ? 'Stand'
                  : style === 'text_pills'
                    ? meta.shortLabel
                    : meta.label;

        const testId = LEGACY_TEST_ID_MAP[id] ?? `avatar-action-${id}`;

        return (
          <button
            key={id}
            type="button"
            data-testid={testId}
            data-action-id={id}
            aria-label={meta.label}
            aria-pressed={meta.isToggle || isHug ? isActive : undefined}
            disabled={hugCooling}
            title={meta.description}
            onClick={() => executeAvatarAction(id)}
            className={`${buttonHeightCls} rounded-full backdrop-blur-md border-[1.25px] shadow-[0_4px_14px_rgba(30,36,66,0.14)] inline-flex items-center gap-1.5 font-sketch-mono font-medium whitespace-nowrap transition-colors ${
              isDraggingLayout ? 'pointer-events-none' : 'cursor-pointer'
            } ${
              isHug && hugUi.isHugging
                ? 'bg-[#b84c65] text-[#fffdf8] border-[#8c3248] shadow-[0_0_14px_rgba(184,76,101,0.4)]'
                : isActive
                  ? 'bg-[#1E2442] text-[#FAF8F3] border-[#1E2442]'
                  : hugCooling
                    ? 'bg-[#f4f1ea]/90 text-[#8a8896] border-[#1E2442]/25 cursor-not-allowed'
                    : 'bg-[#fffdf8]/88 hover:bg-[#fffdf8] text-[#1E2442] border-[#1E2442]/65'
            }`}
          >
            {style !== 'text_pills' && (
              <Icon
                className={`w-3.5 h-3.5 shrink-0 ${
                  (isHug || id === 'pet_head' || id === 'compliment') &&
                  !hugUi.isHugging &&
                  !hugCooling &&
                  !isActive
                    ? 'text-[#b84c65]'
                    : ''
                }`}
              />
            )}
            {style !== 'icon_only' && <span>{labelText}</span>}
          </button>
        );
      })}

      {/* Direct 1-tap Bring / Remove My Character toggle so you can always spawn or delete your 3D avatar */}
      <button
        type="button"
        data-testid="avatar-toggle-character-btn"
        aria-label={avatarCfg.avatarEnabled ? 'Remove my character' : 'Bring my character'}
        aria-pressed={avatarCfg.avatarEnabled}
        title={
          avatarCfg.avatarEnabled
            ? 'Remove your 3D character from the world'
            : 'Bring your 3D character into the world to walk with Yumi'
        }
        onClick={() => {
          if (isDraggingLayout) return;
          soundEngine.unlock();
          const next = !avatarCfg.avatarEnabled;
          setAvatarWalkModeEnabled(next);
          if (!next) {
            miTuneStore.updateParam('camera', 'showCameraJoystick', false);
            setLookOpen(false);
          }
          soundEngine.playPaperPop();
        }}
        className={`${buttonHeightCls} rounded-full backdrop-blur-md border-[1.25px] shadow-[0_4px_14px_rgba(30,36,66,0.14)] inline-flex items-center gap-1.5 font-sketch-mono font-medium whitespace-nowrap transition-colors ${
          isDraggingLayout ? 'pointer-events-none' : 'cursor-pointer'
        } ${
          avatarCfg.avatarEnabled
            ? 'bg-[#7D426C] text-[#fffdf8] border-[#5a2d4d] hover:bg-[#6a365b]'
            : 'bg-[#fffdf8]/88 hover:bg-[#fffdf8] text-[#1E2442] border-[#1E2442]/65'
        }`}
      >
        {style !== 'text_pills' &&
          (avatarCfg.avatarEnabled ? (
            <UserX className="w-3.5 h-3.5 shrink-0" />
          ) : (
            <UserPlus className="w-3.5 h-3.5 shrink-0" />
          ))}
        {style !== 'icon_only' && (
          <span>
            {avatarCfg.avatarEnabled
              ? style === 'text_pills'
                ? 'Remove Me'
                : 'Remove Me'
              : style === 'text_pills'
                ? 'My Avatar'
                : 'My Avatar'}
          </span>
        )}
      </button>

      {/* Permanent More (⋯) Button opening Mi Interactions & Layout Customizer */}
      <button
        type="button"
        data-testid="avatar-more-btn"
        aria-label="More Mi interactions and layout customizer"
        aria-expanded={panelOpen}
        title="All 17 Mi interactions & button layout customizer"
        onClick={() => {
          if (isDraggingLayout) return;
          soundEngine.unlock();
          setLookOpen(false);
          setPanelOpen((v) => !v);
          soundEngine.playPaperPop();
        }}
        className={`${buttonHeightCls} rounded-full backdrop-blur-md border-[1.25px] shadow-[0_4px_14px_rgba(30,36,66,0.14)] inline-flex items-center gap-1.5 font-sketch-mono font-medium whitespace-nowrap transition-colors ${
          isDraggingLayout ? 'pointer-events-none' : 'cursor-pointer'
        } ${
          panelOpen
            ? 'bg-[#1E2442] text-[#FAF8F3] border-[#1E2442]'
            : 'bg-[#fffdf8]/88 hover:bg-[#fffdf8] text-[#1E2442] border-[#1E2442]/65'
        }`}
      >
        {style !== 'text_pills' && <MoreHorizontal className="w-3.5 h-3.5 shrink-0" />}
        {style !== 'icon_only' && <span>More</span>}
      </button>

      {/* Subtle desktop 1-tap fold button to tuck the floating shortcut pills neatly out of the 3D scene */}
      {!isDraggingLayout && (
        <button
          type="button"
          data-testid="avatar-dock-collapse-btn"
          aria-label="Collapse Mi action shortcuts"
          title="Tuck action buttons away for an uncluttered view"
          onClick={() => {
            soundEngine.unlock();
            soundEngine.playPaperPop();
            setPanelOpen(false);
            setLookOpen(false);
            setDockCollapsed(true);
          }}
          className={`hidden sm:inline-flex ${buttonHeightCls} px-2 rounded-full backdrop-blur-md border-[1.25px] shadow-[0_4px_14px_rgba(30,36,66,0.12)] items-center justify-center font-sketch-mono text-[#525059] hover:text-[#1E2442] bg-[#fffdf8]/82 hover:bg-[#fffdf8] border-[#1E2442]/45 cursor-pointer transition-colors`}
        >
          <ChevronDown className="w-3.5 h-3.5" />
        </button>
      )}
        </>
      )}
    </div>
  );

  const floatingPopovers = (
    <>
      {panelOpen && (
        <AvatarActionsPanel
          activeTab={panelTab}
          onTabChange={setPanelTab}
          onClose={() => setPanelOpen(false)}
          onExecuteAction={executeAvatarAction}
          activeStates={activeStates}
          hugCooldownSec={hugCooldownSec}
          isHugging={hugUi.isHugging}
          isDraggingLayout={isDraggingLayout}
          onToggleDragLayout={() => {
            setIsDraggingLayout((v) => {
              const next = !v;
              if (next) setPanelOpen(false);
              return next;
            });
          }}
        />
      )}

      {/* Compact floating Look customization popover */}
      {lookOpen && (
        <div
          data-testid="avatar-look-popover"
          role="dialog"
          aria-label="Customize your avatar look"
          className="w-[min(278px,calc(100vw-32px))] rounded-2xl bg-[#fffdf8]/95 backdrop-blur-md border-[1.5px] border-[#1E2442]/80 shadow-[0_10px_28px_rgba(30,36,66,0.18)] p-3 space-y-2.5 animate-whisper-fade"
        >
          <div className="flex items-center justify-between pb-1 border-b border-[#1E2442]/12">
            <span className="font-sketch-mono text-[11px] font-semibold text-[#1E2442]">
              your sketchbook look
            </span>
            <button
              type="button"
              aria-label="Close look customizer"
              data-testid="avatar-look-close-btn"
              onClick={() => setLookOpen(false)}
              className="p-1 rounded-full hover:bg-[#1E2442]/10 text-[#1E2442]/75 cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>

          {/* Coat Palette */}
          <div className="space-y-1">
            <span className="font-sketch-mono text-[10px] text-[#555463]">Coat Color</span>
            <div className="flex items-center gap-1.5 flex-wrap">
              {AVATAR_COAT_PALETTES.map((p) => {
                const selected = avatarCfg.coatColor.toLowerCase() === p.hex.toLowerCase();
                return (
                  <button
                    key={p.id}
                    type="button"
                    data-testid={`avatar-coat-${p.id}`}
                    aria-label={`Coat color ${p.label}`}
                    aria-pressed={selected}
                    title={p.label}
                    onClick={() => {
                      miTuneStore.updateParam('avatar', 'coatColor', p.hex);
                      notifyAvatarLookChanged('coat');
                    }}
                    style={{ backgroundColor: p.hex }}
                    className={`w-6 h-6 rounded-full border-2 transition-transform cursor-pointer ${
                      selected
                        ? 'border-[#1E2442] scale-110 ring-2 ring-[#1E2442]/25'
                        : 'border-[#fffdf8] shadow-sm hover:scale-105'
                    }`}
                  />
                );
              })}
            </div>
          </div>

          {/* Hair Style */}
          <div className="space-y-1">
            <span className="font-sketch-mono text-[10px] text-[#555463]">Hair Style</span>
            <div className="grid grid-cols-4 gap-1">
              {HAIR_STYLE_OPTIONS.map((opt) => {
                const selected = avatarCfg.hairStyle === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    data-testid={`avatar-hairstyle-${opt.id}`}
                    aria-pressed={selected}
                    onClick={() => {
                      miTuneStore.updateParam('avatar', 'hairStyle', opt.id);
                      notifyAvatarLookChanged('hair');
                    }}
                    className={`py-1 px-1 rounded-lg font-sketch-mono text-[10px] font-medium border transition-colors cursor-pointer ${
                      selected
                        ? 'bg-[#1E2442] text-[#FAF8F3] border-[#1E2442]'
                        : 'bg-white text-[#1E2442] border-[#1E2442]/20 hover:bg-[#f2efe8]'
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Hair Color */}
          <div className="space-y-1">
            <span className="font-sketch-mono text-[10px] text-[#555463]">Hair Color</span>
            <div className="flex items-center gap-1.5 flex-wrap">
              {AVATAR_HAIR_PALETTES.map((p) => {
                const selected = avatarCfg.hairColor.toLowerCase() === p.hex.toLowerCase();
                return (
                  <button
                    key={p.id}
                    type="button"
                    data-testid={`avatar-haircolor-${p.id}`}
                    aria-label={`Hair color ${p.label}`}
                    aria-pressed={selected}
                    title={p.label}
                    onClick={() => {
                      miTuneStore.updateParam('avatar', 'hairColor', p.hex);
                      notifyAvatarLookChanged('hair');
                    }}
                    style={{ backgroundColor: p.hex }}
                    className={`w-6 h-6 rounded-full border-2 transition-transform cursor-pointer ${
                      selected
                        ? 'border-[#1E2442] scale-110 ring-2 ring-[#1E2442]/25'
                        : 'border-[#fffdf8] shadow-sm hover:scale-105'
                    }`}
                  />
                );
              })}
            </div>
          </div>

          {/* Knit Scarf Toggle + Color */}
          <div className="space-y-1">
            <div className="flex items-center justify-between">
              <span className="font-sketch-mono text-[10px] text-[#555463]">Knit Scarf</span>
              <button
                type="button"
                data-testid="avatar-scarf-toggle"
                aria-pressed={avatarCfg.scarfEnabled}
                onClick={() => {
                  miTuneStore.updateParam('avatar', 'scarfEnabled', !avatarCfg.scarfEnabled);
                  notifyAvatarLookChanged('scarf');
                }}
                className={`px-2 py-0.5 rounded-full font-sketch-mono text-[10px] border cursor-pointer ${
                  avatarCfg.scarfEnabled
                    ? 'bg-[#1E2442] text-[#FAF8F3] border-[#1E2442]'
                    : 'bg-white text-[#555463] border-[#1E2442]/20'
                }`}
              >
                {avatarCfg.scarfEnabled ? 'On' : 'Off'}
              </button>
            </div>
            {avatarCfg.scarfEnabled && (
              <div className="flex items-center gap-1.5 flex-wrap">
                {AVATAR_SCARF_PALETTES.map((p) => {
                  const selected =
                    avatarCfg.scarfColor.toLowerCase() === p.hex.toLowerCase();
                  return (
                    <button
                      key={p.id}
                      type="button"
                      data-testid={`avatar-scarf-${p.id}`}
                      aria-label={`Scarf color ${p.label}`}
                      aria-pressed={selected}
                      title={p.label}
                      onClick={() => {
                        miTuneStore.updateParam('avatar', 'scarfColor', p.hex);
                        notifyAvatarLookChanged('scarf');
                      }}
                      style={{ backgroundColor: p.hex }}
                      className={`w-5 h-5 rounded-full border-2 transition-transform cursor-pointer ${
                        selected
                          ? 'border-[#1E2442] scale-110 ring-2 ring-[#1E2442]/25'
                          : 'border-[#fffdf8] shadow-sm hover:scale-105'
                      }`}
                    />
                  );
                })}
              </div>
            )}
          </div>

          {/* Height Slider */}
          <div className="space-y-1">
            <div className="flex items-center justify-between font-sketch-mono text-[10px] text-[#555463]">
              <label htmlFor="avatar-quick-height">Height</label>
              <span className="text-[#1E2442] font-medium tabular-nums">
                {avatarCfg.avatarScale.toFixed(2)}×
              </span>
            </div>
            <input
              id="avatar-quick-height"
              data-testid="avatar-quick-height-slider"
              type="range"
              min={0.95}
              max={1.25}
              step={0.01}
              value={avatarCfg.avatarScale}
              onChange={(e) => {
                miTuneStore.updateParam('avatar', 'avatarScale', Number(e.target.value));
                notifyAvatarLookChanged('height');
              }}
              className="w-full accent-[#1E2442] cursor-pointer"
            />
          </div>
        </div>
      )}
    </>
  );

  return (
    <aside
      data-testid="avatar-action-overlay"
      aria-label="Mi interaction buttons and customizer"
      onPointerDown={(e) => e.stopPropagation()}
      className={`fixed ${panelOpen || lookOpen || isDraggingLayout ? 'z-40' : 'z-20'} flex flex-col gap-2 select-none pointer-events-auto ${getAnchorPositionClasses(anchor, layout, showJoystick)}`}
    >
      {isTopAnchor ? (
        <>
          {pinnedBar}
          {floatingPopovers}
        </>
      ) : (
        <>
          {floatingPopovers}
          {pinnedBar}
        </>
      )}
    </aside>
  );
}

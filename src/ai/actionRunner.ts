import type {
  ActionStep,
  CanvasTarget,
  CompanionGesture,
  CompanionMood,
  CompanionResponse,
  RoutingTier,
} from '../types';
import { worldStore } from '../store/worldStore';
import {
  CAROUSEL_ANCHORS,
  CAROUSEL_WALKABLE_RADIUS,
  carouselLiveRef,
  carouselStore,
} from '../store/carouselStore';
import {
  computeGroundPatchStandPoint,
  groundPatchPoolStore,
} from '../world/miGroundCanvasPool';
import { miConfigRef } from '../config/miTuneConfig';
import {
  canvasNormToWorld,
  clampToIsland,
  LANDMARKS,
  resolveMoveTarget,
} from '../utils/navigation';
import {
  buildFloorScanSequence,
  buildWorldSurveySequence,
} from '../utils/organicMotion';
import { soundEngine } from '../audio/soundEngine';
import { miBrainRuntime } from '../brain/miBrainRuntime';
import { miCortexRuntime } from '../brain/miCortexRuntime';
import { miFirstPersonVision } from '../brain/miFirstPersonVision';
import { miMindStream } from '../brain/miMindStream';
import { miWorldModel } from '../brain/miWorldModel';
import {
  EARS_INTENT_LABELS,
  isExplicitFarewell,
  isExplicitGreeting,
  passesStrictOfflineIntentGate,
  STRICT_OFFLINE_INTENT_MIN_CONFIDENCE,
  STRICT_OFFLINE_INTENT_MIN_MARGIN,
  type EarsIntentId,
} from '../brain/miEarsBrain';
import { onnxSenses } from '../brain/onnxSenses';
import { formatNativeModelBadgeName, miNativeLlm } from '../brain/miNativeLlm';
import { miActiveInference } from '../brain/miActiveInference';
import {
  formatTopMemoriesForHeader,
  isLegacyMeadowMemoryText,
} from '../brain/miMemoryUtils';
import { miWorkingMemory } from '../brain/miWorkingMemory';
import { miDistillationStore } from '../brain/miDistillationStore';
import { miPresence } from '../brain/miPresence';
import { miBuiltInCortex } from '../brain/miBuiltInCortex';
import { miGameStateEngine } from '../brain/miGameStateEngine';
import { miBondStore } from '../brain/miEpisodicDistiller';
import { miAutonomousArcDirector } from '../brain/miAutonomousArcs';
import { miLastTurnInspector } from '../brain/miLastTurnInspector';
import {
  detectUserOffenseSeverity,
  detectUserWarmthKind,
  miEmotionState,
  type LingeringCategory,
} from '../brain/miEmotionState';
import { collectLiveSensoryPacket } from '../brain/miSensoryCollector';
import { routeDialogueExpression } from '../character/miExpressionRig';
import {
  composeBuiltInReply,
  formatBuiltInCortexContextForLlm,
} from '../brain/miBuiltInResponder';
import { miAutonomousLife } from '../brain/miAutonomousLife';
import { miReflectionEngine } from '../brain/miReflectionEngine';
import {
  collectLiveSketchObstacles,
  miAutoSketcher,
  USER_DRAW_PROTECTION_MS,
} from '../character/miAutoSketcher';
import { LLM_CHAT_EXPRESSION_TTL_MS } from '../scene/miExpressionPriority';
import { getEffectiveButterflyCount } from '../scene/raycastVisibility';
import {
  setAvatarFollowMe,
  triggerAvatarCallMi,
  triggerAvatarSitTogether,
  userAvatarState,
} from '../character/userAvatarState';
import { requestAvatarHug } from '../character/avatarHugController';
import {
  formatAvatarPresenceForLlm,
  userAvatarPresence,
} from '../character/userAvatarPresence';
import {
  cognitivePacketToExecutionPlan,
  computeMiSpeechBeatMs,
  formatDynamicStateHeader,
  formatPacketToCompactJson,
  normalizeMiVoiceReply,
  splitLeadingEllipsisBeat,
  toCognitiveMood,
  YUMI_STATIC_SYSTEM_PROMPT,
  type CognitiveExecutionPlan,
} from '../brain/cognitiveJsonSchema';
import { miBrainWorker } from '../brain/miBrainWorker';
import {
  isEligibleFactualMemory,
  mergeCoreAndEpisodicRecall,
  miSemanticMemoryStore,
  normalizeMemoryItemsToRecords,
} from '../brain/miSemanticMemory';
import {
  buildBoardVerifiedFact,
  estimateTokenCount,
  verifyGroundedVoiceReply,
  type VoiceChatMessage,
  type VoiceExchangeTurn,
} from '../brain/voicePromptAndParser';
import { sanitizeSpokenText } from './actionSchema';
import {
  buildCompactChatFactLine,
  decideOpenChatRoute,
} from './chatRoutingPolicy';
import { hasValidGeminiApiKey, requestCompanionTurn } from './geminiClient';
import {
  extractDirectionalGazeCue,
  isConversationalSpatialSentence,
  parseConversationalTeachIntent,
  parseDrawRequestIntent,
  parseSpatialQueryIntent,
  tryResolveLocalIntent,
} from './localIntentRouter';
import { parseSlashCommand } from './slashCommands';

function sleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(new DOMException('Aborted', 'AbortError'));
      return;
    }
    const id = window.setTimeout(resolve, ms);
    signal.addEventListener(
      'abort',
      () => {
        clearTimeout(id);
        reject(new DOMException('Aborted', 'AbortError'));
      },
      { once: true },
    );
  });
}

function resolveLookTarget(
  target: string,
): [number, number, number] | null {
  const key = target.trim().toLowerCase();
  if (key === 'user' || key === 'camera' || key === 'me') return null;

  if (carouselLiveRef.enabled) {
    if (key === 'mirror') return [CAROUSEL_ANCHORS.mirror[0], 1.05, CAROUSEL_ANCHORS.mirror[2]];
    if (key === 'lantern' || key === 'lamp' || key === 'streetlamp') {
      return [CAROUSEL_ANCHORS.lantern[0], 0.35, CAROUSEL_ANCHORS.lantern[2]];
    }
    if (key === 'shell_cups' || key === 'cups' || key === 'shell_game') {
      return [CAROUSEL_ANCHORS.shellCups[0], 0.22, CAROUSEL_ANCHORS.shellCups[2]];
    }
    if (key === 'tictactoe' || key === 'tic_tac_toe') {
      return [CAROUSEL_ANCHORS.ticTacToe[0], 0.08, CAROUSEL_ANCHORS.ticTacToe[2]];
    }
    if (key === 'pine_tree' || key === 'pine' || key === 'tree') {
      return [CAROUSEL_ANCHORS.pineTree[0], 1.65, CAROUSEL_ANCHORS.pineTree[2]];
    }
    if (key === 'blocks' || key === 'blocks_pile') {
      return [CAROUSEL_ANCHORS.blocks[0], 0.32, CAROUSEL_ANCHORS.blocks[2]];
    }
    if (key === 'carousel' || key === 'music_box') {
      return [CAROUSEL_ANCHORS.carousel[0], 0.65, CAROUSEL_ANCHORS.carousel[2]];
    }
    if (key === 'easel' || key === 'easel_canvas') {
      return [CAROUSEL_ANCHORS.easel[0], 1.32, CAROUSEL_ANCHORS.easel[2]];
    }
    if (key === 'bench' || key === 'gazebo') {
      return [CAROUSEL_ANCHORS.benchSeat[0], 0.85, CAROUSEL_ANCHORS.benchSeat[2]];
    }
    if (key === 'mailbox' || key === 'letters') {
      return [CAROUSEL_ANCHORS.mailbox[0], 1.05, CAROUSEL_ANCHORS.mailbox[2]];
    }
    if (key === 'garden' || key === 'flowers') {
      return [CAROUSEL_ANCHORS.garden[0], 0.35, CAROUSEL_ANCHORS.garden[2]];
    }
    if (key === 'ball') {
      return worldStore.anim.ballWorldPos
        ? [
            worldStore.anim.ballWorldPos[0],
            worldStore.anim.ballWorldPos[1],
            worldStore.anim.ballWorldPos[2],
          ]
        : [CAROUSEL_ANCHORS.ball[0], 0.28, CAROUSEL_ANCHORS.ball[2]];
    }
    if (key === 'sky' || key === 'clouds' || key === 'butterflies') {
      return [0.4, 2.3, -0.4];
    }
  }

  if (key === 'sun') return [-1.85, 2.95, -7.2];
  if (key === 'sky' || key === 'clouds') return [0, 3.4, -7.6];
  if (key === 'floor' || key === 'floor_canvas') {
    return [LANDMARKS.floorCenter.x, 0.1, LANDMARKS.floorCenter.z];
  }
  if (key === 'easel' || key === 'easel_canvas') {
    return [LANDMARKS.easelCenter.x, 1.45, LANDMARKS.easelCenter.z];
  }
  if (key === 'bench') return [LANDMARKS.benchSeat.x, 0.85, LANDMARKS.benchSeat.z];
  if (key === 'mailbox') return [LANDMARKS.mailbox.x, 1.05, LANDMARKS.mailbox.z];
  if (key === 'tree' || key === 'wind_chime' || key === 'chime') {
    return [-2.7, 1.65, -5.45];
  }
  if (key === 'lamp' || key === 'streetlamp' || key === 'lantern') {
    return [2.55, 2.35, -5.0];
  }
  if (key === 'puddle' || key === 'boat' || key === 'paper_boat') {
    return [LANDMARKS.puddle.x, 0.18, LANDMARKS.puddle.z];
  }
  if (key === 'sprout' || key === 'plant' || key === 'pot') {
    return [LANDMARKS.sprout.x, 0.52, LANDMARKS.sprout.z];
  }
  if (key === 'books' || key === 'notebooks') {
    return [LANDMARKS.books.x, 0.35, LANDMARKS.books.z];
  }
  if (key === 'carousel' || key === 'music_box') {
    return [LANDMARKS.carousel.x, 0.65, LANDMARKS.carousel.z];
  }
  if (key === 'garden' || key === 'flowers') {
    return [LANDMARKS.garden.x, 0.35, LANDMARKS.garden.z];
  }

  const prop = worldStore
    .getState()
    .props.find(
      (p) =>
        p.id.toLowerCase() === key ||
        p.name.toLowerCase() === key ||
        p.kind.toLowerCase() === key,
    );
  if (prop) {
    return [prop.position[0], 0.45, prop.position[2]];
  }
  return null;
}

/**
 * Interruptible sequential action playback runner.
 * Smoothly executes choreographed multi-beat AI turns across all 15 action types.
 */
class ActionRunner {
  private abortController: AbortController | null = null;
  private running = false;

  public isBusy(): boolean {
    return this.running;
  }

  public cancelCurrent(): void {
    if (this.abortController) {
      this.abortController.abort();
      this.abortController = null;
    }
    worldStore.setChatBusy(false);
    worldStore.anim.isDrawing = false;
    worldStore.anim.isCrouching = false;
    worldStore.anim.handDrawWorldPos = null;
    worldStore.anim.handInteractTarget = null;
    worldStore.setThinking(false);
    this.running = false;
  }

  /** Runs an embodied neural brain autonomous beat (0 LLM calls, silent in transcript) */
  public async runBrainBeat(response: CompanionResponse): Promise<void> {
    if (this.running) return;
    const controller = new AbortController();
    this.abortController = controller;
    this.running = true;
    try {
      await this.executeResponse(response, controller.signal, {
        tier: 'mi_brain',
        latencyMs: 0,
        skipTranscript: true,
      });
    } catch (err) {
      if ((err as Error)?.name !== 'AbortError') {
        console.error('[actionRunner:mi_brain]', err);
      }
    } finally {
      if (this.abortController === controller) {
        this.running = false;
        worldStore.anim.isDrawing = false;
        worldStore.anim.isCrouching = false;
        worldStore.anim.handDrawWorldPos = null;
        worldStore.anim.handInteractTarget = null;
        worldStore.setAutoCameraTarget(null);
      }
    }
  }

  /**
   * Converts any classified Neural Ears intent into a rich multi-beat offline CompanionResponse (0 Cloud LLM calls).
   */
  private async buildResponseForEarsIntent(
    intent: EarsIntentId,
    cleanInput: string,
  ): Promise<CompanionResponse | null> {
    const st = worldStore.getState();
    const lower = cleanInput.toLowerCase();

    switch (intent) {
      case 'landmark_lamp':
        return {
          mood: 'happy',
          steps: [
            { type: 'interact_landmark', landmark: 'lamp' },
            {
              type: 'speak',
              text: st.lanternBoosted
                ? '...dimming the lamp.'
                : '...warm light.',
              emotion: 'happy',
            },
          ],
        };
      case 'landmark_tree':
        return {
          mood: 'curious',
          steps: [
            { type: 'interact_landmark', landmark: 'tree' },
            { type: 'speak', text: '...wind chimes.', emotion: 'curious' },
          ],
        };
      case 'landmark_puddle':
        return {
          mood: 'happy',
          steps: [
            { type: 'interact_landmark', landmark: 'puddle' },
            { type: 'speak', text: 'splash! there goes the little paper boat!', emotion: 'happy' },
          ],
        };
      case 'landmark_sprout':
        return {
          mood: 'happy',
          steps: [
            { type: 'interact_landmark', landmark: 'sprout' },
            { type: 'speak', text: 'drip, drip... grow nice and tall, little sprout!', emotion: 'happy' },
          ],
        };
      case 'landmark_books':
        return {
          mood: 'focused',
          steps: [
            { type: 'interact_landmark', landmark: 'books' },
            { type: 'speak', text: 'flipping through the quiet notebook pages...', emotion: 'focused' },
          ],
        };
      case 'landmark_sun':
        return {
          mood: 'curious',
          steps: [
            { type: 'interact_landmark', landmark: 'sun' },
            { type: 'speak', text: 'hi up there, little paper sun!', emotion: 'curious' },
          ],
        };
      case 'landmark_mailbox':
        return {
          mood: 'curious',
          steps: [
            { type: 'interact_landmark', landmark: 'mailbox' },
            {
              type: 'speak',
              text:
                st.mailboxLetters.length > 0
                  ? `checking the mailbox—there are ${st.mailboxLetters.length} notes tucked inside!`
                  : 'peeking inside the mailbox... nice and empty for now.',
              emotion: 'curious',
            },
          ],
        };
      case 'atmosphere_morning':
        return {
          mood: 'happy',
          steps: [
            { type: 'set_atmosphere', timeOfDay: 'morning' },
            { type: 'speak', text: 'fresh bright morning paper light!', emotion: 'happy' },
          ],
        };
      case 'atmosphere_golden':
        return {
          mood: 'happy',
          steps: [
            { type: 'set_atmosphere', timeOfDay: 'golden' },
            { type: 'speak', text: 'warm golden-hour light... cozy.', emotion: 'happy' },
          ],
        };
      case 'atmosphere_twilight':
        return {
          mood: 'curious',
          steps: [
            { type: 'set_atmosphere', timeOfDay: 'twilight' },
            { type: 'speak', text: 'quiet twilight sky coming right up...', emotion: 'curious' },
          ],
        };
      case 'weather_breeze':
        return {
          mood: 'happy',
          steps: [
            { type: 'set_atmosphere', weather: 'breeze' },
            { type: 'speak', text: 'gentle clear breeze again.', emotion: 'happy' },
          ],
        };
      case 'weather_petals':
        return {
          mood: 'happy',
          steps: [
            { type: 'set_atmosphere', weather: 'petals' },
            { type: 'speak', text: 'ooh, floating petals everywhere!', emotion: 'happy' },
          ],
        };
      case 'weather_drizzle':
        return {
          mood: 'curious',
          steps: [
            { type: 'set_atmosphere', weather: 'drizzle' },
            { type: 'speak', text: 'soft little rain drops on the paper...', emotion: 'curious' },
          ],
        };
      case 'appearance_hat_toggle': {
        const wantOff = /\b(off|remove|without|no hat|no beret)\b/.test(lower);
        const wantOn = /\b(on|wear|put)\b/.test(lower);
        const nextHat = wantOff ? false : wantOn ? true : !st.settings.wearHat;
        return {
          mood: 'neutral',
          steps: [
            { type: 'change_appearance', wearHat: nextHat },
            {
              type: 'speak',
              text: nextHat ? '...hat on.' : '...hat off.',
              emotion: 'neutral',
            },
          ],
        };
      }
      case 'appearance_style_change': {
        const hairMatch = lower.match(/\b(walnut|espresso|auburn|honey|midnight)\b/);
        const outfitMatch = lower.match(/\b(sage|terracotta|cobalt|plum)\b/);
        const outfits = ['sage', 'terracotta', 'cobalt', 'plum'] as const;
        const nextOutfit =
          (outfitMatch?.[1] as (typeof outfits)[number] | undefined) ??
          outfits[(outfits.indexOf(st.settings.outfitTheme) + 1) % outfits.length];
        return {
          mood: 'happy',
          steps: [
            {
              type: 'change_appearance',
              outfitTheme: nextOutfit,
              ...(hairMatch
                ? {
                    hairColor: hairMatch[1] as
                      | 'walnut'
                      | 'espresso'
                      | 'auburn'
                      | 'honey'
                      | 'midnight',
                  }
                : {}),
            },
            { type: 'speak', text: `...${nextOutfit} ink tones.`, emotion: 'happy' },
          ],
        };
      }
      case 'toy_music_box': {
        return {
          mood: 'happy',
          steps: [
            { type: 'spawn_prop', propKind: 'music_box' },
            { type: 'speak', text: '...winding the carousel.', emotion: 'happy' },
          ],
        };
      }
      case 'toy_ball': {
        const existing = st.props.find((p) => p.kind === 'ball');
        return {
          mood: 'happy',
          steps: existing
            ? [
                { type: 'interact_prop', propId: existing.id, interaction: 'kick' },
                { type: 'speak', text: '...it rolled.', emotion: 'happy' },
              ]
            : [
                { type: 'spawn_prop', propKind: 'ball' },
                { type: 'speak', text: "...it's the ball.", emotion: 'happy' },
              ],
        };
      }
      case 'toy_dice': {
        const existing = st.props.find((p) => p.kind === 'dice');
        return {
          mood: 'curious',
          steps: existing
            ? [
                { type: 'interact_prop', propId: existing.id, interaction: 'roll' },
                { type: 'speak', text: '...rolling it.', emotion: 'curious' },
              ]
            : [
                { type: 'spawn_prop', propKind: 'dice' },
                { type: 'speak', text: '...the little die.', emotion: 'curious' },
              ],
        };
      }
      case 'toy_other': {
        const kind = /\b(plane|paper plane)\b/.test(lower)
          ? 'paper_plane'
          : /\b(tea|teacup)\b/.test(lower)
            ? 'teacup'
            : /\b(bubble|wand)\b/.test(lower)
              ? 'bubble_wand'
              : /\b(ukulele|guitar)\b/.test(lower)
                ? 'ukulele'
                : /\b(telescope)\b/.test(lower)
                  ? 'telescope'
                  : /\b(camera)\b/.test(lower)
                    ? 'camera'
                    : /\b(bell)\b/.test(lower)
                      ? 'bell'
                      : 'pinwheel';
        return {
          mood: 'happy',
          steps: [
            { type: 'spawn_prop', propKind: kind },
            { type: 'speak', text: `ooh! brought out a ${kind.replace('_', ' ')}!`, emotion: 'happy' },
          ],
        };
      }
      case 'walk_bench':
        return {
          mood: 'neutral',
          steps: [
            { type: 'move_to', target: 'bench' },
            { type: 'speak', text: '...taking a cozy seat on the bench.', emotion: 'neutral' },
          ],
        };
      case 'walk_easel':
        return {
          mood: 'curious',
          steps: [
            { type: 'move_to', target: 'easel' },
            { type: 'look_at', target: 'easel', ms: 800 },
            { type: 'speak', text: 'over by the easel now!', emotion: 'curious' },
          ],
        };
      case 'walk_floor':
        return {
          mood: 'curious',
          steps: [
            { type: 'move_to', target: 'floor' },
            { type: 'look_at', target: 'scan_floor', ms: 800 },
            { type: 'speak', text: 'on the floor sketchbook!', emotion: 'curious' },
          ],
        };
      case 'walk_center':
        return {
          mood: 'happy',
          steps: [
            { type: 'move_to', target: 'center' },
            { type: 'emote', emotion: 'happy', gesture: 'wave' },
            { type: 'speak', text: 'right here in the middle!', emotion: 'happy' },
          ],
        };
      case 'canvas_stamp_grid': {
        const target = /\beasel\b/.test(lower) ? 'easel' : 'floor';
        return {
          mood: 'focused',
          steps: [
            { type: 'move_to', target },
            { type: 'stamp_template', canvas: target, template: 'grid' },
            { type: 'speak', text: 'stamped a fresh 3x3 grid! draw your X whenever you’re ready.', emotion: 'focused' },
          ],
        };
      }
      case 'canvas_clear': {
        const target = /\beasel\b/.test(lower) ? 'easel' : st.activeCanvas;
        return {
          mood: 'neutral',
          steps: [
            { type: 'move_to', target },
            { type: 'draw', canvas: target, operations: [{ op: 'clear' }] },
            { type: 'speak', text: 'all clean—fresh white paper!', emotion: 'neutral' },
          ],
        };
      }
      case 'write_mailbox_note': {
        const quoted =
          cleanInput.match(/["“]([^"”]{2,90})["”]/)?.[1] ??
          cleanInput.replace(/^.*?(?:saying|that says|note:?)\s+/i, '').trim();
        const noteText = (quoted && quoted.length >= 2 && quoted !== cleanInput ? quoted : 'hello from our paper world!').slice(0, 90);
        return {
          mood: 'happy',
          steps: [
            { type: 'write_mailbox_note', note: noteText },
            { type: 'speak', text: `tucked "${noteText}" inside the mailbox!`, emotion: 'happy' },
          ],
        };
      }
      case 'emote_greet':
        return {
          mood: 'happy',
          steps: [
            { type: 'emote', emotion: 'happy', gesture: 'wave' },
            { type: 'speak', text: 'hi!! glad you’re here with me.', emotion: 'happy' },
          ],
        };
      case 'emote_playful':
        return {
          mood: 'happy',
          steps: [
            { type: 'emote', emotion: 'happy', gesture: /\bspin|twirl\b/.test(lower) ? 'spin' : 'hop' },
            { type: 'speak', text: 'whee—ta-da!!', emotion: 'happy' },
          ],
        };
      case 'sketch_doodle': {
        const target = /\beasel\b/.test(lower) ? 'easel' : 'floor';
        const drawReq = parseDrawRequestIntent(cleanInput, target);
        if (drawReq) {
          return miCortexRuntime.buildSketchResponseForRequest(
            drawReq.requestedConcept,
            drawReq.targetCanvas,
          ).response;
        }
        const concept = miCortexRuntime.pickSketchConceptFromText(cleanInput);
        return miCortexRuntime.buildOfflineSketchResponse(concept, target);
      }
      case 'play_tictactoe': {
        const target = /\beasel\b/.test(lower) ? 'easel' : 'floor';
        const resp = await miCortexRuntime.playOfflineTicTacToeTurn(target, true);
        return (
          resp ?? {
            mood: 'focused',
            steps: [
              { type: 'move_to', target },
              { type: 'stamp_template', canvas: target, template: 'grid' },
              { type: 'speak', text: 'grid’s ready! draw an X and i’ll play O.', emotion: 'focused' },
            ],
          }
        );
      }
      case 'open_conversation':
      default:
        return null;
    }
  }

  private offlineReplyCursor = 0;

  /**
   * Returns up to the last `maxExchanges` (1-2) completed (user -> assistant) exchanges
   * in chronological order prior to the current turn for lightweight local chat continuity.
   */
  private getRecentVoiceExchanges(maxExchanges = 2): VoiceExchangeTurn[] {
    const transcript = worldStore.getState().transcript;
    if (!transcript || transcript.length < 2) return [];
    const pairs: VoiceExchangeTurn[] = [];
    let i = transcript.length - 1;
    while (i >= 1 && pairs.length < maxExchanges) {
      const msg = transcript[i];
      if (msg.role === 'companion' && msg.text.trim()) {
        let matchedUserIdx = -1;
        for (let j = i - 1; j >= 0; j--) {
          if (transcript[j].role === 'user' && transcript[j].text.trim()) {
            matchedUserIdx = j;
            break;
          }
          if (transcript[j].role === 'companion') break;
        }
        if (matchedUserIdx >= 0) {
          pairs.push({
            user: transcript[matchedUserIdx].text.trim(),
            assistant: msg.text.trim(),
          });
          i = matchedUserIdx - 1;
          continue;
        }
      }
      i -= 1;
    }
    return pairs.reverse();
  }

  /**
   * Commits private inner thought, optional remembered fact / diary note, and world-trigger
   * side effects from a parsed single-pass `CognitivePacket`.
   */
  private applyCognitivePlanSideEffects(
    plan: CognitiveExecutionPlan,
    options: { allowWorldActions: boolean; fromUserChat?: boolean },
  ): ActionStep[] {
    if (plan.thought) {
      miMindStream.recordCurrentThought(plan.thought);
      miMindStream.pushThought('DECIDE', plan.thought, 'inner_thought', false, true);
    }
    if (plan.memoryToAdd && isEligibleFactualMemory(plan.memoryToAdd, 'llm_reflection')) {
      worldStore.addMemory(plan.memoryToAdd, 'fact');
      void miWorldModel.teachFact(plan.memoryToAdd, 'remembered');
      miBrainWorker.syncMemories(normalizeMemoryItemsToRecords(worldStore.getState().memories));
      onnxSenses.logMemoryEvent(`[MEM] Saved cognitive memory: "${plan.memoryToAdd}"`);
    }
    if (plan.diaryNoteToAdd) {
      worldStore.addDiaryEntry(plan.diaryNoteToAdd, plan.mood);
    }

    // Structured Slot 1 expression & physical intent directives:
    // Hold LLM chat expression priority for ~7s (`LLM_CHAT_EXPRESSION_TTL_MS`) so generic
    // dialogue-keyword emotes or passive drives cannot immediately overwrite it!
    if (plan.directiveExpr) {
      worldStore.triggerTimedReaction(
        plan.directiveExpr,
        LLM_CHAT_EXPRESSION_TTL_MS,
        'none',
        null,
        { priority: 'chat_llm' },
      );
    }
    if (options.allowWorldActions && plan.directiveIntent && plan.directiveIntent !== 'none') {
      miAutonomousLife.executeSlot1DirectiveIntent(plan.directiveIntent, {
        fromUserChat: Boolean(options.fromUserChat),
      });
    }

    const extraSteps: ActionStep[] = [];
    if (options.allowWorldActions) {
      extraSteps.push(...plan.stepsBeforeSpeak);
      if (plan.windCarousel) {
        worldStore.windCarousel('companion');
      }
      if (plan.playBall) {
        const existingBall = worldStore.getState().props.find((p) => p.kind === 'ball');
        extraSteps.push(
          existingBall
            ? { type: 'interact_prop', propId: existingBall.id, interaction: 'kick' }
            : { type: 'spawn_prop', propKind: 'ball' },
        );
      }
    }
    return extraSteps;
  }

  /**
   * Zero-Silence Voice Wrapper + Hard Hallucination Guard + Single-Pass Cognitive JSON:
   * 1. Logs `[VOICE FACT]` to the Runtime Log.
   * 2. Priority A: Native C++ `llama.cpp` GGUF engine (Android APK) with GBNF Cognitive JSON.
   *    Priority B: Isolated Web Preview ONNX Voice LLM (plain grounded fact prompt).
   * 3. Validates spoken reply against `requiredKeywords` + positive-fact negation + filler guard.
   * 4. If rejected or empty, logs `[VOICE GUARD]` and immediately speaks the grounded neural line.
   */
  private async speakWithVoiceFallback(params: {
    cleanInput: string;
    verifiedFact: string;
    requiredKeywords?: readonly string[];
    isPositiveFact?: boolean;
    neuralFallbackLine: string;
    mood: CompanionMood;
    gesture?: CompanionGesture;
    signal: AbortSignal;
    latencyMs: number;
    actionSummary: string;
    extraStepsBeforeSpeak?: ActionStep[];
    includeLastExchange?: boolean;
  }): Promise<void> {
    let spokenLine = params.neuralFallbackLine;
    let chosenMood: CompanionMood = params.mood;
    let chosenGesture: CompanionGesture | undefined = params.gesture;
    let voiceLabel = 'Neural';
    let tokenCount = estimateTokenCount(spokenLine);
    let totalLatencyMs = params.latencyMs;

    const surpriseCtx = miActiveInference.formatSurpriseContextForLlm();
    const enrichedVerifiedFact = surpriseCtx
      ? `${params.verifiedFact} ${surpriseCtx}.`
      : params.verifiedFact;

    onnxSenses.logVoiceFact(enrichedVerifiedFact);

    let nativeSourceLabel: string | undefined;
    let captureId: string | undefined;
    const visionSnapNow = miFirstPersonVision.getSnapshot();
    const topClipNow = visionSnapNow.clipInterpretations[0]?.label ?? null;
    const activeInfSnap = miActiveInference.getSnapshot();
    const changeDelta = miActiveInference.getActiveChangeDelta();
    const workingMemory = miWorkingMemory.formatForHeader();
    const topMemories = formatTopMemoriesForHeader(
      worldStore.getState().memories,
      params.cleanInput,
      null,
      3,
      { excludeLegacyMeadow: carouselLiveRef.enabled },
    );
    const returnNote = miPresence.peekReturnNote();

    if (miNativeLlm.isReady()) {
      worldStore.setThinking(true);
      const stSnap = worldStore.getState();
      const brainSnapNow = miBrainRuntime.getUiSnapshot();
      const emotionContext = miEmotionState.formatSlot1EmotionHeader({
        affection: brainSnapNow.drives.attachment,
        focusTarget: worldStore.anim.focusTarget?.label ?? topClipNow ?? 'clearing',
        weather: stSnap.settings.weather,
      });
      const liveSensoryPacket = collectLiveSensoryPacket({
        queryText: params.cleanInput,
        recalledMemoriesOverride: topMemories ? [topMemories] : undefined,
      });
      const nativeGen = await miNativeLlm.generateCognitivePacket({
        verifiedFact: enrichedVerifiedFact,
        mood: params.mood,
        userMessage: params.cleanInput,
        recentExchanges: this.getRecentVoiceExchanges(params.includeLastExchange === false ? 1 : 4),
        mode: 'inspect',
        sees: topClipNow,
        recalled: topMemories,
        surprisePct: activeInfSnap.currentSurprisePct,
        changeDelta,
        workingMemory,
        returnNote,
        emotionContext,
        avatarPresence: formatAvatarPresenceForLlm(userAvatarPresence),
        sensoryPacket: liveSensoryPacket.text,
      });
      if (nativeGen) {
        onnxSenses.logVoiceRaw(nativeGen.modelLabel, nativeGen.rawText);
        // Only enforce strict anti-hallucination keyword guard on negative facts (e.g. blank easel/floor);
        // NEVER reject a natural contextual LLM reply just because it didn't repeat robotic object IDs!
        const enforcedKeywords =
          params.isPositiveFact === false ? (params.requiredKeywords ?? []) : [];
        const verdict = verifyGroundedVoiceReply({
          rawReply: nativeGen.packet.reply,
          cleanedReply: nativeGen.packet.reply,
          requiredKeywords: enforcedKeywords,
          verifiedFact: params.verifiedFact,
          isPositiveFact: params.isPositiveFact,
        });
        onnxSenses.logTrace(
          'LLM',
          `[INSPECT VERDICT] accepted=${verdict.accepted} reason=${verdict.reason} isPositive=${String(params.isPositiveFact)} enforcedKw=[${enforcedKeywords.join(',')}] reply="${nativeGen.packet.reply}"`,
          verdict.accepted ? 'ok' : 'warn',
        );
        if (verdict.accepted && nativeGen.packet.reply.length >= 2) {
          const plan = cognitivePacketToExecutionPlan(nativeGen.packet, {
            allowWorldActions: true,
          });
          const extraActionSteps = this.applyCognitivePlanSideEffects(plan, {
            allowWorldActions: true,
            fromUserChat: true,
          });
          if (extraActionSteps.length > 0 && params.extraStepsBeforeSpeak) {
            params.extraStepsBeforeSpeak.push(...extraActionSteps);
          } else if (extraActionSteps.length > 0) {
            params.extraStepsBeforeSpeak = extraActionSteps;
          }
          spokenLine = normalizeMiVoiceReply(plan.reply);
          chosenMood = plan.mood;
          if (plan.gesture !== 'none') chosenGesture = plan.gesture;
          voiceLabel = nativeGen.modelLabel;
          nativeSourceLabel = nativeGen.badgeLabel;
          tokenCount = nativeGen.tokenCount;
          totalLatencyMs = nativeGen.latencyMs;
          captureId = miDistillationStore.recordCompletedTurn({
            sourceModel: nativeGen.modelLabel,
            isCloudApi: false,
            messages: [
              ...nativeGen.messages,
              { role: 'assistant', content: nativeGen.compactAssistantJson },
            ],
          });
        } else {
          onnxSenses.logVoiceGuardRejection(nativeGen.packet.reply || nativeGen.rawText);
        }
      }
    }

    if (!captureId) {
      spokenLine = normalizeMiVoiceReply(spokenLine);
      const fallbackHeader = formatDynamicStateHeader({
        near: params.verifiedFact.slice(0, 72),
        mood: chosenMood,
        sees: topClipNow,
        recalled: topMemories,
        surprisePct: activeInfSnap.currentSurprisePct,
        changeDelta,
        workingMemory,
        returnNote,
      });
      const fallbackMessages: VoiceChatMessage[] = [
        { role: 'system', content: YUMI_STATIC_SYSTEM_PROMPT },
        { role: 'user', content: `${fallbackHeader}\n${params.cleanInput}` },
        {
          role: 'assistant',
          content: formatPacketToCompactJson({
            thought: '',
            mood: toCognitiveMood(chosenMood),
            action: 'none',
            target: 'none',
            memory: '',
            reply: spokenLine,
          }),
        },
      ];
      captureId = miDistillationStore.recordCompletedTurn({
        sourceModel: voiceLabel,
        isCloudApi: false,
        messages: fallbackMessages,
      });
    }

    miPresence.consumeReturnNote();
    worldStore.setThinking(false);
    onnxSenses.logVoiceReply(voiceLabel, tokenCount, params.actionSummary);

    const steps: ActionStep[] = [
      ...(params.extraStepsBeforeSpeak ?? []),
      ...(chosenGesture && chosenGesture !== 'none'
        ? [{ type: 'emote' as const, emotion: chosenMood, gesture: chosenGesture }]
        : []),
      { type: 'speak', text: spokenLine, emotion: chosenMood },
    ];

    await this.executeResponse(
      {
        mood: chosenMood,
        steps,
      },
      params.signal,
      {
        tier: 'mi_brain',
        sourceLabel: nativeSourceLabel,
        latencyMs: totalLatencyMs,
        actionSummary: nativeSourceLabel
          ? `native llm · ${params.actionSummary}`
          : `${voiceLabel} · ${params.actionSummary}`,
        captureId,
      },
    );
  }

  /**
   * Grounded, varied offline conversational reply (never defaults to generic blush!).
   * Tier 3: ALWAYS uses a loaded Offline Local Voice LLM (LFM2.5-350M / Qwen2.5 / SmolLM2 / etc.)
   *         with a compact 1-line Fact block + BGE memory recall (> 0.62) + last 1-2 short exchanges.
   * Tier 4: Instant Built-In Fast Neural Voice fallback when no LLM is loaded (or guard rejects).
   */
  private async buildGroundedOfflineReply(
    cleanInput: string,
    sentiment: string,
    queryVec?: Float32Array,
    freshSpatialNote?: string | null,
  ): Promise<{
    response: CompanionResponse;
    summary: string;
    voiceLabel: string;
    sourceLabel?: string;
    latencyMs?: number;
    tokenCount: number;
    captureId?: string;
    silentActionStageLine?: string | null;
  }> {
    const stNow = worldStore.getState();
    const returnNote = miPresence.peekReturnNote();
    const activeInfSnap = miActiveInference.getSnapshot();

    // Tier 3: Native C++ llama.cpp GGUF (Android APK Slot 1) with JSON Schema + Auto-Retry
    if (miNativeLlm.isReady()) {
      const mood: CompanionMood =
        sentiment === 'scold'
          ? 'sad'
          : sentiment === 'praise' || miCortexRuntime.getUiSnapshot().episodicAffinity >= 0.15
            ? 'happy'
            : 'curious';
      const visionSnap = miFirstPersonVision.getSnapshot();
      const topClip = visionSnap.clipInterpretations[0]?.label ?? null;
      const nearby = miWorldModel
        .getPerceivedObjects()
        .filter((o) => o.category !== 'sky')
        .slice(0, 2);
      const nearText =
        nearby.length > 0
          ? nearby
              .map(
                (o) =>
                  `${o.taughtNickname ?? `the ${o.canonicalName}`} (${o.distance.toFixed(1)}m ${o.relativeDir})`,
              )
              .join(' and ')
          : 'the quiet paper courtyard';
      const compactNear =
        nearby.length > 0
          ? nearby.map((o) => o.taughtNickname ?? o.canonicalName).join(', ')
          : 'paper clearing';

      const activeDrawingSurface: 'easel' | 'floor' | null =
        stNow.lastActiveCanvas === 'easel' && stNow.easelDataUrl
          ? 'easel'
          : stNow.lastActiveCanvas === 'ground' && stNow.floorDataUrl
            ? 'floor'
            : stNow.easelDataUrl
              ? 'easel'
              : stNow.floorDataUrl
                ? 'floor'
                : null;
      const preferredPerc = activeDrawingSurface
        ? miWorldModel.getDrawingPerception(activeDrawingSurface)
        : null;

      // Hybrid semantic concept + TF-IDF recall off main thread (Core + Episodic merged)
      const memRecordsSlot1 = normalizeMemoryItemsToRecords(stNow.memories);
      miBrainWorker.syncMemories(memRecordsSlot1);
      const semanticResSlot1 = await miBrainWorker.queryMemoriesAsync(cleanInput, 4);
      const excludeLegacy = carouselLiveRef.enabled;
      const semanticHitsSlot1 = excludeLegacy
        ? semanticResSlot1.hits.filter((h) => !isLegacyMeadowMemoryText(h.record.text))
        : semanticResSlot1.hits;
      if (semanticHitsSlot1.length > 0) {
        miSemanticMemoryStore.recordRecall(cleanInput, semanticHitsSlot1);
      }
      const rawRecalledHits = queryVec
        ? miWorldModel.retrieveRelevantMemories(queryVec, 3, 0.55)
        : [];
      const recalledHits = excludeLegacy
        ? rawRecalledHits.filter((h) => !isLegacyMeadowMemoryText(h.memory.text))
        : rawRecalledHits;
      onnxSenses.logTrace(
        'MEM',
        `[MEMORY RECALL] excludeLegacy=${excludeLegacy} totalStored=${stNow.memories.length} | semHits=${semanticResSlot1.hits.length}->${semanticHitsSlot1.length}: [${semanticResSlot1.hits.map((h) => `${h.record.tier}(score=${h.score.toFixed(2)},sem=${h.semanticSimilarity.toFixed(2)}${excludeLegacy && isLegacyMeadowMemoryText(h.record.text) ? ',FILTERED_LEGACY' : ''}):"${h.record.text.slice(0, 48)}"`).join(' | ') || 'none'}] | vecHits=${rawRecalledHits.length}->${recalledHits.length}: [${rawRecalledHits.map((h) => `${h.memory.kind}(sim=${h.similarity.toFixed(2)}${excludeLegacy && isLegacyMeadowMemoryText(h.memory.text) ? ',FILTERED_LEGACY' : ''}):"${h.memory.text.slice(0, 48)}"`).join(' | ') || 'none'}]`,
      );
      const recalledMem = recalledHits[0] && recalledHits[0].similarity >= 0.62
        ? recalledHits[0].memory
        : null;
      const mergedRecalledCards = [
        ...semanticHitsSlot1.slice(0, 3).map((h) => ({
          id: `sem_${h.record.id}`,
          label:
            h.matchedClusters.length > 0
              ? `semantic · ${h.matchedClusters[0]}`
              : h.record.tier,
          text: h.record.text,
          relevancePct: Math.max(1, Math.min(99, Math.round(h.score * 100))),
        })),
        ...recalledHits.map((h) => ({
          id: h.memory.id,
          label: h.memory.kind || 'memory',
          text: h.memory.text,
          relevancePct: Math.round(h.similarity * 100),
        })),
      ].slice(0, 4);
      if (mergedRecalledCards.length > 0) {
        miMindStream.recordRecalledMemories(mergedRecalledCards);
      }
      const semanticPromptSummary =
        semanticHitsSlot1.length > 0
          ? semanticHitsSlot1
              .slice(0, 2)
              .map((h) => h.record.text)
              .join('; ')
          : null;
      const topMemories = formatTopMemoriesForHeader(
        stNow.memories,
        cleanInput,
        semanticPromptSummary ?? recalledMem?.text ?? null,
        3,
        { excludeLegacyMeadow: excludeLegacy },
      );

      const baseVerifiedFact = buildCompactChatFactLine({
        mood,
        facingOrNearSummary: nearText,
        topClipLabel: topClip,
        activeDrawingLabel: preferredPerc?.label ?? null,
        activeDrawingSurface,
        recalledMemoryText: topMemories,
      });
      const surpriseCtx = miActiveInference.formatSurpriseContextForLlm();
      // Keep Built-In Neural Cortex GRU & Hopfield memory synchronized with every Slot 1 turn
      // and pass its subconscious mood + Hopfield associations as compact context to Slot 1.
      const stLlm = worldStore.getState();
      const brainSnapLlm = miBrainRuntime.getUiSnapshot();
      const todNormLlm =
        stLlm.settings.timeOfDay === 'morning'
          ? 0.25
          : stLlm.settings.timeOfDay === 'golden'
            ? 0.65
            : 1.0;
      const weatherNormLlm =
        stLlm.settings.weather === 'breeze' ? 0 : stLlm.settings.weather === 'petals' ? 0.5 : 1;
      const cortexTurn = miBuiltInCortex.processEvent({
        text: cleanInput,
        slot2Embedding: queryVec,
        drives: {
          curiosity: brainSnapLlm.drives.curiosity,
          loneliness: brainSnapLlm.drives.loneliness,
          energy: brainSnapLlm.drives.energy,
          affection: brainSnapLlm.drives.attachment,
          surprise: Math.min(1, (activeInfSnap.currentSurprisePct ?? 0) / 100),
          timeOfDayNorm: todNormLlm,
          weatherNorm: weatherNormLlm,
          focusDistanceNorm: Math.min(1, (worldStore.anim.cameraProximity ?? 5) / 14),
        },
        eventLabel: `slot1 · ${cleanInput.slice(0, 24)}`,
        storeInHopfield: cleanInput.split(/\s+/).length >= 3,
        hopfieldMeta: {
          topic: cleanInput.replace(/[?!.]+$/g, '').slice(0, 42).toLowerCase(),
          emotionTag: mood,
          landmark: (compactNear || 'clearing').slice(0, 24),
          snippet: cleanInput.slice(0, 96),
          rewardValence: sentiment === 'praise' ? 0.7 : sentiment === 'scold' ? -0.5 : 0.25,
        },
        hopfieldTopK: 4,
        emitUi: true,
      });
      const cortexCtx = formatBuiltInCortexContextForLlm(
        cortexTurn.output,
        cortexTurn.hopfieldHits,
      );
      const recentEvtsLlm = worldStore
        .getState()
        .recentEvents.slice(-3)
        .map((e: string) => e.replace(/^\[|\]$/g, '').trim())
        .filter(Boolean);
      const recentEvtLine =
        recentEvtsLlm.length > 0 ? `Just happened: ${recentEvtsLlm.join('; ')}.` : '';
      const verifiedFact = [
        baseVerifiedFact,
        freshSpatialNote ? `${freshSpatialNote}` : '',
        recentEvtLine,
        surpriseCtx ? `${surpriseCtx}.` : '',
        cortexCtx,
      ]
        .filter(Boolean)
        .join(' ');

      const recentExchanges = this.getRecentVoiceExchanges(8);
      onnxSenses.logVoiceFact(verifiedFact);

      const stLive = worldStore.getState();
      const brainLive = miBrainRuntime.getUiSnapshot();
      const emotionContext = miEmotionState.formatSlot1EmotionHeader({
        affection: brainLive.drives.attachment,
        focusTarget: topClip ?? preferredPerc?.label ?? compactNear ?? 'clearing',
        weather: stLive.settings.weather,
      });

      const highConfSemanticMemories = [
        ...recalledHits
          .filter((h) => h.similarity >= 0.62)
          .map((h) => h.memory.text),
        ...semanticHitsSlot1
          .filter((h) => h.semanticSimilarity >= 0.24 && h.score >= 0.42)
          .map((h) => h.record.text),
      ].slice(0, 3);

      const liveSensoryPacket = collectLiveSensoryPacket({
        queryText: cleanInput,
        recalledMemoriesOverride:
          highConfSemanticMemories.length > 0 ? highConfSemanticMemories : undefined,
      });

      const topMoeStr = Object.entries(cortexTurn.output.moeWeights ?? {})
        .sort((a, b) => Number(b[1]) - Number(a[1]))
        .slice(0, 4)
        .map(([k, v]) => `${k}:${Number(v).toFixed(2)}`)
        .join(', ');
      onnxSenses.logTrace(
        'LLM',
        `[TURN CONTEXT] mood=${mood} sentiment=${sentiment} grudge=${miEmotionState.getGrudgeScore().toFixed(2)} | emotionHdr="${emotionContext}" | topMemories="${topMemories ?? 'none'}" | highConfMem=[${highConfSemanticMemories.map((m) => `"${m.slice(0, 48)}"`).join(', ') || 'none'}] | surprise=${activeInfSnap.currentSurprisePct ?? 0}% | cortex=${cortexTurn.output.forwardMs.toFixed(1)}ms moe=[${topMoeStr}] hopfield=${cortexTurn.hopfieldHits.length} | ctxTag="${cortexCtx}" | packetTokens~${liveSensoryPacket.approxTokens}`,
      );
      onnxSenses.logTrace('LLM', `[LIVE SCENE PACKET]\n${liveSensoryPacket.text}`);

      const nativeGen = await miNativeLlm.generateCognitivePacket({
        verifiedFact,
        mood,
        userMessage: cleanInput,
        recentExchanges,
        mode: 'chat',
        near: compactNear,
        sees: topClip ?? preferredPerc?.label ?? null,
        recalled: topMemories,
        surprisePct: activeInfSnap.currentSurprisePct,
        changeDelta: miActiveInference.getActiveChangeDelta(),
        workingMemory: miWorkingMemory.formatForHeader(),
        returnNote,
        emotionContext,
        avatarPresence: formatAvatarPresenceForLlm(userAvatarPresence),
        sensoryPacket: liveSensoryPacket.text,
      });

      if (nativeGen) {
        onnxSenses.logVoiceRaw(nativeGen.modelLabel, nativeGen.rawText);
        const hasPhysicalAction =
          nativeGen.packet.action !== 'none' ||
          (Boolean(nativeGen.packet.directiveIntent) &&
            nativeGen.packet.directiveIntent !== 'none');
        const isSilentActionTurn =
          nativeGen.packet.reply.trim().length === 0 && hasPhysicalAction;

        const isLiteRtNaturalReply =
          nativeGen.modelKey === 'litertlm' && nativeGen.packet.reply.trim().length >= 2;
        const verdict = isSilentActionTurn
          ? { accepted: true, reason: 'silent_action' }
          : isLiteRtNaturalReply
            ? { accepted: true, reason: 'litertlm_fail_safe' }
            : verifyGroundedVoiceReply({
                rawReply: nativeGen.packet.reply,
                cleanedReply: nativeGen.packet.reply,
                requiredKeywords: [],
                verifiedFact,
              });

        // Accept any clean non-empty reply OR an intentional silent physical action (`r === ""` with `a !== 'none'`)
        onnxSenses.logTrace(
          'LLM',
          `[CHAT VERDICT] accepted=${verdict.accepted} reason=${verdict.reason} isLiteRtNatural=${isLiteRtNaturalReply} isSilentAction=${isSilentActionTurn} replyLen=${nativeGen.packet.reply.length} rawAction=${nativeGen.packet.action} directiveIntent=${nativeGen.packet.directiveIntent ?? 'none'} directiveExpr=${nativeGen.packet.directiveExpr ?? 'null'}`,
          verdict.accepted ? 'ok' : 'warn',
        );
        if (verdict.accepted && (isSilentActionTurn || nativeGen.packet.reply.length >= 2)) {
          worldStore.setThinking(false);
          const plan = cognitivePacketToExecutionPlan(nativeGen.packet, {
            allowWorldActions: true,
          });
          const actionSteps = this.applyCognitivePlanSideEffects(plan, {
            allowWorldActions: true,
            fromUserChat: true,
          });
          onnxSenses.logTrace(
            'LLM',
            `[EXEC PLAN] mood=${plan.mood} gesture=${plan.gesture} reply="${plan.reply}" sideEffectSteps=[${actionSteps.map((s) => s.type).join(',') || 'none'}]`,
          );
          const effectiveActionLabel =
            nativeGen.packet.directiveIntent && nativeGen.packet.directiveIntent !== 'none'
              ? nativeGen.packet.directiveIntent
              : nativeGen.packet.action;
          const summaryTag =
            effectiveActionLabel !== 'none'
              ? `native llm · ${effectiveActionLabel}`
              : 'native llm';
          onnxSenses.logVoiceReply(nativeGen.modelLabel, nativeGen.tokenCount, summaryTag);
          const captureId = miDistillationStore.recordCompletedTurn({
            sourceModel: nativeGen.modelLabel,
            isCloudApi: false,
            messages: [
              ...nativeGen.messages,
              { role: 'assistant', content: nativeGen.compactAssistantJson },
            ],
          });
          miMindStream.recordVoiceReply({
            kvCacheHit:
              typeof nativeGen.promptMs === 'number'
                ? nativeGen.promptMs < 450
                : typeof nativeGen.latencyMs === 'number'
                  ? nativeGen.latencyMs < 1400
                  : null,
            promptMs: nativeGen.promptMs ?? nativeGen.latencyMs,
          });
          miPresence.consumeReturnNote();
          miAutonomousArcDirector.clearInterrupted();
          if (plan.reply) {
            miGameStateEngine.onMiReply(plan.reply);
          }

          const steps: ActionStep[] = [
            ...actionSteps,
            {
              type: 'emote' as const,
              emotion: plan.mood,
              gesture: plan.gesture !== 'none' ? plan.gesture : ('tilt' as const),
            },
          ];
          if (!isSilentActionTurn && plan.reply) {
            steps.push({
              type: 'speak' as const,
              text: normalizeMiVoiceReply(plan.reply),
              emotion: plan.mood,
            });
          }

          return {
            summary: summaryTag,
            voiceLabel: nativeGen.modelLabel,
            sourceLabel: nativeGen.badgeLabel,
            latencyMs: nativeGen.latencyMs,
            tokenCount: nativeGen.tokenCount,
            captureId,
            silentActionStageLine: isSilentActionTurn ? plan.silentActionStageLine : null,
            response: {
              mood: plan.mood,
              steps,
            },
          };
        }
        onnxSenses.logVoiceGuardRejection(nativeGen.packet.reply || nativeGen.rawText);
      }

      // Slot 1 WAS running, yet both Attempt 1 & Attempt 2 failed (or were rejected) — report honestly!
      const failedBadge = formatNativeModelBadgeName(miNativeLlm.getActiveModelLabel());
      const errLine =
        'hmm... my local brain had a hiccup answering that. check Settings → Mind → Runtime Log or tap Test LLM!';
      const tok = estimateTokenCount(errLine);
      onnxSenses.logVoiceReply(failedBadge, tok, 'llm error');
      return {
        summary: 'llm error (check Runtime Log)',
        voiceLabel: failedBadge,
        sourceLabel: failedBadge,
        latencyMs: miNativeLlm.getSnapshot().lastLatencyMs || 1,
        tokenCount: tok,
        response: {
          mood: 'confused',
          steps: [
            { type: 'emote', emotion: 'confused', gesture: 'tilt' },
            { type: 'speak', text: errLine, emotion: 'confused' },
          ],
        },
      };
    }

    // Tier 4: Slot 1 is NOT running — Deeper Built-In Neural Cortex Responder
    // Uses 128-dim encoder + 64-dim GRU + 2-layer Residual MLP + 256-slot Modern Hopfield Memory
    // combined with live 3D scene context for authentic multi-turn Mi replies with zero LLM downloads.
    const objects = miWorldModel.getPerceivedObjects();
    const nearest = objects[0];
    const st = worldStore.getState();
    const brainSnap = miBrainRuntime.getUiSnapshot();
    const visionSnap = miFirstPersonVision.getSnapshot();
    const workMem = miWorkingMemory.getState();
    const activeInfNow = miActiveInference.getSnapshot();

    const memRecordsBuiltIn = normalizeMemoryItemsToRecords(st.memories);
    miBrainWorker.syncMemories(memRecordsBuiltIn);
    const semanticHitsBuiltIn = mergeCoreAndEpisodicRecall(
      cleanInput,
      memRecordsBuiltIn,
      { limit: 4 },
    ).hits;
    if (semanticHitsBuiltIn.length > 0) {
      miSemanticMemoryStore.recordRecall(cleanInput, semanticHitsBuiltIn);
    }

    const recalledExternal = [
      ...semanticHitsBuiltIn.slice(0, 3).map((h) => ({
        text: h.record.text,
        score: h.score,
      })),
      ...(queryVec
        ? miWorldModel.retrieveRelevantMemories(queryVec, 3, 0.3).map((m) => ({
            text: m.memory.text,
            score: m.similarity,
          }))
        : []),
    ].slice(0, 4);

    const todNorm =
      st.settings.timeOfDay === 'morning'
        ? 0.25
        : st.settings.timeOfDay === 'golden'
          ? 0.65
          : 1.0;
    const weatherNorm =
      st.settings.weather === 'breeze' ? 0 : st.settings.weather === 'petals' ? 0.5 : 1;

    const cortexSnapNow = miBuiltInCortex.getSnapshot();
    const recentTouch: 'caress' | 'poke' | 'none' =
      brainSnap.attitudeStance === 'sulky' ||
      Date.now() < worldStore.anim.startledUntil + 15_000 ||
      cortexSnapNow.lastEventLabel.includes('poke')
        ? 'poke'
        : cortexSnapNow.lastEventLabel === 'caress' &&
            Date.now() - cortexSnapNow.updatedAt < 35_000
          ? 'caress'
          : 'none';

    const focusedLabel =
      visionSnap.primaryFocus?.label ??
      nearest?.taughtNickname ??
      nearest?.canonicalName ??
      null;

    const built = composeBuiltInReply({
      userText: cleanInput,
      userName: workMem.userName,
      recentTopic: workMem.recentTopic,
      activeGame: workMem.activeGame,
      timeOfDay: st.settings.timeOfDay,
      weather: st.settings.weather,
      focusedObject: focusedLabel,
      nearestLandmark: nearest?.taughtNickname ?? nearest?.canonicalName ?? null,
      hasDrawing: Boolean(st.floorDataUrl || st.easelDataUrl),
      drawingSummary:
        visionSnap.clipInterpretations[0]?.label ??
        (st.easelDataUrl ? 'easel sketch' : st.floorDataUrl ? 'floor chalk drawing' : null),
      butterflyNearby:
        getEffectiveButterflyCount(
          miConfigRef.current.world.butterflyCount,
          st.settings.ambientLife,
        ) > 0,
      butterflyOnMi:
        getEffectiveButterflyCount(
          miConfigRef.current.world.butterflyCount,
          st.settings.ambientLife,
        ) > 0 && worldStore.anim.butterflyPerchOnMi !== 'none',
      currentMood: st.mood,
      sulkyActive: brainSnap.attitudeStance === 'sulky' || miEmotionState.getGrudgeScore() >= 0.35,
      grudgeScore: miEmotionState.getGrudgeScore(),
      recentPokeCount: miEmotionState.getRecentPokeCount(),
      recentTouch,
      drives: {
        curiosity: brainSnap.drives.curiosity,
        loneliness: brainSnap.drives.loneliness,
        energy: brainSnap.drives.energy,
        affection: brainSnap.drives.attachment,
        surprise: Math.min(1, (activeInfNow.currentSurprisePct ?? 0) / 100),
        timeOfDayNorm: todNorm,
        weatherNorm,
        focusDistanceNorm: Math.min(1, (worldStore.anim.cameraProximity ?? 5) / 14),
      },
      slot2Embedding: queryVec ?? null,
      recalledMemories: recalledExternal,
      lastAutoDoodle: workMem.lastAutoDoodle,
      avatarPresence: userAvatarPresence,
    });

    // Update Observatory mind stream with real Hopfield hits, inner thought & 128D+GRU spectrum
    miMindStream.recordCurrentThought(built.thought);
    if (built.hopfieldHits.length > 0) {
      miMindStream.recordRecalledMemories(
        built.hopfieldHits.slice(0, 4).map((h) => ({
          id: h.meta.id,
          label: `Hopfield · ${h.meta.topic}`,
          text: h.meta.snippet,
          relevancePct: Math.max(1, Math.round(h.attentionWeight * 100)),
        })),
      );
    }
    if (!queryVec) {
      miMindStream.recordEmbeddingVector(miBuiltInCortex.getLiveSpectrum64(), 'cortex', 192);
    }
    miMindStream.recordVoiceReply({
      kvCacheHit: null,
      promptMs: built.cortexOutput.forwardMs,
    });

    const tok = estimateTokenCount(built.reply);
    onnxSenses.logTrace(
      'LLM',
      `[FALLBACK BRAIN] engine=${carouselLiveRef.enabled ? 'Carousel Mi Net' : 'Built-In Cortex'} strategy=${built.strategy} expr=${built.expressionPreset ?? 'none'} hand=${built.handPose ?? 'none'} hopfieldHits=${built.hopfieldHits.length} fwdMs=${built.cortexOutput.forwardMs.toFixed(1)}ms thought="${(built.thought ?? '').slice(0, 120)}" reply="${built.reply}"`,
    );
    onnxSenses.logVoiceReply(
      carouselLiveRef.enabled ? 'Carousel Mi Net' : 'Built-In Cortex',
      tok,
      built.strategy,
    );
    miAutonomousArcDirector.clearInterrupted();
    if (built.reply) {
      miGameStateEngine.onMiReply(built.reply);
    }
    miLastTurnInspector.recordTurn({
      userText: cleanInput,
      engine: carouselLiveRef.enabled ? 'Carousel Mi Net' : 'Built-In Cortex',
      backend: 'Local JS',
      presetId: 'built_in',
      latencyMs: Math.max(1, Math.round(built.cortexOutput.forwardMs)),
      tokensPerSec: null,
      promptTokensEst: 0,
      trimmedHistoryTurns: 0,
      activeGameLine: miGameStateEngine.formatForLiveScene(),
      bondLine: miBondStore.formatForPrompt(),
      liveSceneText: collectLiveSensoryPacket({ queryText: cleanInput }).text,
      recalledMemories: built.hopfieldHits.slice(0, 3).map((h) => h.meta.snippet),
      rawOutput: built.reply,
      parsedExpr: built.expressionPreset ?? null,
      parsedAction: built.strategy,
      guardsFired: [],
      antiEchoSim: 0,
      retryAdopted: false,
      finalReply: built.reply,
    });

    // Lock the exact nuanced 39-preset expression, hand pose, and emote chosen by Carousel Yumi Net / Built-In Cortex
    // so downstream `case 'speak'` never overwrites `cheeky_blep`, `proud_puff`, `fascinated_sparkle`, or `giggling_squint`!
    if (built.expressionPreset && built.expressionPreset !== 'neutral') {
      const builtEmote = built.emoteCue && built.emoteCue !== 'none' ? built.emoteCue : null;
      worldStore.triggerTimedReaction(
        built.expressionPreset,
        LLM_CHAT_EXPRESSION_TTL_MS,
        builtEmote,
        built.handPose,
        { priority: 'chat_llm' },
      );
      miEmotionState.setAcuteReaction(
        built.expressionPreset,
        4600,
        built.handPose,
        builtEmote,
        Date.now(),
        true,
      );
    }

    const builtSteps: ActionStep[] = [
      { type: 'emote', emotion: built.mood, gesture: built.gesture },
      { type: 'speak', text: built.reply, emotion: built.mood },
    ];
    const ca = built.carouselAction;
    if (carouselLiveRef.enabled && ca) {
      if (ca.triggerDizzy) {
        carouselStore.triggerYumiDizzy(3600);
      }
      if (ca.bumpMirror) {
        carouselStore.bumpMirrorInspect();
      }
      if (ca.windCarousel) {
        worldStore.windCarousel('companion');
        miEmotionState.recordSharedMoment('carousel');
        miBrainRuntime.syncExternalEmotionEvent('shared_moment');
      }
      if (ca.shuffleCups) {
        carouselStore.startShellGame();
        miEmotionState.recordSharedMoment('cups');
      }
      if (ca.openLatestMail) {
        carouselStore.openLatestMail();
        miEmotionState.recordSharedMoment('mail');
      }
      if (ca.dropCarried) {
        if (worldStore.getState().portableLanternCarried) {
          worldStore.togglePortableLantern('toggle_carry');
        }
        const dropped = carouselStore.dropOrThrowCarriedObject('drop');
        if (dropped !== 'none') {
          worldStore.recordPhysicalEvent(`[Mi gently set down the ${dropped.replace(/_/g, ' ')}]`);
        }
      } else if (ca.toppleBlocks) {
        carouselStore.triggerBlocksTopple();
        worldStore.recordPhysicalEvent('[Mi knocked over the halftone blocks]');
      } else if (ca.restackBlocks) {
        carouselStore.triggerBlocksRestack();
        worldStore.recordPhysicalEvent('[Mi stacked the halftone blocks back up]');
      } else if (ca.throwCarried) {
        const alreadyKind = carouselLiveRef.carriedObject;
        if (alreadyKind === 'ball' || alreadyKind === 'block') {
          const ang = worldStore.anim.facingAngle;
          carouselStore.dropOrThrowCarriedObject('throw', Math.sin(ang), Math.cos(ang), 5.6);
          worldStore.recordPhysicalEvent(`[Mi threw the ${alreadyKind} across the disc]`);
        } else if (ca.pickUpObject === 'ball' || ca.pickUpObject === 'block') {
          const objKind = ca.pickUpObject;
          const objPos =
            objKind === 'ball'
              ? (worldStore.anim.ballWorldPos ?? CAROUSEL_ANCHORS.ball)
              : carouselLiveRef.blockWorldPositions[2];
          worldStore.commandWalkTo(objPos[0], objPos[2], false);
          window.setTimeout(() => {
            if (!carouselLiveRef.enabled) return;
            carouselStore.pickUpWorldObject(objKind, 2);
            soundEngine.playLiftHeave(objKind === 'block' ? 0.85 : 0.45);
            window.setTimeout(() => {
              if (carouselLiveRef.carriedObject === objKind) {
                const ang = worldStore.anim.facingAngle + (Math.random() - 0.5) * 0.4;
                carouselStore.dropOrThrowCarriedObject('throw', Math.sin(ang), Math.cos(ang), 5.4);
                worldStore.recordPhysicalEvent(`[Mi picked up and threw the ${objKind}]`);
              }
            }, 680);
          }, 900);
        }
      } else if (ca.pickUpObject) {
        const objKind = ca.pickUpObject;
        if (objKind === 'lantern') {
          if (!worldStore.getState().portableLanternCarried) {
            worldStore.togglePortableLantern('toggle_carry');
          }
          carouselStore.pickUpWorldObject('lantern');
          soundEngine.playLiftHeave(0.65);
          worldStore.recordPhysicalEvent('[Mi lifted the warm amber lantern]');
        } else if (objKind === 'watering_can') {
          builtSteps.push({ type: 'move_to', target: 'garden' });
          window.setTimeout(() => {
            if (carouselLiveRef.enabled) {
              carouselStore.triggerWaterFlowers();
              worldStore.recordPhysicalEvent('[Mi picked up the watering can and watered the crayon flowers]');
            }
          }, 950);
        } else {
          const objPos =
            objKind === 'ball'
              ? (worldStore.anim.ballWorldPos ?? CAROUSEL_ANCHORS.ball)
              : carouselLiveRef.blockWorldPositions[2];
          worldStore.commandWalkTo(objPos[0], objPos[2], false);
          window.setTimeout(() => {
            if (!carouselLiveRef.enabled) return;
            carouselStore.pickUpWorldObject(objKind, 2);
            soundEngine.playLiftHeave(objKind === 'block' ? 0.85 : 0.45);
            worldStore.recordPhysicalEvent(`[Mi lifted and carried the ${objKind}]`);
          }, 900);
        }
      } else if (ca.kickBall) {
        const existingBall = st.props.find((p) => p.kind === 'ball');
        if (existingBall) {
          builtSteps.push({ type: 'interact_prop', propId: existingBall.id, interaction: 'kick' });
        } else {
          builtSteps.push({ type: 'move_to', target: 'ball' });
        }
      } else if (ca.walkTo) {
        builtSteps.push({ type: 'move_to', target: ca.walkTo });
      }
      if (ca.lookAt) {
        builtSteps.push({ type: 'look_at', target: ca.lookAt, ms: 950 });
      }
    }

    return {
      summary: built.actionSummary,
      voiceLabel: carouselLiveRef.enabled ? 'Carousel Mi Net' : 'Built-In Cortex',
      sourceLabel: carouselLiveRef.enabled ? 'Carousel Mi Net' : 'Built-In Cortex',
      latencyMs: Math.max(1, Math.round(built.cortexOutput.forwardMs)),
      tokenCount: tok,
      response: {
        mood: built.mood,
        steps: builtSteps,
      },
    };
  }

  /**
   * Escalate a locally-routed turn directly to Cloud Gemini when the user clicks "ask Gemini instead".
   */
  public async escalateLastToGemini(userText: string): Promise<void> {
    worldStore.setLastLocalRouteFeedback(null);
    await this.handleTurn(userText, { forceCloudGemini: true, silentUser: true });
  }

  /**
   * Teach Mi's Neural Ears a user phrase -> intent mapping on-device and immediately run that action!
   */
  public async teachLastPhraseAndExecute(
    userText: string,
    targetIntent: EarsIntentId,
  ): Promise<void> {
    await miCortexRuntime.teachEarsPhrase(userText, targetIntent);
    worldStore.setLastLocalRouteFeedback(null);
    if (targetIntent === 'open_conversation') {
      await this.handleTurn(userText, { forceCloudGemini: true, silentUser: true });
      return;
    }
    const resp = await this.buildResponseForEarsIntent(targetIntent, userText);
    if (resp) {
      await this.runBrainBeat({
        mood: 'happy',
        steps: [
          ...resp.steps,
          {
            type: 'speak',
            text: `got it!! next time you say "${userText.slice(0, 28)}", i’ll remember to ${EARS_INTENT_LABELS[targetIntent]}!`,
            emotion: 'happy',
          },
        ],
      });
    }
  }

  /**
   * Hybrid Offline-First Turn Dispatcher:
   * 1. Neural Ears (ONNX MiniLM-L6-v2 or instant pure-TS fallback) embeds sentence & pulses MoE Sentiment Bridge.
   * 2. Routes ALL world commands, offline Sketch Hand doodles, and Neural Tic-Tac-Toe 100% locally (0 Gemini calls).
   * 3. Escalates ONLY genuine open-ended conversation (or low-confidence turns / custom SVG standees) to Cloud Gemini.
   * 4. Zero crashes offline or with no API key!
   */
  public async handleTurn(
    userInput: string,
    options: { silentUser?: boolean; forceCloudGemini?: boolean } = {},
  ): Promise<void> {
    if (/^\[user_is_quiet/i.test(userInput.trim())) {
      return;
    }

    miAutonomousLife.yieldToUser('chat');
    this.cancelCurrent();
    const controller = new AbortController();
    this.abortController = controller;
    this.running = true;
    worldStore.setChatBusy(true);

    const { silentUser = false, forceCloudGemini = false } = options;
    const cleanInput = userInput.trim();

    if (!silentUser && cleanInput) {
      worldStore.showUserSubtitle(cleanInput);
      worldStore.addTranscript('user', cleanInput);
    }

    // Step 0: Instant offline Project Carousel creator slash commands & story triggers (0 Gemini calls!)
    if (!forceCloudGemini && cleanInput) {
      const slash = parseSlashCommand(cleanInput);
      if (slash) {
        const st = worldStore.getState();
        this.running = false;
        worldStore.setThinking(false);
        worldStore.setStatusError(null);

        switch (slash.kind) {
          case 'spawn_ball':
            worldStore.spawnBallWithIdentity();
            break;
          case 'remove_ball':
            worldStore.removeBallsWithIdentity();
            break;
          case 'spawn_carousel':
            worldStore.windCarousel('user');
            break;
          case 'spawn_butterflies':
            worldStore.releaseButterflyFlutter();
            break;
          case 'spawn_net':
            worldStore.equipHeldProp(st.heldProp === 'net' ? 'none' : 'net', 'slash');
            break;
          case 'spawn_gazebo':
            worldStore.toggleGazebo('slash');
            break;
          case 'spawn_tea':
            worldStore.equipHeldProp(st.heldProp === 'tea' ? 'none' : 'tea', 'slash');
            break;
          case 'spawn_garden':
            worldStore.bloomFlowerGarden('slash');
            break;
          case 'toggle_hat':
            worldStore.toggleHat();
            break;
          case 'spawn_tictactoe': {
            const tttResp = await miCortexRuntime.playOfflineTicTacToeTurn('floor', true);
            this.running = true;
            await this.executeResponse(
              tttResp ?? {
                mood: 'focused',
                steps: [
                  { type: 'move_to', target: 'floor' },
                  { type: 'stamp_template', canvas: 'floor', template: 'grid' },
                  {
                    type: 'speak',
                    text: 'grid is ready! draw an X and i will play O.',
                    emotion: 'focused',
                  },
                ],
              },
              controller.signal,
              {
                tier: 'mi_brain',
                latencyMs: 1,
                actionSummary: 'slash · /spawn tictactoe',
              },
            );
            this.running = false;
            return;
          }
          default:
            break;
        }
        worldStore.setChatBusy(false);
        return;
      }

      const lowerRaw = cleanInput.toLowerCase();
      if (
        worldStore.getState().caughtButterfly &&
        /\b(let it go|release|set it free|free (the |it|butterfly))\b/.test(lowerRaw)
      ) {
        this.running = false;
        worldStore.setChatBusy(false);
        worldStore.setThinking(false);
        worldStore.releaseCaughtButterfly();
        return;
      }
      // Only short-circuit bare literal commands (<= 5 words) when Native LLM isn't handling conversation!
      const rawWordCount = lowerRaw.split(/\s+/).filter(Boolean).length;
      if (
        !miNativeLlm.isReady() &&
        rawWordCount <= 5 &&
        !isConversationalSpatialSentence(cleanInput) &&
        /\b(wind|play|spin|turn on)\b.*\bcarousel\b|\bcarousel\b.*\b(wind|play|spin)\b/.test(lowerRaw)
      ) {
        this.running = false;
        worldStore.setChatBusy(false);
        worldStore.setThinking(false);
        worldStore.windCarousel('user');
        return;
      }

      // Live Avatar physical side-effects for direct social chat intents
      if (miConfigRef.current.avatar.avatarEnabled && userAvatarState.active) {
        if (
          /\b(hug\s+me|can\s+i\s+hug\s+you|give\s+me\s+a\s+hug|want\s+a\s+hug|need\s+a\s+hug|come\s+hug|let\s+me\s+hug|^hug!?$)\b/i.test(
            lowerRaw,
          )
        ) {
          const miPos = worldStore.anim.position;
          const dist = Math.hypot(userAvatarState.x - miPos[0], userAvatarState.z - miPos[2]);
          const cortexSnap = miBuiltInCortex.getSnapshot();
          const stNow = worldStore.getState();
          const res = requestAvatarHug(
            {
              grudgeScore: miEmotionState.getGrudgeScore(),
              loneliness: cortexSnap.moeWeights.lonely ?? 0.15,
              shyness: cortexSnap.moeWeights.shy ?? 0.25,
              isFirstPerson: userAvatarState.firstPerson,
              isNightOrSleepy:
                stNow.settings.timeOfDay === 'twilight' ||
                stNow.mood === 'sleepy',
              recentHugCount: userAvatarPresence.recentHugCount,
            },
            dist,
          );
          if (res.started) {
            this.running = false;
            worldStore.setChatBusy(false);
            worldStore.setThinking(false);
            return;
          }
        } else if (/\b(follow\s+me|come\s+walk\s+with\s+me|walk\s+with\s+me|walk\s+beside\s+me)\b/i.test(lowerRaw)) {
          setAvatarFollowMe(true);
          triggerAvatarCallMi();
        } else if (/\b(sit\s+with\s+me|sit\s+beside\s+me|come\s+sit\s+here)\b/i.test(lowerRaw)) {
          triggerAvatarSitTogether(
            [LANDMARKS.benchSeat.x, 0, LANDMARKS.benchSeat.z],
            [LANDMARKS.picnic.x, 0, LANDMARKS.picnic.z],
          );
        } else if (/\b(stay\s+here|wait\s+here|stop\s+following)\b/i.test(lowerRaw)) {
          setAvatarFollowMe(false);
        } else if (/\b(look\s+at\s+me|look\s+over\s+here|eyes\s+on\s+me)\b/i.test(lowerRaw)) {
          worldStore.anim.lookTarget = [
            userAvatarState.headPos[0],
            userAvatarState.headPos[1],
            userAvatarState.headPos[2],
          ];
          const miPos = worldStore.anim.position;
          worldStore.anim.facingAngle = Math.atan2(
            userAvatarState.x - miPos[0],
            userAvatarState.z - miPos[2],
          );
        }
      }
    }

    if (!silentUser && cleanInput) {
      const chatNow = Date.now();
      miAutonomousLife.recordUserChatTurn(chatNow, false);
      miReflectionEngine.recordUserChatTurn(chatNow);
      miBrainWorker.nudgeDrives({ loneliness: -0.45, curiosity: 0.05 });
    }

    worldStore.setThinking(true);
    worldStore.setStatusError(null);
    worldStore.setLastLocalRouteFeedback(null);
    if (!silentUser) {
      worldStore.setMood('focused');
      worldStore.triggerGesture('tilt');
    }

    try {
      const st = worldStore.getState();

      // Step 1: Run Semantic Ears embedding (Unified EmbeddingGemma 2 / BGE-Base / fallback) + Tier B1 (~1.65M) forward pass
      const embedRes = cleanInput
        ? await onnxSenses.embedText(cleanInput, { purpose: 'query' })
        : null;
      const route = embedRes
        ? miCortexRuntime.ears.classify(cleanInput, embedRes.vector)
        : null;
      if (cleanInput) {
        onnxSenses.logTrace(
          'EARS',
          `[TURN START] user="${cleanInput}" carousel=${carouselLiveRef.enabled} slot1Ready=${miNativeLlm.isReady()} slot2Ready=${onnxSenses.isUnifiedReady()} embedBackend=${embedRes?.backend ?? 'none'} embedMs=${embedRes?.latencyMs ?? 0} | earsIntent=${route?.intent ?? 'none'} conf=${route ? route.confidence.toFixed(3) : '?'} margin=${route ? route.margin.toFixed(3) : '?'} sentiment=${route?.sentiment.dominantSentiment ?? 'none'} valenceDelta=${route ? route.sentiment.valenceDelta.toFixed(3) : '?'}`,
        );
      }

      if (embedRes) {
        miCortexRuntime.processSemanticMessage(
          embedRes.vector,
          route?.intent,
          route?.sentiment.valenceDelta,
          Boolean(route && route.confidence >= 0.55),
        );
      }

      if (cleanInput) {
        const gameTransition = miGameStateEngine.onUserTurn(cleanInput);
        if (gameTransition.started20Q || gameTransition.ended20Q) {
          miBondStore.recordGameMilestone();
          onnxSenses.logTrace(
            'MEM',
            `[GAME BRAIN] 20 Questions ${gameTransition.started20Q ? 'STARTED' : 'ENDED'}`,
            'ok',
          );
        }
        if (gameTransition.solvedPictionary) {
          miBondStore.recordGameMilestone();
          onnxSenses.logTrace(
            'MEM',
            `[GAME BRAIN] Sketch Pictionary SOLVED ("${miGameStateEngine.getSnapshot().pictionary.targetLabel}")`,
            'ok',
          );
        }
        const distilledFacts = miBondStore.recordChatTurn(
          cleanInput,
          route?.sentiment.dominantSentiment ?? 'neutral',
          { excludeLegacyMeadow: carouselLiveRef.enabled },
        );
        if (distilledFacts.length > 0) {
          for (const fact of distilledFacts) {
            worldStore.addMemory(fact.text, fact.kind);
            void miWorldModel.teachFact(fact.text, 'remembered', embedRes?.vector);
            onnxSenses.logTrace('MEM', `[AUTO-MEM SAVED] (${fact.category}) "${fact.text}"`, 'ok');
          }
          miBrainWorker.syncMemories(normalizeMemoryItemsToRecords(worldStore.getState().memories));
        }
        miWorkingMemory.updateFromUserTurn(cleanInput, {
          userMoodHint: route?.sentiment.dominantSentiment ?? null,
        });
        const brainSnapNow = miBrainRuntime.getUiSnapshot();
        const nearestNow = miWorldModel.getPerceivedObjects()[0];
        const todNow =
          st.settings.timeOfDay === 'morning'
            ? 0.25
            : st.settings.timeOfDay === 'golden'
              ? 0.65
              : 1.0;
        const weatherNow =
          st.settings.weather === 'breeze' ? 0 : st.settings.weather === 'petals' ? 0.5 : 1;
        miBuiltInCortex.processEvent({
          text: cleanInput,
          slot2Embedding: embedRes?.backend === 'onnx' ? embedRes.vector : null,
          drives: {
            curiosity: brainSnapNow.drives.curiosity,
            loneliness: brainSnapNow.drives.loneliness,
            energy: brainSnapNow.drives.energy,
            affection: brainSnapNow.drives.attachment,
            surprise: Math.min(1, (miActiveInference.getSnapshot().currentSurprisePct ?? 0) / 100),
            timeOfDayNorm: todNow,
            weatherNorm: weatherNow,
            focusDistanceNorm: Math.min(1, (worldStore.anim.cameraProximity ?? 5) / 14),
          },
          eventLabel: `turn · ${cleanInput.slice(0, 24)}`,
          storeInHopfield: cleanInput.split(/\s+/).filter(Boolean).length >= 3,
          hopfieldMeta: {
            topic: cleanInput.replace(/[?!.]+$/g, '').slice(0, 42).toLowerCase(),
            emotionTag: st.mood,
            landmark: (nearestNow?.canonicalName ?? 'clearing').slice(0, 24),
            snippet: cleanInput.slice(0, 96),
            rewardValence:
              route?.sentiment.dominantSentiment === 'praise'
                ? 0.72
                : route?.sentiment.dominantSentiment === 'scold'
                  ? -0.5
                  : 0.25,
          },
          hopfieldTopK: 4,
          emitUi: true,
        });
      }

      if (route) {
        miBrainRuntime.applyEarsSentimentPulse(route.sentiment);
        if (
          embedRes &&
          (route.sentiment.dominantSentiment === 'praise' ||
            route.sentiment.dominantSentiment === 'scold')
        ) {
          miCortexRuntime.recordSocialExperience(
            cleanInput.slice(0, 28),
            route.sentiment.dominantSentiment === 'praise' ? 0.65 : -0.55,
            0.75,
          );
        }
        if (route.sentiment.isRuleScold) {
          const learnedFairPlay = miCortexRuntime.recordRuleScoldIfRelevant();
          if (learnedFairPlay && !forceCloudGemini) {
            worldStore.setThinking(false);
            await this.executeResponse(
              {
                mood: 'sad',
                steps: [
                  { type: 'emote', emotion: 'sad', gesture: 'tilt' },
                  {
                    type: 'speak',
                    text: 'eek... sorry!! okay, i’ll keep my O inside the 3x3 lines from now on!',
                    emotion: 'sad',
                  },
                ],
              },
              controller.signal,
              {
                tier: 'mi_brain',
                latencyMs: embedRes?.latencyMs ?? 1,
                actionSummary: 'learned fair-play rule',
              },
            );
            return;
          }
        }
      }

      // =========================================================================
      // LOCAL INTENT-FIRST ROUTER (Runs BEFORE Gemini / Offline Fallback!)
      // Priority 1: Conversational Teaching -> Priority 2: Draw a [thing] -> Priority 3: Spatial / World Queries
      // =========================================================================
      let freshSpatialNote: string | null = null;
      if (!forceCloudGemini && cleanInput && embedRes) {
        const hasActiveDrawing = Boolean(
          st.floorDataUrl || st.easelDataUrl || st.doodleTeachPrompt,
        );

        // Priority 1: Conversational Teaching ("that's a heart", "call the tree Barnaby", "remember that I like rain")
        const teachIntent = parseConversationalTeachIntent(cleanInput, hasActiveDrawing);
        if (teachIntent) {
          worldStore.setThinking(false);
          if (teachIntent.kind === 'teach_drawing') {
            const proto = await miCortexRuntime.teachCurrentCanvasByLabel(teachIntent.label);
            if (proto) {
              const line = `oh!! a ${proto.label}! got it—i saved that so i can recognize and draw a ${proto.label} now!`;
              worldStore.addTranscript('companion', line, 'happy', {
                tier: 'mi_brain',
                latencyMs: embedRes.latencyMs,
                actionSummary: `taught drawing · "${proto.label}"`,
              });
              miCortexRuntime.processSemanticMessage(embedRes.vector, 'sketch_doodle', 0.7, true);
              miCortexRuntime.recordSocialExperience(`drawing ${proto.label}`, 0.85, 0.9);
              return;
            }
          } else if (teachIntent.kind === 'teach_nickname') {
            const match = miWorldModel.resolveSemanticTarget(
              embedRes.vector,
              teachIntent.targetPhrase,
            );
            if (match) {
              await miWorldModel.teachObjectNickname(
                match.object.id,
                teachIntent.nickname,
                embedRes.vector,
              );
              worldStore.addMemory(
                `the ${match.object.canonicalName} is called "${teachIntent.nickname}"`,
                'fact',
              );
              miCortexRuntime.processSemanticMessage(embedRes.vector, undefined, 0.65, true);
              miCortexRuntime.recordSocialExperience(
                `${teachIntent.nickname} (${match.object.canonicalName})`,
                0.75,
                0.85,
              );
              await this.executeResponse(
                {
                  mood: 'happy',
                  steps: [
                    { type: 'look_at', target: match.object.moveTarget, ms: 550 },
                    { type: 'emote', emotion: 'happy', gesture: 'hop' },
                    {
                      type: 'speak',
                      text: `okay!! i’ll call the ${match.object.canonicalName} "${teachIntent.nickname}" from now on!`,
                      emotion: 'happy',
                    },
                  ],
                },
                controller.signal,
                {
                  tier: 'mi_brain',
                  latencyMs: embedRes.latencyMs,
                  actionSummary: `learned nickname · ${match.object.canonicalName} → "${teachIntent.nickname}"`,
                },
              );
              return;
            }
          } else if (teachIntent.kind === 'teach_fact') {
            await miWorldModel.teachFact(teachIntent.factText, 'remembered', embedRes.vector);
            worldStore.addMemory(teachIntent.factText, 'fact');
            miCortexRuntime.processSemanticMessage(embedRes.vector, undefined, 0.55, true);
            miCortexRuntime.recordSocialExperience(teachIntent.factText.slice(0, 28), 0.65, 0.8);
            await this.executeResponse(
              {
                mood: 'happy',
                steps: [
                  { type: 'emote', emotion: 'happy', gesture: 'hop' },
                  {
                    type: 'speak',
                    text: `got it! i tucked that in my memory: "${teachIntent.factText}".`,
                    emotion: 'happy',
                  },
                ],
              },
              controller.signal,
              {
                tier: 'mi_brain',
                latencyMs: embedRes.latencyMs,
                actionSummary: 'learned memory fact',
              },
            );
            return;
          }
        }

        // Priority 2: "Draw a [thing]" 3-Tier Execution (Taught -> 25+ Library -> Honest Unknown `?`)
        const drawIntent = parseDrawRequestIntent(cleanInput, st.activeCanvas);
        if (drawIntent) {
          worldStore.interruptCurrentAction();
          worldStore.setThinking(false);
          const built = miCortexRuntime.buildSketchResponseForRequest(
            drawIntent.requestedConcept,
            drawIntent.targetCanvas,
            embedRes.vector,
          );
          miBrainRuntime.recordChatSentimentReward(cleanInput, built.response.mood);
          await this.executeResponse(built.response, controller.signal, {
            tier: 'mi_brain',
            latencyMs: embedRes.latencyMs,
            actionSummary:
              built.source === 'unknown'
                ? `sketch · unknown "${built.concept}"`
                : `sketch (${built.source}) · ${built.concept}`,
          });
          return;
        }

        // Priority 3: Spatial Queries & Look-Before-You-Speak!
        // CRITICAL: When Native Slot 1 LLM IS running, NEVER hijack "look behind you..." or
        // conversational spatial prompts into premade sensor strings! Instead, physically turn
        // Yumi's head + refresh vision FIRST, capture a natural `freshSpatialNote`, and pass it
        // directly to the full conversational LLM (with 8-turn history & world actions enabled)!
        const nativeReadyForSpatial = miNativeLlm.isReady();
        const gazeCue = extractDirectionalGazeCue(cleanInput);
        const isCarouselTopicQuery =
          carouselLiveRef.enabled &&
          !nativeReadyForSpatial &&
          /\b(mirror|reflection|cups?|shell|cheat|cheater|snow|winter|pine|blocks?|lantern|crayon|flowers?|mail|postcard|carousel|tic\s*tac\s*toe|hat|void)\b/i.test(
            cleanInput,
          );
        const spatialIntent = isCarouselTopicQuery ? null : parseSpatialQueryIntent(cleanInput);

        // Always perform physical Look-Before-You-Speak gaze + refresh when the user asks her to look
        // in a direction inside a conversational sentence OR when Native LLM is ready!
        if (
          gazeCue &&
          (nativeReadyForSpatial || !spatialIntent) &&
          spatialIntent?.kind !== 'inspect_drawing'
        ) {
          const [mx, , mz] = worldStore.anim.position;
          if (gazeCue.direction === 'behind') {
            const bx = mx - Math.sin(worldStore.anim.facingAngle) * 2.5;
            const bz = mz - Math.cos(worldStore.anim.facingAngle) * 2.5;
            worldStore.anim.lookTarget = [bx, 0.85, bz];
            worldStore.anim.gazeQueue = [{ target: [bx, 0.85, bz], holdSec: 2.2, tilt: 0.08 }];
          } else if (gazeCue.direction === 'up') {
            worldStore.anim.lookTarget = [0, 3.6, -7.2];
            worldStore.anim.headPitchOverride = -0.32;
            worldStore.anim.headPitchOverrideUntil = performance.now() + 2600;
          } else if (gazeCue.direction === 'ground') {
            const fx = mx + Math.sin(worldStore.anim.facingAngle) * 0.65;
            const fz = mz + Math.cos(worldStore.anim.facingAngle) * 0.65;
            worldStore.anim.lookTarget = [fx, 0.04, fz];
            worldStore.anim.headPitchOverride = 0.44;
            worldStore.anim.headPitchOverrideUntil = performance.now() + 2800;
          } else {
            worldStore.anim.gazeQueue = buildWorldSurveySequence([
              [LANDMARKS.tree.x, 1.8, LANDMARKS.tree.z],
              [LANDMARKS.benchSeat.x, 0.8, LANDMARKS.benchSeat.z],
            ]);
          }
          await sleep(160, controller.signal);
          await miFirstPersonVision.requestImmediateGlanceAsync(`look_${gazeCue.direction}`, 700);
          if (controller.signal.aborted) return;

          if (gazeCue.direction === 'behind') {
            const behind = miWorldModel
              .getPerceivedObjects()
              .filter((o) => o.relativeDir === 'behind me' && o.category !== 'sky')
              .slice(0, 3);
            freshSpatialNote =
              behind.length > 0
                ? `I just glanced behind me and saw ${behind
                    .map((o) => `${o.taughtNickname ?? `the ${o.canonicalName}`} (${o.liveState})`)
                    .join(', ')}.`
                : 'I just glanced behind me; it is open quiet space right there.';
          } else if (gazeCue.direction === 'ground') {
            const groundItems = miWorldModel.getGroundLevelObjects(4.5).slice(0, 3);
            freshSpatialNote =
              groundItems.length > 0
                ? `I just looked down and saw ${groundItems.map((o) => o.taughtNickname ?? `the ${o.canonicalName}`).join(', ')}.`
                : 'I just looked down at the ground; only smooth paper/snow right by my feet.';
          } else if (gazeCue.direction === 'up') {
            const skyObj = miWorldModel.getPerceivedObjects().find((o) => o.id === 'sun');
            freshSpatialNote = skyObj
              ? `I just looked up at the sky (${skyObj.liveState}).`
              : 'I just looked up at the quiet sky above me.';
          } else {
            const nearby = miWorldModel
              .getPerceivedObjects()
              .filter((o) => o.category !== 'sky')
              .slice(0, 3);
            freshSpatialNote =
              nearby.length > 0
                ? `I just looked around and saw ${nearby.map((o) => `${o.taughtNickname ?? `the ${o.canonicalName}`} (${o.relativeDir})`).join(', ')}.`
                : 'I just looked around the quiet clearing.';
          }
          miMindStream.pushThought('SEE', `Fresh look (${gazeCue.direction}): ${freshSpatialNote}`);
        }

        // Only run standalone deterministic spatial handlers for explicit drawing inspection,
        // or bare look queries when Native Slot 1 LLM is NOT ready!
        const shouldRunStandaloneSpatial =
          spatialIntent !== null &&
          (spatialIntent.kind === 'inspect_drawing' ||
            (spatialIntent.kind === 'inspect_object' &&
              /\b(drawing\s+board|board|easel|canvas|sketchpad|painting)\b/i.test(
                `${spatialIntent.targetPhrase} ${cleanInput}`,
              )) ||
            !nativeReadyForSpatial);

        if (shouldRunStandaloneSpatial && spatialIntent) {
          if (spatialIntent.kind === 'inspect_drawing') {
            this.running = false;
            worldStore.setThinking(false);
            await miCortexRuntime.showDrawingToMi(spatialIntent.targetCanvas);
            return;
          }

          if (spatialIntent.kind === 'look_ground') {
            worldStore.interruptCurrentAction({ keepHeldProp: true });
            // Physically tilt Mi's head down toward her boots for ~3.4s BEFORE speaking
            const [mx, , mz] = worldStore.anim.position;
            const fx = mx + Math.sin(worldStore.anim.facingAngle) * 0.65;
            const fz = mz + Math.cos(worldStore.anim.facingAngle) * 0.65;
            worldStore.anim.lookTarget = [fx, 0.04, fz];
            worldStore.anim.headPitchOverride = 0.44;
            worldStore.anim.headPitchOverrideUntil = performance.now() + 3400;
            worldStore.anim.gazeQueue = [
              { target: [fx, 0.04, fz], holdSec: 3.0, tilt: 0.06 },
            ];

            // Look-Before-You-Speak: fresh first-person glance + silent floor drawing check if inked
            await sleep(160, controller.signal);
            const visionSnap = await miFirstPersonVision.requestImmediateGlanceAsync(
              'look_ground',
              850,
            );
            const floorInspect = st.floorDataUrl
              ? await miCortexRuntime.inspectCanvasSilently('floor')
              : null;
            if (controller.signal.aborted) return;

            worldStore.setThinking(false);
            const groundItems = miWorldModel.getGroundLevelObjects(5.2).slice(0, 3);
            let neuralLine: string;
            let verifiedFact: string;
            let requiredKeywords: string[];
            if (groundItems.length > 0) {
              const kwSet = new Set<string>();
              const desc = groundItems.map((o) => {
                if (o.id === 'floor_drawing') {
                  const lbl = floorInspect?.label ?? miWorldModel.getDrawingPerception('floor')?.label;
                  if (lbl) kwSet.add(lbl);
                  kwSet.add('drawing');
                  return lbl
                    ? `your ${lbl} drawing (${o.distance.toFixed(1)}m ${o.relativeDir})`
                    : `your floor drawing (${o.distance.toFixed(1)}m ${o.relativeDir})`;
                }
                kwSet.add(o.canonicalName);
                if (o.taughtNickname) kwSet.add(o.taughtNickname);
                const label = o.taughtNickname
                  ? `${o.taughtNickname} (the ${o.canonicalName})`
                  : `the ${o.canonicalName}`;
                return `${label} ${o.distance.toFixed(1)}m ${o.relativeDir}`;
              });
              const joined =
                desc.length === 1
                  ? desc[0]
                  : `${desc.slice(0, -1).join(', ')} and ${desc[desc.length - 1]}`;
              neuralLine = `looking down... i see ${joined}!`;
              verifiedFact = `On the ground nearby is ${joined}.`;
              requiredKeywords = Array.from(kwSet);
            } else {
              const clipTop = visionSnap.clipInterpretations[0]?.label;
              neuralLine = clipTop
                ? `...looks like ${clipTop}.`
                : '...nothing on it yet.';
              verifiedFact = clipTop
                ? `On the ground by my boots is smooth cream paper and maybe ${clipTop}.`
                : 'On the ground near my boots is only smooth cream paper right now.';
              requiredKeywords = clipTop
                ? ['paper', 'smooth', 'nothing', 'empty', 'boots', 'ground', clipTop]
                : ['paper', 'smooth', 'nothing', 'empty', 'blank', 'boots', 'ground', 'draw'];
            }

            miMindStream.pushThought('SEE', `Looked down at ground: ${verifiedFact}`);
            await this.speakWithVoiceFallback({
              cleanInput,
              verifiedFact,
              requiredKeywords,
              neuralFallbackLine: neuralLine,
              mood: 'curious',
              gesture: 'tilt',
              signal: controller.signal,
              latencyMs: embedRes.latencyMs,
              actionSummary: 'ground perception',
            });
            return;
          }

          if (spatialIntent.kind === 'what_is_near') {
            if (spatialIntent.direction === 'up') {
              worldStore.anim.lookTarget = [0, 3.6, -7.2];
              worldStore.anim.headPitchOverride = -0.32;
              worldStore.anim.headPitchOverrideUntil = performance.now() + 2800;
            } else if (spatialIntent.direction === 'behind') {
              const [mx, , mz] = worldStore.anim.position;
              const bx = mx - Math.sin(worldStore.anim.facingAngle) * 2.5;
              const bz = mz - Math.cos(worldStore.anim.facingAngle) * 2.5;
              worldStore.anim.lookTarget = [bx, 0.85, bz];
              worldStore.anim.gazeQueue = [{ target: [bx, 0.85, bz], holdSec: 2.2, tilt: 0.08 }];
            } else {
              const pts: [number, number, number][] = [
                [LANDMARKS.tree.x, 1.8, LANDMARKS.tree.z],
                [LANDMARKS.puddle.x, 0.2, LANDMARKS.puddle.z],
                [LANDMARKS.benchSeat.x, 0.8, LANDMARKS.benchSeat.z],
              ];
              worldStore.anim.gazeQueue = buildWorldSurveySequence(pts);
            }

            await sleep(160, controller.signal);
            const visionSnap = await miFirstPersonVision.requestImmediateGlanceAsync(
              `look_${spatialIntent.direction}`,
              850,
            );
            if (controller.signal.aborted) return;
            worldStore.setThinking(false);

            const topClip = visionSnap.clipInterpretations[0]?.label ?? null;
            let neuralLine = '';
            let verifiedFact = '';
            let requiredKeywords: string[] = [];

            if (spatialIntent.direction === 'up') {
              const skyObj = miWorldModel.getPerceivedObjects().find((o) => o.id === 'sun');
              const activeBf = getEffectiveButterflyCount(
                miConfigRef.current.world.butterflyCount,
                st.settings.ambientLife,
              );
              if (activeBf > 0) {
                neuralLine = skyObj
                  ? `looking up... big quiet paper sky—it's ${skyObj.liveState}, with ${activeBf} butterflies fluttering!`
                  : `looking up... big quiet paper sky with ${activeBf} little butterflies drifting!`;
                verifiedFact = skyObj
                  ? `Above me is the paper sky (${skyObj.liveState}) with ${activeBf} butterflies fluttering.`
                  : `Above me is the quiet paper sky with ${activeBf} butterflies drifting.`;
                requiredKeywords = ['sky', 'butterfl', 'sun', 'cloud', 'paper'];
              } else {
                neuralLine = skyObj
                  ? `looking up... big quiet paper sky—it's ${skyObj.liveState}, with soft clouds drifting.`
                  : `looking up... wide quiet paper sky with soft clouds drifting overhead.`;
                verifiedFact = skyObj
                  ? `Above me is the paper sky (${skyObj.liveState}) with drifting clouds and no butterflies.`
                  : `Above me is the quiet paper sky with drifting clouds and no butterflies.`;
                requiredKeywords = ['sky', 'sun', 'cloud', 'paper', 'quiet'];
              }
            } else if (spatialIntent.direction === 'behind') {
              const behind = miWorldModel
                .getPerceivedObjects()
                .filter((o) => o.relativeDir === 'behind me' && o.category !== 'sky')
                .slice(0, 3);
              if (behind.length > 0) {
                const naturalNames = behind.map((o) =>
                  o.taughtNickname ? o.taughtNickname : `the ${o.canonicalName}`,
                );
                const naturalJoined =
                  naturalNames.length === 1
                    ? naturalNames[0]
                    : naturalNames.length === 2
                      ? `${naturalNames[0]} and ${naturalNames[1]}`
                      : `${naturalNames[0]}, ${naturalNames[1]}, and ${naturalNames[2]}`;
                const factDesc = behind.map((o) =>
                  `${o.taughtNickname ?? `the ${o.canonicalName}`} (${o.liveState})`,
                );
                neuralLine = `...glancing behind me, ${naturalJoined} ${naturalNames.length === 1 ? 'is' : 'are'} right there.`;
                verifiedFact = `Behind me right now: ${factDesc.join(', ')}.`;
                requiredKeywords = behind.flatMap((o) =>
                  o.taughtNickname ? [o.canonicalName, o.taughtNickname] : [o.canonicalName],
                );
              } else {
                neuralLine = '...just open quiet ground behind me.';
                verifiedFact = 'Behind me is open quiet space with nothing right there.';
                requiredKeywords = ['paper', 'clearing', 'open', 'nothing', 'empty', 'behind'];
              }
            } else {
              const nearby = miWorldModel
                .getPerceivedObjects()
                .filter((o) => o.category !== 'sky')
                .slice(0, 3);
              const naturalNames = nearby.map((o) =>
                o.taughtNickname ? o.taughtNickname : `the ${o.canonicalName}`,
              );
              const naturalJoined =
                naturalNames.length === 1
                  ? naturalNames[0]
                  : naturalNames.length === 2
                    ? `${naturalNames[0]} and ${naturalNames[1]}`
                    : naturalNames.length >= 3
                      ? `${naturalNames[0]}, ${naturalNames[1]}, and ${naturalNames[2]}`
                      : '';
              neuralLine = naturalJoined
                ? `...looking around, ${naturalJoined} are close by.`
                : '...just quiet space all around me.';
              verifiedFact =
                nearby.length > 0
                  ? `Near me right now I see ${nearby
                      .map((o) => `${o.taughtNickname ?? `the ${o.canonicalName}`} (${o.relativeDir})`)
                      .join(', ')}${topClip ? `, and my eyes spot ${topClip}` : ''}.`
                  : `Around me is quiet open space${topClip ? ` with ${topClip}` : ''}.`;
              requiredKeywords =
                nearby.length > 0
                  ? [
                      ...nearby.flatMap((o) =>
                        o.taughtNickname ? [o.canonicalName, o.taughtNickname] : [o.canonicalName],
                      ),
                      ...(topClip ? [topClip] : []),
                    ]
                  : ['paper', 'quiet', 'clearing', 'nothing', ...(topClip ? [topClip] : [])];
            }

            miMindStream.pushThought('SEE', `Surveyed (${spatialIntent.direction}): ${verifiedFact}`);
            await this.speakWithVoiceFallback({
              cleanInput,
              verifiedFact,
              requiredKeywords,
              neuralFallbackLine: neuralLine,
              mood: 'curious',
              gesture: 'tilt',
              signal: controller.signal,
              latencyMs: embedRes.latencyMs,
              actionSummary: `3D perception (${spatialIntent.direction})`,
            });
            return;
          }

          if (spatialIntent.kind === 'inspect_object') {
            const explicitEaselQuery = /\b(drawing\s+board|board|easel|canvas|painting|sketchpad)\b/i.test(
              `${spatialIntent.targetPhrase} ${cleanInput}`,
            );
            const match = explicitEaselQuery
              ? {
                  object:
                    miWorldModel.getPerceivedObjects().find((o) => o.id === 'easel') ??
                    miWorldModel.resolveSemanticTarget(embedRes.vector, 'easel')?.object,
                }
              : miWorldModel.resolveSemanticTarget(embedRes.vector, spatialIntent.targetPhrase);

            if (match && match.object) {
              const targetObj = match.object;
              const isEaselTarget =
                explicitEaselQuery ||
                targetObj.id === 'easel' ||
                targetObj.id === 'easel_drawing';
              const isFloorDrawing = !isEaselTarget && targetObj.id === 'floor_drawing';

              if (isEaselTarget) {
                worldStore.setLastActiveCanvas('easel');
              } else if (isFloorDrawing) {
                worldStore.setLastActiveCanvas('ground');
              }

              // Stand up & cleanly interrupt sitting/idle/held actions before inspecting
              if (!spatialIntent.isFindQuery) {
                worldStore.interruptCurrentAction();
              }

              // Distant inspection (> 2.2m): announce brief transition immediately, walk into ~1.2m range, then inspect & reply
              if (!spatialIntent.isFindQuery && targetObj.distance > 2.2) {
                const transition = '...checking.';
                worldStore.setMood('curious');
                worldStore.typeSpeech(transition, 'curious', {
                  autoHideMs: 3600,
                  priority: 'user',
                  skipQueueCheck: true,
                });
                await this.runStep(
                  { type: 'move_to', target: targetObj.moveTarget },
                  'curious',
                  controller.signal,
                );
                if (controller.signal.aborted) return;
              }

              // Turn head toward the target object BEFORE checking vision
              worldStore.anim.lookTarget = [...targetObj.position];
              worldStore.anim.gazeQueue = [
                { target: [...targetObj.position], holdSec: 2.2, tilt: 0.08 },
              ];
              if (targetObj.position[1] < 0.35) {
                worldStore.anim.headPitchOverride = 0.36;
                worldStore.anim.headPitchOverrideUntil = performance.now() + 2600;
              }

              await sleep(160, controller.signal);

              let boardFact: ReturnType<typeof buildBoardVerifiedFact> | null = null;

              if (isEaselTarget || isFloorDrawing) {
                // ALWAYS read the actual 2D canvas bitmap (CLIP + Local Sketch Net + taught labels),
                // NEVER the 3D wall view!
                const canvas: CanvasTarget = isEaselTarget ? 'easel' : 'floor';
                const inspected = await miCortexRuntime.inspectCanvasSilently(canvas);
                const existingPerc = miWorldModel.getDrawingPerception(canvas);
                const taughtLabel =
                  inspected.source === 'taught'
                    ? inspected.label
                    : existingPerc?.taught
                      ? existingPerc.label
                      : null;
                const topGuess = !taughtLabel ? inspected.label : null;
                boardFact = buildBoardVerifiedFact({
                  hasEaselDrawing: inspected.hasInk,
                  taughtLabel,
                  topGuess,
                  surface: canvas,
                });
              } else {
                await miFirstPersonVision.requestImmediateGlanceAsync('inspect_object', 850);
              }
              if (controller.signal.aborted) return;

              // Refresh egocentric distance after any walk (keep thinking ••• active until speakWithVoiceFallback finishes)
              const freshObj =
                miWorldModel.getPerceivedObjects().find((o) => o.id === targetObj.id) ??
                targetObj;
              const label = freshObj.taughtNickname
                ? `${freshObj.taughtNickname} (the ${freshObj.canonicalName})`
                : `the ${freshObj.canonicalName}`;

              let neuralLine: string;
              let verifiedFact: string;
              let requiredKeywords: string[];
              let isPositiveFact = true;

              if (boardFact) {
                neuralLine = boardFact.fallbackLine;
                verifiedFact = boardFact.verifiedFact;
                requiredKeywords = boardFact.requiredKeywords;
                isPositiveFact = boardFact.isPositiveFact;
              } else if (spatialIntent.isFindQuery) {
                neuralLine = `...${label} is ${freshObj.relativeDir}.`;
                verifiedFact = `${label} is ${freshObj.relativeDir}, and right now it is ${freshObj.liveState}.`;
                requiredKeywords = freshObj.taughtNickname
                  ? [freshObj.canonicalName, freshObj.taughtNickname]
                  : [freshObj.canonicalName];
              } else {
                neuralLine = `...looking at ${label}. ${freshObj.liveState}.`;
                verifiedFact = `${label} is ${freshObj.relativeDir}, and it is ${freshObj.liveState}.`;
                requiredKeywords = freshObj.taughtNickname
                  ? [freshObj.canonicalName, freshObj.taughtNickname]
                  : [freshObj.canonicalName];
              }

              miMindStream.pushThought('SEE', `Inspected ${freshObj.canonicalName}: ${verifiedFact}`);
              await this.speakWithVoiceFallback({
                cleanInput,
                verifiedFact,
                requiredKeywords,
                isPositiveFact,
                neuralFallbackLine: neuralLine,
                mood: 'curious',
                gesture: 'tilt',
                signal: controller.signal,
                latencyMs: embedRes.latencyMs,
                actionSummary: `inspect · ${freshObj.canonicalName}`,
              });
              return;
            }
          }

          if (spatialIntent.kind === 'go_to_semantic' && !miNativeLlm.isReady()) {
            const match = miWorldModel.resolveSemanticTarget(
              embedRes.vector,
              spatialIntent.targetPhrase,
            );
            if (match) {
              worldStore.interruptCurrentAction();
              if (match.object.id === 'floor_drawing' || match.object.id === 'easel_drawing') {
                this.running = false;
                worldStore.setThinking(false);
                await miCortexRuntime.showDrawingToMi(
                  match.object.id === 'easel_drawing' ? 'easel' : 'floor',
                );
                return;
              }
              worldStore.setThinking(false);
              const moveTarget =
                spatialIntent.sitAfter || match.object.id === 'gazebo'
                  ? 'bench'
                  : match.object.moveTarget;
              const label = match.object.taughtNickname
                ? `${match.object.taughtNickname} (the ${match.object.canonicalName})`
                : `the ${match.object.canonicalName}`;
              const line =
                moveTarget === 'bench'
                  ? st.settings.gazeboEnabled
                    ? 'okay! sitting on the bench right under the lantern roof.'
                    : 'okay! sitting down on the bench now—my feet dangle from here!'
                  : `heading over to ${label}—${match.object.liveState}!`;
              onnxSenses.logVoiceReply('Neural', estimateTokenCount(line), `go to ${match.object.canonicalName}`);
              await this.executeResponse(
                {
                  mood: 'happy',
                  steps: [
                    { type: 'speak', text: line, emotion: 'happy' },
                    { type: 'move_to', target: moveTarget },
                    { type: 'look_at', target: moveTarget, ms: 600 },
                    { type: 'emote', emotion: 'happy', gesture: moveTarget === 'bench' ? 'sit' : 'tilt' },
                  ],
                },
                controller.signal,
                {
                  tier: 'mi_brain',
                  latencyMs: embedRes.latencyMs,
                  actionSummary: `semantic 3D target · ${match.object.canonicalName}`,
                },
              );
              return;
            }
          }
        }
      }

      const isOffline = typeof navigator !== 'undefined' && navigator.onLine === false;
      const nativeLlmReady = miNativeLlm.isReady();
      // Native LLM First: when Slot 1 Native LLM is running, route ALL normal conversation
      // ("hi mi!", "do you like night or day", opinions, memories, roleplay) straight to Native LLM
      // instead of letting the loose offline intent matcher hijack chat!
      const isCarouselSpecificTopic =
        carouselLiveRef.enabled &&
        (detectUserOffenseSeverity(cleanInput) !== null ||
          detectUserWarmthKind(cleanInput) !== null ||
          /\b(mirror|reflection|cups?|shell|cheat|cheater|snow|winter|pine|blocks?|ball|pick\s+up|lift|carry|hold|grab|throw|toss|put\s+.*down|set\s+.*down|drop|restack|smug|grin|smirk|blep|tongue|wink|pout|proud|giggle|laugh|smile|blush|shy|starry|gloomy|lantern|crayon|flowers?|mail|postcard|carousel|tic\s*tac\s*toe|hat|void|hug|who\s+are\s+you|how\s+are\s+you|like\s+me|friends|close\s+are\s+we|thinking|rough\s+day|bad\s+day|i(?:'m|\s+am)\s+(?:sad|lonely|tired|anxious|stressed)|joke|story|secret)\b/i.test(
            cleanInput,
          ));
      const useOfflineRouter =
        !forceCloudGemini &&
        !nativeLlmReady &&
        !isCarouselSpecificTopic &&
        Boolean(cleanInput) &&
        (st.settings.offlineFirstRouting || st.settings.localFastActions || isOffline);

      // Step 2: Offline-First Neural Ears Routing (ONLY when Native LLM Slot 1 is NOT running)
      const isDirectGreetingOrFarewell =
        isExplicitGreeting(cleanInput) || isExplicitFarewell(cleanInput);
      if (useOfflineRouter && route && embedRes && !isDirectGreetingOrFarewell) {
        const threshold = Math.max(
          st.settings.earsEscalationThreshold ?? 0.56,
          STRICT_OFFLINE_INTENT_MIN_CONFIDENCE,
        );
        const shouldHandleLocally = passesStrictOfflineIntentGate(
          route,
          threshold,
          STRICT_OFFLINE_INTENT_MIN_MARGIN,
        );

        if (shouldHandleLocally) {
          const localResp = await this.buildResponseForEarsIntent(route.intent, cleanInput);
          if (localResp) {
            worldStore.setThinking(false);
            miBrainRuntime.recordChatSentimentReward(cleanInput, localResp.mood);
            worldStore.setLastLocalRouteFeedback({
              id: `fb_${Date.now()}`,
              userText: cleanInput,
              intent: route.intent,
              intentLabel: EARS_INTENT_LABELS[route.intent],
              confidence: route.confidence,
              backend: embedRes.backend,
              latencyMs: embedRes.latencyMs,
            });
            await this.executeResponse(localResp, controller.signal, {
              tier: 'mi_brain',
              latencyMs: embedRes.latencyMs,
              actionSummary: `${embedRes.backend} · ${EARS_INTENT_LABELS[route.intent]}`,
            });
            return;
          }
        }

        // Fast regex fallback for crisp literal commands if neural confidence was borderline
        if (st.settings.localFastActions && route.intent !== 'open_conversation') {
          const t0 = performance.now();
          const literalResp = tryResolveLocalIntent(cleanInput, {
            props: st.props,
            wearHat: st.settings.wearHat,
            timeOfDay: st.settings.timeOfDay,
            weather: st.settings.weather,
            lanternBoosted: st.lanternBoosted,
            gardenBloomLevel: st.gardenBloomLevel,
            mailboxLetters: st.mailboxLetters,
            activeCanvas: st.activeCanvas,
          });
          if (literalResp) {
            const ms = Math.max(1, Math.round(performance.now() - t0));
            worldStore.setThinking(false);
            miBrainRuntime.recordChatSentimentReward(cleanInput, literalResp.mood);
            worldStore.setLastLocalRouteFeedback({
              id: `fb_${Date.now()}`,
              userText: cleanInput,
              intent: route.intent,
              intentLabel: EARS_INTENT_LABELS[route.intent],
              confidence: Math.max(route.confidence, 0.78),
              backend: embedRes.backend,
              latencyMs: ms,
            });
            await this.executeResponse(literalResp, controller.signal, {
              tier: 'mi_brain',
              latencyMs: ms,
            });
            return;
          }
        }
      }

      // =========================================================================
      // EXACT 4-TIER OPEN CHAT ROUTING:
      //   Tier 1: Deterministic Local Actions & Commands (handled above)
      //   Tier 2: Gemini Cloud API (when online AND valid API key is set)
      //   Tier 3: Loaded Offline Native LLM Slot 1 (ALWAYS used when loaded & Gemini unavailable)
      //   Tier 4: Built-In Fast Neural Voice (instant fallback when no LLM is loaded)
      // =========================================================================
      const hasValidGeminiKey = isOffline ? false : await hasValidGeminiApiKey();
      const openChatRoute = decideOpenChatRoute({
        isOffline,
        hasValidGeminiKey,
        isLocalLlmReady: nativeLlmReady || onnxSenses.isLlmReady(),
        forceCloudGemini,
      });

      if (openChatRoute !== 'gemini_cloud') {
        const offlineBuilt = await this.buildGroundedOfflineReply(
          cleanInput,
          route?.sentiment.dominantSentiment ?? 'neutral',
          embedRes?.vector,
          freshSpatialNote,
        );
        let offlineCaptureId = offlineBuilt.captureId;
        if (!offlineCaptureId) {
          const speakStep = offlineBuilt.response.steps.find((s) => s.type === 'speak');
          if (speakStep && speakStep.type === 'speak') {
            const header = formatDynamicStateHeader({
              near: miWorldModel.getPerceivedObjects()[0]?.canonicalName ?? 'paper clearing',
              mood: offlineBuilt.response.mood,
              returnNote: miPresence.peekReturnNote(),
            });
            offlineCaptureId = miDistillationStore.recordCompletedTurn({
              sourceModel: offlineBuilt.sourceLabel || offlineBuilt.voiceLabel,
              isCloudApi: false,
              messages: [
                { role: 'system', content: YUMI_STATIC_SYSTEM_PROMPT },
                { role: 'user', content: `${header}\n${cleanInput}` },
                {
                  role: 'assistant',
                  content: formatPacketToCompactJson({
                    thought: '',
                    mood: toCognitiveMood(offlineBuilt.response.mood),
                    action: 'none',
                    target: 'none',
                    memory: '',
                    reply: normalizeMiVoiceReply(speakStep.text),
                  }),
                },
              ],
            });
            miPresence.consumeReturnNote();
          }
        }
        worldStore.setThinking(false);
        await this.executeResponse(offlineBuilt.response, controller.signal, {
          tier: 'mi_brain',
          sourceLabel: offlineBuilt.sourceLabel,
          latencyMs: offlineBuilt.latencyMs ?? embedRes?.latencyMs ?? 1,
          actionSummary: offlineBuilt.summary,
          captureId: offlineCaptureId,
          silentActionStageLine: offlineBuilt.silentActionStageLine,
        });
        return;
      }

      // Tier 2: Cloud LLM (Gemini API) for open-ended conversation (with live 3D World Model context injected!)
      const cloudStartedAt = Date.now();
      const cloudSt = worldStore.getState();
      const cloudBrain = miBrainRuntime.getUiSnapshot();
      const cloudEmotionContext = miEmotionState.formatSlot1EmotionHeader({
        affection: cloudBrain.drives.attachment,
        focusTarget: worldStore.anim.focusTarget?.label ?? 'clearing',
        weather: cloudSt.settings.weather,
      });
      const result = await requestCompanionTurn(userInput, controller.signal, {
        returnNote: miPresence.peekReturnNote(),
        emotionContext: cloudEmotionContext,
        freshSpatialNote,
      });
      const cloudLatencyMs = Math.max(1, Date.now() - cloudStartedAt);
      if (controller.signal.aborted) return;

      if (!result.ok) {
        const offlineBuilt = await this.buildGroundedOfflineReply(
          cleanInput,
          route?.sentiment.dominantSentiment ?? 'neutral',
          embedRes?.vector,
          freshSpatialNote,
        );
        worldStore.setThinking(false);
        await this.executeResponse(offlineBuilt.response, controller.signal, {
          tier: 'mi_brain',
          sourceLabel: offlineBuilt.sourceLabel,
          latencyMs: offlineBuilt.latencyMs ?? embedRes?.latencyMs ?? 1,
          actionSummary: offlineBuilt.summary,
          captureId: offlineBuilt.captureId,
          silentActionStageLine: offlineBuilt.silentActionStageLine,
        });
        return;
      }
      worldStore.setThinking(false);
      miPresence.consumeReturnNote();

      const cloudCaptureId = result.distillationTurn
        ? miDistillationStore.recordCompletedTurn({
            sourceModel: result.distillationTurn.sourceModel,
            isCloudApi: true,
            messages: result.distillationTurn.messages,
          })
        : undefined;

      if (!silentUser && cleanInput) {
        miBrainRuntime.recordChatSentimentReward(cleanInput, result.response.mood);
      }

      miMindStream.recordVoiceReply({
        kvCacheHit: null,
        promptMs: cloudLatencyMs,
      });

      await this.executeResponse(result.response, controller.signal, {
        tier: 'cloud_llm',
        sourceLabel: result.sourceModel,
        latencyMs: cloudLatencyMs,
        captureId: cloudCaptureId,
        silentActionStageLine: result.silentActionStageLine,
      });
    } catch (err) {
      if ((err as Error)?.name !== 'AbortError') {
        console.error('[actionRunner]', err);
      }
    } finally {
      if (this.abortController === controller) {
        this.running = false;
        worldStore.setChatBusy(false);
        worldStore.setThinking(false);
        if (!miAutoSketcher.isSketching()) {
          worldStore.anim.isDrawing = false;
          worldStore.anim.handDrawWorldPos = null;
        }
        worldStore.anim.isCrouching = false;
        worldStore.anim.handInteractTarget = null;
        worldStore.setAutoCameraTarget(null);
      }
    }
  }

  public async executeResponse(
    response: CompanionResponse,
    signal: AbortSignal,
    meta?: {
      tier?: RoutingTier;
      sourceLabel?: string;
      latencyMs?: number;
      actionSummary?: string;
      skipTranscript?: boolean;
      captureId?: string;
      silentActionStageLine?: string | null;
    },
  ): Promise<void> {
    worldStore.setMood(response.mood);

    if (response.memoryUpdate?.addFact) {
      worldStore.addMemory(response.memoryUpdate.addFact);
    }
    if (response.memoryUpdate?.diaryEntry) {
      worldStore.addDiaryEntry(response.memoryUpdate.diaryEntry, response.mood);
    }

    let loggedMeta = false;
    for (const step of response.steps) {
      if (signal.aborted) return;
      const stepMeta =
        step.type === 'speak' && !loggedMeta
          ? ((loggedMeta = true), meta)
          : meta?.skipTranscript
            ? { skipTranscript: true }
            : undefined;
      await this.runStep(step, response.mood, signal, stepMeta);
    }

    // True silence with physical action: log subtle italic stage line in Quiet Log without speech bubble
    if (!loggedMeta && !meta?.skipTranscript && meta?.silentActionStageLine) {
      worldStore.addTranscript('event', `*${meta.silentActionStageLine}*`, response.mood, {
        tier: meta.tier,
        sourceLabel: meta.sourceLabel,
        latencyMs: meta.latencyMs,
        actionSummary: meta.actionSummary,
        captureId: meta.captureId,
      });
    }
  }

  private async runStep(
    step: ActionStep,
    defaultMood: CompanionMood,
    signal: AbortSignal,
    meta?: {
      tier?: RoutingTier;
      sourceLabel?: string;
      latencyMs?: number;
      actionSummary?: string;
      skipTranscript?: boolean;
      captureId?: string;
    },
  ): Promise<void> {
    switch (step.type) {
      case 'move_to': {
        const props = worldStore.getState().props;
        const resolved = resolveMoveTarget(step.target, step.x, step.z, props);
        worldStore.anim.isSitting = false;
        worldStore.anim.isCrouching = false;
        worldStore.anim.targetPosition = [resolved.dest.x, 0, resolved.dest.z];
        worldStore.anim.lookTarget = resolved.lookAt;
        worldStore.anim.isMoving = true;

        if (worldStore.getState().cameraFocus === 'auto') {
          worldStore.setAutoCameraTarget([resolved.dest.x, 0.85, resolved.dest.z]);
        }

        // Wait until character arrives (max 4.2s safeguard)
        const start = performance.now();
        while (!signal.aborted && performance.now() - start < 4200) {
          const [cx, , cz] = worldStore.anim.position;
          const dist = Math.hypot(resolved.dest.x - cx, resolved.dest.z - cz);
          if (dist < 0.18 || !worldStore.anim.isMoving) break;
          await sleep(60, signal);
        }

        worldStore.anim.isMoving = false;
        worldStore.anim.isSitting = resolved.sitOnBench;
        if (resolved.sitOnBench) {
          worldStore.triggerGesture('sit');
        }
        break;
      }

      case 'look_at': {
        const key = step.target.trim().toLowerCase();
        if (key === 'scan_floor') {
          worldStore.anim.gazeQueue = buildFloorScanSequence();
          await sleep(step.ms ?? 1400, signal);
          break;
        }
        if (key === 'survey_world') {
          const pts: [number, number, number][] = carouselLiveRef.enabled
            ? [
                [CAROUSEL_ANCHORS.pineTree[0], 1.65, CAROUSEL_ANCHORS.pineTree[2]],
                [CAROUSEL_ANCHORS.mirror[0], 1.05, CAROUSEL_ANCHORS.mirror[2]],
                [CAROUSEL_ANCHORS.benchSeat[0], 0.85, CAROUSEL_ANCHORS.benchSeat[2]],
                [CAROUSEL_ANCHORS.lantern[0], 0.35, CAROUSEL_ANCHORS.lantern[2]],
              ]
            : [
                [LANDMARKS.tree.x, 1.8, LANDMARKS.tree.z],
                [LANDMARKS.puddle.x, 0.2, LANDMARKS.puddle.z],
                [LANDMARKS.benchSeat.x, 0.8, LANDMARKS.benchSeat.z],
                [LANDMARKS.books.x, 0.4, LANDMARKS.books.z],
              ];
          worldStore.anim.gazeQueue = buildWorldSurveySequence(pts);
          await sleep(step.ms ?? 1600, signal);
          break;
        }
        const pt = resolveLookTarget(step.target);
        worldStore.anim.lookTarget = pt;
        worldStore.anim.gazeQueue = pt
          ? [{ target: pt, holdSec: Math.max(0.6, (step.ms ?? 900) / 1000), tilt: 0.1 }]
          : [{ target: null, holdSec: 0.9, tilt: 0 }];
        await sleep(step.ms ?? 800, signal);
        break;
      }

      case 'speak': {
        const cleanText = normalizeMiVoiceReply(sanitizeSpokenText(step.text));
        if (!cleanText) break;
        const emotion = step.emotion ?? defaultMood;
        const speechPriority = meta?.skipTranscript ? 'ambient' : 'user';
        // Silently drop autonomous/ambient whispers when a bubble is active, recently finished, or inside 45s cooldown
        if (speechPriority === 'ambient' && !worldStore.canAcceptSpeech('ambient')) {
          break;
        }
        // Start nuanced 39-preset expression + hand choreography + brief emote immediately
        worldStore.setMood(emotion);
        const w = miBrainRuntime.getExpertWeightsRef();
        const stNow = worldStore.getState();
        const lastUserLine =
          [...stNow.transcript].reverse().find((m) => m.role === 'user')?.text ?? '';
        const exprCue = routeDialogueExpression({
          userText: speechPriority === 'user' ? lastUserLine : '',
          replyText: cleanText,
          baseMood: emotion,
          moeWeights: {
            playful: w[0] ?? 0.16,
            shy: w[1] ?? 0.16,
            lonely: w[2] ?? 0.16,
            mischievous: w[3] ?? 0.16,
            dreamy: w[4] ?? 0.16,
            quirky: w[5] ?? 0.16,
          },
          timeOfDay: stNow.settings.timeOfDay,
        });
        // Smoothly sync Layer A/B emotional continuity with Slot 1 / Cloud / Built-In replies
        const isApologyUser =
          speechPriority === 'user' &&
          /\b(sorry|my bad|forgive me|apologize|didn'?t mean to|won'?t do it again)\b/i.test(
            lastUserLine,
          );
        const offenseSeverity =
          speechPriority === 'user' ? detectUserOffenseSeverity(lastUserLine) : null;
        const warmthKind =
          speechPriority === 'user' ? detectUserWarmthKind(lastUserLine) : null;
        if (isApologyUser && miEmotionState.getGrudgeScore() >= 0.16) {
          const ap = miEmotionState.recordApology(Date.now());
          miBrainWorker.syncPulse({ externalGrudge: ap.remainingGrudge });
          miBrainRuntime.syncExternalEmotionEvent('apology');
        } else if (isApologyUser) {
          miBrainRuntime.syncExternalEmotionEvent('apology');
        } else if (offenseSeverity !== null) {
          if (meta?.sourceLabel !== 'Built-In Cortex' && meta?.sourceLabel !== 'Carousel Mi Net') {
            const off = miEmotionState.recordChatOffense(offenseSeverity, Date.now());
            miBrainWorker.syncPulse({ externalGrudge: off.grudgeScore });
          }
          miBrainRuntime.syncExternalEmotionEvent('offense');
        } else if (warmthKind !== null) {
          if (meta?.sourceLabel !== 'Built-In Cortex' && meta?.sourceLabel !== 'Carousel Mi Net') {
            miEmotionState.recordWarmMoment(warmthKind, Date.now());
          }
          miBrainRuntime.syncExternalEmotionEvent('warmth');
        } else if (speechPriority === 'user' && isExplicitGreeting(lastUserLine)) {
          miBrainRuntime.syncExternalEmotionEvent('greeting');
        } else if (
          speechPriority === 'user' &&
          meta?.sourceLabel !== 'Built-In Cortex' &&
          meta?.sourceLabel !== 'Carousel Mi Net'
        ) {
          const cat: LingeringCategory =
            emotion === 'annoyed'
              ? 'grudge'
              : emotion === 'smug'
                ? 'playful'
                : emotion === 'sad'
                  ? 'wistful'
                  : emotion === 'sleepy'
                    ? 'sleepy'
                    : emotion === 'happy'
                      ? 'warm'
                      : 'curious';
          miEmotionState.recordDialogueTurn({
            acutePreset: exprCue.preset,
            category: cat,
            handPose: exprCue.handPose,
            emoteGlyph: exprCue.emoteCue !== 'none' ? exprCue.emoteCue : null,
            acuteDurationMs: 3200,
            intensity: 0.45,
          });
          if (cat === 'grudge') {
            miBrainWorker.syncPulse({ externalGrudge: miEmotionState.getGrudgeScore() });
          }
        }
        if (!worldStore.hasActiveChatExpressionLock()) {
          worldStore.triggerTimedReaction(
            exprCue.preset,
            undefined,
            exprCue.emoteCue !== 'none' ? exprCue.emoteCue : null,
            exprCue.handPose,
          );
        }
        if (exprCue.heartsAllowed && speechPriority === 'user' && miEmotionState.getGrudgeScore() < 0.35) {
          worldStore.triggerHeartBurst();
        }
        if (!meta?.skipTranscript) {
          const beatMs = computeMiSpeechBeatMs(cleanText, emotion);
          if (beatMs > 0) {
            await sleep(beatMs, signal);
            if (signal.aborted) break;
          }
          worldStore.addTranscript('companion', cleanText, emotion, {
            tier: meta?.tier,
            sourceLabel: meta?.sourceLabel,
            latencyMs: meta?.latencyMs,
            actionSummary: meta?.actionSummary,
            captureId: meta?.captureId,
          });
        }
        await this.typewriterSpeak(cleanText, emotion, signal, speechPriority);
        break;
      }

      case 'draw': {
        const bridge = worldStore.canvases[step.canvas];
        if (!bridge) break;

        const nowDrawMs = Date.now();
        const hasExplicitClearOrErase = step.operations.some(
          (op) => op.op === 'clear' || op.op === 'erase_region',
        );
        const existingStamp = bridge.getLastStamp?.() ?? null;
        const isActiveGameStamp = existingStamp !== null && existingStamp !== 'blank';
        const lastUserDrawAt = bridge.getLastUserDrawAt?.() ?? 0;
        const userRecentlyDrew =
          lastUserDrawAt > 0 && nowDrawMs - lastUserDrawAt < USER_DRAW_PROTECTION_MS;

        // Give every standalone new drawing its own clean non-overlapping space!
        let floorPatchStand: { standX: number; standZ: number; lookAt: [number, number, number] } | null = null;
        if (
          step.canvas === 'floor' &&
          !hasExplicitClearOrErase &&
          !isActiveGameStamp &&
          !userRecentlyDrew &&
          bridge.hasInk()
        ) {
          const liveRadius = carouselLiveRef.enabled
            ? CAROUSEL_WALKABLE_RADIUS
            : miConfigRef.current.world.clearingRadius;
          const allocated = groundPatchPoolStore.spawnFreshMeadowPatch({
            clearingRadius: liveRadius,
            obstacles: collectLiveSketchObstacles(worldStore.getState().props),
            owner: 'mi',
            forceFresh: true,
          });
          floorPatchStand = computeGroundPatchStandPoint(
            allocated.slot,
            worldStore.anim.position[0],
            worldStore.anim.position[2],
          );
          bridge.beginAutoSketch?.(true);
        } else if (
          step.canvas === 'easel' &&
          !hasExplicitClearOrErase &&
          !isActiveGameStamp &&
          !userRecentlyDrew &&
          bridge.hasInk()
        ) {
          bridge.beginAutoSketch?.(true);
        }

        const edge = floorPatchStand
          ? { dest: { x: floorPatchStand.standX, z: floorPatchStand.standZ } }
          : resolveMoveTarget(step.canvas, undefined, undefined, []);
        const [cx, , cz] = worldStore.anim.position;
        if (Math.hypot(edge.dest.x - cx, edge.dest.z - cz) > 0.9) {
          await this.runStep(
            floorPatchStand
              ? { type: 'move_to', target: 'point', x: floorPatchStand.standX, z: floorPatchStand.standZ }
              : { type: 'move_to', target: step.canvas },
            defaultMood,
            signal,
          );
        }

        worldStore.anim.isDrawing = true;
        worldStore.anim.drawingCanvas = step.canvas;
        worldStore.anim.isCrouching = step.canvas === 'floor';
        worldStore.setMood('focused');

        if (worldStore.getState().cameraFocus === 'auto') {
          const activePatch = groundPatchPoolStore.getActivePatch();
          worldStore.setAutoCameraTarget(
            step.canvas === 'floor'
              ? [activePatch.x, 0.1, activePatch.z]
              : carouselLiveRef.enabled
                ? [CAROUSEL_ANCHORS.easel[0], 1.35, CAROUSEL_ANCHORS.easel[2]]
                : [-3.85, 1.5, -2.1],
          );
        }

        for (const op of step.operations) {
          if (signal.aborted) break;
          await bridge.animateOperation(
            op,
            (nx, ny) => {
              const worldPt = canvasNormToWorld(step.canvas, nx, ny);
              worldStore.anim.handDrawWorldPos = worldPt;
              worldStore.anim.lookTarget = worldPt;
            },
            signal,
          );
        }

        worldStore.anim.isDrawing = false;
        worldStore.anim.isCrouching = false;
        worldStore.anim.handDrawWorldPos = null;
        worldStore.anim.lookTarget = null;
        worldStore.markCanvasDirty(step.canvas);
        await sleep(220, signal);
        break;
      }

      case 'stamp_template': {
        const bridge = worldStore.canvases[step.canvas];
        if (!bridge) break;

        const edge = resolveMoveTarget(step.canvas, undefined, undefined, []);
        const [cx, , cz] = worldStore.anim.position;
        if (Math.hypot(edge.dest.x - cx, edge.dest.z - cz) > 1.0) {
          await this.runStep(
            { type: 'move_to', target: step.canvas },
            defaultMood,
            signal,
          );
        }

        const focusPt: [number, number, number] =
          step.canvas === 'floor'
            ? [LANDMARKS.floorCenter.x, 0.12, LANDMARKS.floorCenter.z]
            : [LANDMARKS.easelCenter.x, 1.5, LANDMARKS.easelCenter.z];
        worldStore.anim.lookTarget = focusPt;
        worldStore.anim.handInteractTarget = focusPt;
        worldStore.anim.isCrouching = step.canvas === 'floor';
        if (worldStore.getState().cameraFocus === 'auto') {
          worldStore.setAutoCameraTarget(focusPt);
        }

        await sleep(280, signal);
        bridge.applyStamp(step.template);
        soundEngine.playPaperPop();
        worldStore.markCanvasDirty(step.canvas);
        await sleep(360, signal);

        worldStore.anim.handInteractTarget = null;
        worldStore.anim.isCrouching = false;
        break;
      }

      case 'interact_landmark': {
        if (step.landmark === 'sun') {
          const sunPos: [number, number, number] = [-1.85, 2.95, -7.2];
          worldStore.anim.lookTarget = sunPos;
          worldStore.triggerGesture('wave');
          await sleep(260, signal);
          worldStore.shakeBlossomTree('companion');
          await sleep(520, signal);
          break;
        }

        // Walk up to the landmark before interacting
        await this.runStep(
          { type: 'move_to', target: step.landmark },
          defaultMood,
          signal,
        );

        const reachTargets: Record<Exclude<typeof step.landmark, 'sun'>, [number, number, number]> = {
          tree: [-2.7, 1.55, -5.45],
          lamp: [2.35, 1.9, -5.2],
          puddle: [LANDMARKS.puddle.x, 0.18, LANDMARKS.puddle.z],
          sprout: [LANDMARKS.sprout.x, 0.52, LANDMARKS.sprout.z],
          books: [LANDMARKS.books.x, 0.35, LANDMARKS.books.z],
          mailbox: [LANDMARKS.mailbox.x, 1.05, LANDMARKS.mailbox.z],
        };

        const reach = reachTargets[step.landmark];
        worldStore.anim.lookTarget = reach;
        worldStore.anim.handInteractTarget = reach;
        worldStore.anim.isCrouching =
          step.landmark === 'puddle' ||
          step.landmark === 'sprout' ||
          step.landmark === 'books';
        if (worldStore.getState().cameraFocus === 'auto') {
          worldStore.setAutoCameraTarget(reach);
        }

        await sleep(300, signal);
        if (step.landmark === 'tree') {
          worldStore.ringWindChime('companion');
        } else if (step.landmark === 'lamp') {
          worldStore.toggleLanternBoost('companion');
        } else if (step.landmark === 'puddle') {
          worldStore.splashBirdbath('companion');
        } else if (step.landmark === 'sprout') {
          worldStore.waterGarden('companion');
        } else if (step.landmark === 'books') {
          worldStore.chimeFairyJar(0, 'companion');
        } else if (step.landmark === 'mailbox') {
          worldStore.checkMailbox('companion');
        }

        await sleep(520, signal);
        worldStore.anim.handInteractTarget = null;
        worldStore.anim.isCrouching = false;
        break;
      }

      case 'interact_prop': {
        const props = worldStore.getState().props;
        const prop = props.find(
          (p) =>
            p.id === step.propId ||
            p.name.toLowerCase() === step.propId.toLowerCase() ||
            p.kind === step.propId,
        );
        if (!prop) break;

        const [cx, , cz] = worldStore.anim.position;
        if (Math.hypot(prop.position[0] - cx, prop.position[2] - cz) > 1.4) {
          await this.runStep(
            { type: 'move_to', target: prop.id },
            defaultMood,
            signal,
          );
        }

        const targetPos: [number, number, number] = [
          prop.position[0],
          0.45,
          prop.position[2],
        ];
        worldStore.anim.lookTarget = targetPos;
        worldStore.anim.handInteractTarget = targetPos;
        if (worldStore.getState().cameraFocus === 'auto') {
          worldStore.setAutoCameraTarget(targetPos);
        }

        await sleep(340, signal);
        worldStore.interactWithProp(prop.id, step.interaction, 'companion');
        await sleep(520, signal);
        worldStore.anim.handInteractTarget = null;
        break;
      }

      case 'spawn_prop': {
        if (step.propKind === 'music_box') {
          worldStore.windCarousel('companion');
          await sleep(460, signal);
          break;
        }
        const created = worldStore.spawnBuiltInProp(
          step.propKind,
          step.noteText,
          'companion',
        );
        worldStore.anim.lookTarget = [
          created.position[0],
          0.55,
          created.position[2],
        ];
        if (worldStore.getState().cameraFocus === 'auto') {
          worldStore.setAutoCameraTarget([
            created.position[0],
            0.55,
            created.position[2],
          ]);
        }
        worldStore.triggerGesture('tilt');
        await sleep(460, signal);
        break;
      }

      case 'move_prop': {
        const props = worldStore.getState().props;
        const prop = props.find(
          (p) =>
            p.id === step.propId ||
            p.name.toLowerCase() === step.propId.toLowerCase() ||
            p.kind === step.propId,
        );
        if (!prop) break;

        await this.runStep(
          { type: 'move_to', target: prop.id },
          defaultMood,
          signal,
        );

        worldStore.anim.handInteractTarget = [
          prop.position[0],
          0.35,
          prop.position[2],
        ];
        await sleep(240, signal);
        worldStore.movePropPosition(prop.id, step.x, step.z, 'companion');
        worldStore.anim.handInteractTarget = null;
        await sleep(380, signal);
        break;
      }

      case 'spawn_standee': {
        const created = worldStore.spawnCustomStandee(
          step.name,
          step.svg,
          step.accentColor,
        );
        worldStore.anim.lookTarget = [
          created.position[0],
          0.6,
          created.position[2],
        ];
        if (worldStore.getState().cameraFocus === 'auto') {
          worldStore.setAutoCameraTarget([
            created.position[0],
            0.65,
            created.position[2],
          ]);
        }
        worldStore.triggerGesture('tilt');
        await sleep(450, signal);
        break;
      }

      case 'write_mailbox_note': {
        await this.runStep(
          { type: 'move_to', target: 'mailbox' },
          defaultMood,
          signal,
        );
        const boxPos: [number, number, number] = [
          LANDMARKS.mailbox.x,
          1.05,
          LANDMARKS.mailbox.z,
        ];
        worldStore.anim.lookTarget = boxPos;
        worldStore.anim.handInteractTarget = boxPos;
        if (worldStore.getState().cameraFocus === 'auto') {
          worldStore.setAutoCameraTarget(boxPos);
        }
        await sleep(300, signal);
        worldStore.leaveMailboxNote(step.note, 'companion');
        await sleep(480, signal);
        worldStore.anim.handInteractTarget = null;
        break;
      }

      case 'set_atmosphere': {
        const patch: Partial<{
          timeOfDay: typeof step.timeOfDay;
          weather: typeof step.weather;
        }> = {};
        if (step.timeOfDay) patch.timeOfDay = step.timeOfDay;
        if (step.weather) patch.weather = step.weather;
        if (Object.keys(patch).length > 0) {
          worldStore.updateSettings(patch, true);
          worldStore.anim.lookTarget = [0, 3.2, -7.2];
          await sleep(450, signal);
        }
        break;
      }

      case 'change_appearance': {
        const patch: Record<string, unknown> = {};
        if (typeof step.wearHat === 'boolean') patch.wearHat = step.wearHat;
        if (step.hairColor) patch.hairColor = step.hairColor;
        if (step.outfitTheme) patch.outfitTheme = step.outfitTheme;
        if (Object.keys(patch).length > 0) {
          worldStore.updateSettings(patch, true);
          worldStore.triggerGesture('spin');
          await sleep(460, signal);
        }
        break;
      }

      case 'emote': {
        worldStore.setMood(step.emotion);
        if (step.gesture && step.gesture !== 'none') {
          worldStore.triggerGesture(step.gesture);
        }
        await sleep(380, signal);
        break;
      }

      case 'wait': {
        await sleep(step.ms, signal);
        break;
      }
    }
  }

  /**
   * Triple-Tap 3D World Inspect Gesture:
   * Walks Mi briskly to ~0.85m viewing distance of the tapped 3D spot or prop,
   * turns her head toward it, triggers an immediate miEyeCamera -> CLIP glance
   * + Ears spatial-semantic pulse, and speaks a grounded reaction!
   */
  public async handleTripleTapInspect(
    hitPoint: [number, number, number],
    matchedObjectId: string | null,
  ): Promise<void> {
    this.cancelCurrent();
    const controller = new AbortController();
    this.abortController = controller;
    this.running = true;
    worldStore.setChatBusy(true);
    worldStore.interruptCurrentAction();

    try {
      const [tx, ty, tz] = hitPoint;
      const [mx, , mz] = worldStore.anim.position;
      const dx = tx - mx;
      const dz = tz - mz;
      const dist = Math.hypot(dx, dz);

      // Stand ~0.85m back from the tapped spot so Mi has a clean viewing distance
      const standDist = 0.85;
      let destX = tx;
      let destZ = tz;
      if (dist > standDist + 0.15) {
        const scale = (dist - standDist) / dist;
        destX = mx + dx * scale;
        destZ = mz + dz * scale;
      } else if (dist < 0.45) {
        const awayAngle = Math.atan2(mx - tx, mz - tz);
        destX = tx + Math.sin(awayAngle) * 0.75;
        destZ = tz + Math.cos(awayAngle) * 0.75;
      }
      const clampedDest = clampToIsland(destX, destZ);

      worldStore.anim.targetPosition = [clampedDest.x, 0, clampedDest.z];
      worldStore.anim.lookTarget = [tx, Math.max(0.12, ty), tz];
      worldStore.anim.isMoving = true;

      miMindStream.pushThought(
        'DECIDE',
        `User triple-tapped ${matchedObjectId ? matchedObjectId : `(${tx.toFixed(1)}, ${tz.toFixed(1)})`} — walking over to inspect!`,
      );

      // Wait for brisk arrival (max 3.8s)
      const walkStart = performance.now();
      while (!controller.signal.aborted && performance.now() - walkStart < 3800) {
        const [cx, , cz] = worldStore.anim.position;
        if (Math.hypot(clampedDest.x - cx, clampedDest.z - cz) < 0.24 || !worldStore.anim.isMoving) {
          break;
        }
        await sleep(55, controller.signal);
      }
      if (controller.signal.aborted) return;

      worldStore.anim.isMoving = false;
      worldStore.anim.lookTarget = [tx, Math.max(0.06, ty), tz];
      worldStore.anim.gazeQueue = [
        { target: [tx, Math.max(0.06, ty), tz], holdSec: 2.8, tilt: 0.08 },
      ];
      if (ty < 0.35) {
        worldStore.anim.headPitchOverride = 0.44;
        worldStore.anim.headPitchOverrideUntil = performance.now() + 3200;
      }

      await sleep(160, controller.signal);
      const [visionSnap] = await Promise.all([
        miFirstPersonVision.requestImmediateGlanceAsync('triple_tap', 900),
        miCortexRuntime.triggerSpatialSemanticPulse('triple_tap'),
      ]);
      if (controller.signal.aborted) return;

      const objects = miWorldModel.getPerceivedObjects().filter((o) => o.category !== 'sky');
      const matchedObj = matchedObjectId
        ? objects.find((o) => o.id === matchedObjectId) ?? null
        : objects.find((o) => Math.hypot(o.position[0] - tx, o.position[2] - tz) <= 1.25) ?? null;

      const st = worldStore.getState();
      let boardFact: ReturnType<typeof buildBoardVerifiedFact> | null = null;

      if (matchedObj?.id === 'easel' || matchedObj?.id === 'easel_drawing') {
        const inspected = await miCortexRuntime.inspectCanvasSilently('easel');
        const existingPerc = miWorldModel.getDrawingPerception('easel');
        const taughtLabel =
          inspected.source === 'taught'
            ? inspected.label
            : existingPerc?.taught
              ? existingPerc.label
              : null;
        boardFact = buildBoardVerifiedFact({
          hasEaselDrawing: inspected.hasInk,
          taughtLabel,
          topGuess: !taughtLabel ? inspected.label : null,
          surface: 'easel',
        });
      } else if (
        (matchedObj?.id === 'floor_drawing' ||
          Math.hypot(tx - LANDMARKS.floorCenter.x, tz - LANDMARKS.floorCenter.z) < 1.6) &&
        st.floorDataUrl
      ) {
        const inspected = await miCortexRuntime.inspectCanvasSilently('floor');
        const existingPerc = miWorldModel.getDrawingPerception('floor');
        const taughtLabel =
          inspected.source === 'taught'
            ? inspected.label
            : existingPerc?.taught
              ? existingPerc.label
              : null;
        boardFact = buildBoardVerifiedFact({
          hasEaselDrawing: inspected.hasInk,
          taughtLabel,
          topGuess: !taughtLabel ? inspected.label : null,
          surface: 'floor',
        });
      }

      let neuralLine: string;
      let verifiedFact: string;
      let requiredKeywords: string[];
      let isPositiveFact = true;

      if (boardFact) {
        neuralLine = boardFact.fallbackLine;
        verifiedFact = boardFact.verifiedFact;
        requiredKeywords = boardFact.requiredKeywords;
        isPositiveFact = boardFact.isPositiveFact;
      } else if (matchedObj) {
        const cleanName = matchedObj.taughtNickname || matchedObj.canonicalName;
        const label = matchedObj.taughtNickname
          ? `${matchedObj.taughtNickname} (the ${matchedObj.canonicalName})`
          : `the ${matchedObj.canonicalName}`;
        neuralLine = `...the ${cleanName}.`;
        verifiedFact = `Right in front of me is ${label}, and it is ${matchedObj.liveState}.`;
        requiredKeywords = matchedObj.taughtNickname
          ? [matchedObj.canonicalName, matchedObj.taughtNickname]
          : [matchedObj.canonicalName];
      } else {
        const clipTop = visionSnap.clipInterpretations[0]?.label;
        neuralLine = '...just blank paper.';
        verifiedFact = clipTop
          ? `This spot is smooth cream paper near ${clipTop}.`
          : 'This spot is smooth cream paper with nothing else on it right now.';
        requiredKeywords = clipTop
          ? ['paper', 'smooth', 'spot', 'draw', clipTop]
          : ['paper', 'smooth', 'empty', 'nothing', 'spot', 'draw'];
        isPositiveFact = Boolean(clipTop);
      }

      miMindStream.pushThought('SEE', `Triple-tap inspect: ${verifiedFact}`);

      await this.speakWithVoiceFallback({
        cleanInput: matchedObj ? `look at the ${matchedObj.canonicalName}` : 'look at this spot',
        verifiedFact,
        requiredKeywords,
        isPositiveFact,
        neuralFallbackLine: neuralLine,
        mood: 'curious',
        gesture: 'tilt',
        signal: controller.signal,
        latencyMs: 25,
        actionSummary: `triple-tap · ${matchedObj?.canonicalName ?? 'ground spot'}`,
      });
    } catch (err) {
      if ((err as Error)?.name !== 'AbortError') {
        console.error('[actionRunner triple-tap]', err);
      }
    } finally {
      if (this.abortController === controller) {
        this.running = false;
        worldStore.setChatBusy(false);
        worldStore.setThinking(false);
      }
    }
  }

  private async typewriterSpeak(
    text: string,
    mood: CompanionMood,
    signal: AbortSignal,
    priority: 'user' | 'ambient' = 'user',
  ): Promise<void> {
    if (priority === 'ambient' && !worldStore.canAcceptSpeech('ambient')) {
      return;
    }
    if (performance.now() >= worldStore.anim.headPitchOverrideUntil) {
      worldStore.anim.lookTarget = null;
    }
    if (mood === 'happy') {
      worldStore.triggerHeartBurst();
    }
    worldStore.maybeTriggerPoutTurnAway(mood, text);
    const voiceHint = (worldStore.anim.liveRigEmotion || miEmotionState.getActiveFace() || '').toLowerCase();
    const isSlowMood =
      mood === 'sad' ||
      mood === 'sleepy' ||
      voiceHint.includes('wistful') ||
      voiceHint.includes('sleepy') ||
      voiceHint.includes('daydream');
    const isClippedMood =
      mood === 'annoyed' ||
      mood === 'smug' ||
      voiceHint.includes('pout') ||
      voiceHint.includes('huffy') ||
      voiceHint.includes('sulky') ||
      voiceHint.includes('tsundere');
    const isShyMood =
      voiceHint.includes('shy') || voiceHint.includes('fluster') || voiceHint.includes('awkward');
    const isLivelyMood =
      mood === 'happy' ||
      mood === 'surprised' ||
      voiceHint.includes('playful') ||
      voiceHint.includes('joy') ||
      voiceHint.includes('sparkle');

    const configuredCharMs = miConfigRef.current.bodyAudio.typewriterMsPerChar;
    const baseCharMs = isSlowMood
      ? Math.round(configuredCharMs * 1.34)
      : isShyMood
        ? Math.round(configuredCharMs * 1.14)
        : isClippedMood
          ? Math.max(14, Math.round(configuredCharMs * 0.84))
          : isLivelyMood
            ? Math.max(15, Math.round(configuredCharMs * 0.90))
            : configuredCharMs;

    const ellipsisSplit = splitLeadingEllipsisBeat(text);
    let shown = '';
    let startIdx = 0;

    // Leading "..." teaser beat scaled organically by mood (longer contemplative beat when wistful/shy)
    if (ellipsisSplit.hasLeadingEllipsis) {
      shown = ellipsisSplit.ellipsisPrefix;
      startIdx = ellipsisSplit.ellipsisPrefix.length;
      worldStore.setSpeech(shown, text, undefined, priority);
      const leadBeatMs = isSlowMood ? 380 : isShyMood ? 320 : isClippedMood ? 210 : 260;
      await sleep(leadBeatMs, signal);
      if (signal.aborted) return;
    }

    const blipStride = isSlowMood ? 4 : isClippedMood ? 2 : 3;
    let letterStep = 0;
    for (let i = startIdx; i < text.length; i++) {
      if (signal.aborted) return;
      const ch = text[i];
      shown += ch;
      worldStore.setSpeech(shown, text, undefined, priority);
      if (/[a-z0-9]/i.test(ch)) {
        if (letterStep % blipStride === 0) {
          soundEngine.playVoiceBlip(mood, ch.charCodeAt(0), voiceHint);
        }
        letterStep += 1;
      }
      const nextCh = text[i + 1] ?? '';
      const isEllipsisMid = ch === '.' && nextCh === '.';
      const pause = isEllipsisMid
        ? isSlowMood
          ? 145
          : 105
        : ch === '.' || ch === '?' || ch === '!'
          ? isSlowMood
            ? 300
            : isClippedMood
              ? 185
              : 235
          : ch === '—' || ch === '–' || ch === ';'
            ? isShyMood || isSlowMood
              ? 180
              : 135
            : ch === ','
              ? isSlowMood
                ? 125
                : 90
              : baseCharMs;
      await sleep(pause, signal);
    }
    // Auto-fade cleanly using live speechAutoFadeSec with dynamic length floor so longer replies never vanish mid-read
    const configuredFadeMs = Math.round(miConfigRef.current.bodyAudio.speechAutoFadeSec * 1000);
    const autoFadeMs = Math.max(configuredFadeMs, Math.min(9600, Math.max(4200, text.length * 72)));
    worldStore.setSpeech(text, text, autoFadeMs, priority);
    await sleep(360, signal);
  }
}

export const actionRunner = new ActionRunner();

if (typeof window !== 'undefined') {
  (window as unknown as { __actionRunner?: ActionRunner }).__actionRunner = actionRunner;
}

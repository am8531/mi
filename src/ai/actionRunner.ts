import type {
  ActionStep,
  CompanionMood,
  CompanionResponse,
  RoutingTier,
} from '../types';
import { worldStore } from '../store/worldStore';
import { canvasNormToWorld, LANDMARKS, resolveMoveTarget } from '../utils/navigation';
import {
  buildFloorScanSequence,
  buildWorldSurveySequence,
} from '../utils/organicMotion';
import { soundEngine } from '../audio/soundEngine';
import { miBrainRuntime } from '../brain/miBrainRuntime';
import { miCortexRuntime } from '../brain/miCortexRuntime';
import {
  EARS_INTENT_LABELS,
  type EarsIntentId,
} from '../brain/miEarsBrain';
import { onnxSenses } from '../brain/onnxSenses';
import { sanitizeSpokenText } from './actionSchema';
import { requestCompanionTurn } from './geminiClient';
import { tryResolveLocalIntent } from './localIntentRouter';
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
                ? 'okay, dimming the streetlamp down a touch.'
                : 'oh—let me brighten the little streetlamp for us!',
              emotion: 'happy',
            },
          ],
        };
      case 'landmark_tree':
        return {
          mood: 'curious',
          steps: [
            { type: 'interact_landmark', landmark: 'tree' },
            { type: 'speak', text: 'ting-ling... listen to the wind chimes!', emotion: 'curious' },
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
          mood: 'smug',
          steps: [
            { type: 'change_appearance', wearHat: nextHat },
            {
              type: 'speak',
              text: nextHat ? 'beret back on! looking snappy.' : 'beret off—letting my hair breathe!',
              emotion: 'smug',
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
            { type: 'speak', text: `ta-da! switched to ${nextOutfit} ink tones!`, emotion: 'happy' },
          ],
        };
      }
      case 'toy_music_box': {
        const existing = st.props.find((p) => p.kind === 'music_box');
        return {
          mood: 'happy',
          steps: existing
            ? [
                { type: 'interact_prop', propId: existing.id, interaction: 'wind' },
                { type: 'speak', text: 'winding up the little music box...', emotion: 'happy' },
              ]
            : [
                { type: 'spawn_prop', propKind: 'music_box' },
                { type: 'speak', text: 'brought out the music box for us!', emotion: 'happy' },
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
                { type: 'speak', text: 'boop—catch!', emotion: 'happy' },
              ]
            : [
                { type: 'spawn_prop', propKind: 'ball' },
                { type: 'speak', text: 'bouncy ball time!', emotion: 'happy' },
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
                { type: 'speak', text: 'rolling the die... fingers crossed!', emotion: 'curious' },
              ]
            : [
                { type: 'spawn_prop', propKind: 'dice' },
                { type: 'speak', text: 'got the lucky die ready!', emotion: 'curious' },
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
        const concept = miCortexRuntime.pickSketchConceptFromText(cleanInput);
        const target = /\beasel\b/.test(lower) ? 'easel' : 'floor';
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

  /**
   * Graceful warm offline reply if user is offline or Gemini Cloud API is unavailable.
   */
  private buildOfflineConversationFallback(
    cleanInput: string,
    sentiment: string,
  ): CompanionResponse {
    const snap = miBrainRuntime.getUiSnapshot();
    const isScold = sentiment === 'scold';
    let text = 'hmm... my cloud connection is napping right now, so it’s just my local paper brain! we can still draw, play tic-tac-toe, or poke around the garden.';
    if (isScold) {
      text = '...okay, okay! i’ll play fair and follow the rules from now on, promise.';
    } else if (sentiment === 'praise' || sentiment === 'comfort') {
      text = '...hehe, thank you! even offline, that made my cheeks warm.';
    } else if (sentiment === 'sad') {
      text = '...hey, i’m right here on the paper with you. want me to sketch something cozy?';
    } else if (sentiment === 'farewell') {
      text = 'bye for now! i’ll keep our paper world tidy till you get back.';
    } else if (/\?$/.test(cleanInput)) {
      text = `...ooh, that’s a big question for my tiny offline brain (feeling ${snap.dominantEmotion})! connect Gemini for deep chats, or ask me to draw or play!`;
    }
    return {
      mood: isScold ? 'sad' : sentiment === 'praise' ? 'happy' : 'curious',
      steps: [
        { type: 'emote', emotion: isScold ? 'sad' : 'curious', gesture: 'tilt' },
        { type: 'speak', text, emotion: isScold ? 'sad' : 'curious' },
      ],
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

    this.cancelCurrent();
    const controller = new AbortController();
    this.abortController = controller;
    this.running = true;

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
        }
        return;
      }

      const lowerRaw = cleanInput.toLowerCase();
      if (
        worldStore.getState().caughtButterfly &&
        /\b(let it go|release|set it free|free (the |it|butterfly))\b/.test(lowerRaw)
      ) {
        this.running = false;
        worldStore.setThinking(false);
        worldStore.releaseCaughtButterfly();
        return;
      }
      if (/\b(wind|play|spin|turn on)\b.*\bcarousel\b|\bcarousel\b.*\b(wind|play|spin)\b/.test(lowerRaw)) {
        this.running = false;
        worldStore.setThinking(false);
        worldStore.windCarousel('user');
        return;
      }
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

      // Step 1: Run Neural Ears embedding + Sentiment Bridge on every typed message!
      const embedRes = cleanInput
        ? await onnxSenses.embedText(cleanInput)
        : null;
      const route = embedRes
        ? miCortexRuntime.ears.classify(cleanInput, embedRes.vector)
        : null;

      if (route) {
        miBrainRuntime.applyEarsSentimentPulse(route.sentiment);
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

      const isOffline = typeof navigator !== 'undefined' && navigator.onLine === false;
      const useOfflineRouter =
        !forceCloudGemini &&
        Boolean(cleanInput) &&
        (st.settings.offlineFirstRouting || st.settings.localFastActions || isOffline);

      // Step 2: Offline-First Neural Ears Routing (0 Cloud Gemini calls for all world actions, sketches & Tic-Tac-Toe!)
      if (useOfflineRouter && route && embedRes) {
        const threshold = st.settings.earsEscalationThreshold ?? 0.56;
        const shouldHandleLocally =
          route.intent !== 'open_conversation' &&
          (route.confidence >= threshold || Boolean(route.matchedTaughtPhrase));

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

      // If browser is offline, never attempt Cloud Gemini — respond warmly offline!
      if (isOffline) {
        worldStore.setThinking(false);
        const fallbackResp = this.buildOfflineConversationFallback(
          cleanInput,
          route?.sentiment.dominantSentiment ?? 'neutral',
        );
        await this.executeResponse(fallbackResp, controller.signal, {
          tier: 'mi_brain',
          latencyMs: embedRes?.latencyMs ?? 1,
          actionSummary: 'offline local reply',
        });
        return;
      }

      // Step 3: Cloud LLM (Gemini API) ONLY for genuine open-ended conversation or custom SVG standees!
      const cloudStartedAt = Date.now();
      const result = await requestCompanionTurn(userInput, controller.signal);
      const cloudLatencyMs = Math.max(1, Date.now() - cloudStartedAt);
      if (controller.signal.aborted) return;

      worldStore.setThinking(false);
      if (!result.ok) {
        // Never crash or leave Mi mute if no API key is configured — fall back warmly!
        const fallbackResp = this.buildOfflineConversationFallback(
          cleanInput,
          route?.sentiment.dominantSentiment ?? 'neutral',
        );
        await this.executeResponse(fallbackResp, controller.signal, {
          tier: 'mi_brain',
          latencyMs: embedRes?.latencyMs ?? 1,
          actionSummary: 'offline fallback (no cloud key)',
        });
        return;
      }

      if (!silentUser && cleanInput) {
        miBrainRuntime.recordChatSentimentReward(cleanInput, result.response.mood);
      }

      await this.executeResponse(result.response, controller.signal, {
        tier: 'cloud_llm',
        latencyMs: cloudLatencyMs,
      });
    } catch (err) {
      if ((err as Error)?.name !== 'AbortError') {
        console.error('[actionRunner]', err);
      }
    } finally {
      if (this.abortController === controller) {
        this.running = false;
        worldStore.setThinking(false);
        worldStore.anim.isDrawing = false;
        worldStore.anim.isCrouching = false;
        worldStore.anim.handDrawWorldPos = null;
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
      latencyMs?: number;
      actionSummary?: string;
      skipTranscript?: boolean;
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
  }

  private async runStep(
    step: ActionStep,
    defaultMood: CompanionMood,
    signal: AbortSignal,
    meta?: {
      tier?: RoutingTier;
      latencyMs?: number;
      actionSummary?: string;
      skipTranscript?: boolean;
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
          const pts: [number, number, number][] = [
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
        const cleanText = sanitizeSpokenText(step.text);
        if (!cleanText) break;
        const emotion = step.emotion ?? defaultMood;
        worldStore.setMood(emotion);
        if (!meta?.skipTranscript) {
          worldStore.addTranscript('companion', cleanText, emotion, {
            tier: meta?.tier,
            latencyMs: meta?.latencyMs,
            actionSummary: meta?.actionSummary,
          });
        }
        await this.typewriterSpeak(cleanText, emotion, signal);
        break;
      }

      case 'draw': {
        const bridge = worldStore.canvases[step.canvas];
        if (!bridge) break;

        const edge = resolveMoveTarget(step.canvas, undefined, undefined, []);
        const [cx, , cz] = worldStore.anim.position;
        if (Math.hypot(edge.dest.x - cx, edge.dest.z - cz) > 0.9) {
          await this.runStep(
            { type: 'move_to', target: step.canvas },
            defaultMood,
            signal,
          );
        }

        worldStore.anim.isDrawing = true;
        worldStore.anim.drawingCanvas = step.canvas;
        worldStore.anim.isCrouching = step.canvas === 'floor';
        worldStore.setMood('focused');

        if (worldStore.getState().cameraFocus === 'auto') {
          worldStore.setAutoCameraTarget(
            step.canvas === 'floor' ? [0, 0.1, 2.2] : [-3.85, 1.5, -2.1],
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
        worldStore.triggerGesture('hop');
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
        soundEngine.playPaperPop();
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
        worldStore.triggerGesture('hop');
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
          soundEngine.playSoftChime(step.timeOfDay === 'twilight' ? 440 : 660);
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
          soundEngine.playPaperPop();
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

  private async typewriterSpeak(
    text: string,
    mood: CompanionMood,
    signal: AbortSignal,
  ): Promise<void> {
    worldStore.anim.lookTarget = null;
    if (mood === 'happy') {
      worldStore.triggerHeartBurst();
    }
    const baseCharMs =
      mood === 'sad' || mood === 'sleepy'
        ? 40
        : mood === 'smug' || mood === 'annoyed'
          ? 24
          : 28;
    let shown = '';
    for (let i = 0; i < text.length; i++) {
      if (signal.aborted) return;
      const ch = text[i];
      shown += ch;
      worldStore.setSpeech(shown, text);
      if (/[a-z0-9]/i.test(ch) && i % 2 === 0) {
        soundEngine.playVoiceBlip(mood, ch.charCodeAt(0));
      }
      const pause =
        ch === '.' || ch === '?' || ch === '!'
          ? 125
          : ch === ','
            ? 70
            : baseCharMs;
      await sleep(pause, signal);
    }
    const durSec = worldStore.getState().settings.speechDurationSec;
    worldStore.setSpeech(text, text, durSec > 0 ? durSec * 1000 : undefined);
    await sleep(360, signal);
  }
}

export const actionRunner = new ActionRunner();

if (typeof window !== 'undefined') {
  (window as unknown as { __actionRunner?: ActionRunner }).__actionRunner = actionRunner;
}

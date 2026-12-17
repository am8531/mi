import type { CompanionMood, MiHeldProp } from '../types';

export type CreatorSlashCommand =
  | { kind: 'spawn_ball' }
  | { kind: 'remove_ball' }
  | { kind: 'spawn_carousel' }
  | { kind: 'spawn_butterflies' }
  | { kind: 'spawn_net' }
  | { kind: 'spawn_gazebo' }
  | { kind: 'spawn_tea' }
  | { kind: 'spawn_tictactoe' }
  | { kind: 'spawn_garden' }
  | { kind: 'toggle_hat' };

/**
 * Pure offline parser for Project Carousel creator slash commands.
 * Intercepted locally before Gemini with zero network calls.
 */
export function parseSlashCommand(raw: string): CreatorSlashCommand | null {
  const trimmed = raw.trim().toLowerCase();
  if (!trimmed.startsWith('/')) return null;

  const tokens = trimmed.split(/\s+/);
  const cmd = tokens[0];
  const arg = tokens.slice(1).join(' ').replace(/[-_]+/g, '');

  if (cmd === '/hat' || (cmd === '/spawn' && arg === 'hat')) {
    return { kind: 'toggle_hat' };
  }

  if (cmd === '/remove' && (arg === 'ball' || arg === 'whiteball' || arg === 'grayball')) {
    return { kind: 'remove_ball' };
  }

  if (cmd === '/spawn') {
    if (arg === 'ball' || arg === 'whiteball' || arg === 'grayball') {
      return { kind: 'spawn_ball' };
    }
    if (arg === 'carousel' || arg === 'musicbox') {
      return { kind: 'spawn_carousel' };
    }
    if (arg === 'butterflies' || arg === 'butterfly') {
      return { kind: 'spawn_butterflies' };
    }
    if (arg === 'net' || arg === 'butterflynet') {
      return { kind: 'spawn_net' };
    }
    if (arg === 'gazebo' || arg === 'pavilion' || arg === 'lanternpavilion') {
      return { kind: 'spawn_gazebo' };
    }
    if (arg === 'tea' || arg === 'teacup' || arg === 'mug') {
      return { kind: 'spawn_tea' };
    }
    if (arg === 'tictactoe' || arg === 'ttt') {
      return { kind: 'spawn_tictactoe' };
    }
    if (arg === 'garden' || arg === 'flowers' || arg === 'flower') {
      return { kind: 'spawn_garden' };
    }
  }

  return null;
}

/**
 * Pure Ep 1 & Ep 6 Original Ball Object-Identity reaction helper.
 */
export function resolveBallIdentityReaction(ballGeneration: number): {
  mood: CompanionMood;
  text: string;
  isReplacement: boolean;
} {
  if (ballGeneration <= 1) {
    return {
      mood: 'curious',
      text: '...oh. a white ball. i like this one.',
      isReplacement: false,
    };
  }
  if (ballGeneration === 2) {
    return {
      mood: 'annoyed',
      text: "...hey. that's not my first ball! you just spawned a copy.",
      isReplacement: true,
    };
  }
  return {
    mood: 'sad',
    text: `...ball #${ballGeneration} isn't the same. i still miss my original first ball.`,
    isReplacement: true,
  };
}

export interface LiveAiStateInput {
  isThinking: boolean;
  isDrawing: boolean;
  isWindingCarousel: boolean;
  isSwingingNet: boolean;
  carouselSpinning: boolean;
  isSitting: boolean;
  isWalking: boolean;
  isNapping: boolean;
  heldProp: MiHeldProp;
  butterflyPerchOnMi: 'none' | 'hat' | 'hand';
  hasCaughtButterfly: boolean;
  caughtButterflyGrey: number;
  mood: CompanionMood;
}

export interface LiveAiStateBadge {
  category: string;
  detail: string;
}

/**
 * Pure Ep 1 Live AI State Card resolver — maps Mi's current embodied state
 * into a concise, readable paper-ink status pair (`Category · Sub-activity`).
 */
export function resolveLiveAiStateBadge(input: LiveAiStateInput): LiveAiStateBadge {
  if (input.isThinking) {
    return { category: 'Thinking', detail: 'Thinking it over' };
  }
  if (input.isWindingCarousel) {
    return { category: 'Playing', detail: 'Winding the carousel' };
  }
  if (input.isDrawing) {
    return { category: 'Drawing', detail: 'Sketching' };
  }
  const allowButterflies = (input as { butterfliesPresent?: boolean }).butterfliesPresent !== false;
  if (allowButterflies && input.isSwingingNet) {
    return { category: 'Playing', detail: 'Swinging the net' };
  }
  if (allowButterflies && input.butterflyPerchOnMi === 'hat') {
    return { category: 'Investigating', detail: 'Butterfly on hat' };
  }
  if (allowButterflies && input.butterflyPerchOnMi === 'hand') {
    return { category: 'Investigating', detail: 'Butterfly on hand' };
  }
  if (allowButterflies && input.hasCaughtButterfly) {
    return input.caughtButterflyGrey > 0.45
      ? { category: 'Worrying', detail: 'Butterfly turning grey' }
      : { category: 'Investigating', detail: 'Watching a butterfly' };
  }
  if (input.isSitting && input.carouselSpinning) {
    return { category: 'Sitting', detail: 'Listening to music' };
  }
  if (input.isSitting && input.heldProp === 'tea') {
    return { category: 'Resting', detail: 'Sipping cozy tea' };
  }
  if (input.isSitting) {
    return { category: 'Sitting', detail: 'Dangling legs on bench' };
  }
  if (input.carouselSpinning) {
    return { category: 'Listening', detail: 'Swaying to carousel waltz' };
  }
  if (input.heldProp === 'watering_can') {
    return { category: 'Tending', detail: 'Watering the flowers' };
  }
  if (input.heldProp === 'tea') {
    return { category: 'Resting', detail: 'Carrying warm tea' };
  }
  if (allowButterflies && input.heldProp === 'net') {
    return { category: 'Exploring', detail: 'Looking for butterflies' };
  }
  if (input.isNapping || input.mood === 'sleepy') {
    return { category: 'Resting', detail: 'Feeling drowsy' };
  }
  if (input.isWalking) {
    return { category: 'Exploring', detail: 'Wandering around' };
  }
  if (input.mood === 'curious') {
    return { category: 'Investigating', detail: 'Looking around quietly' };
  }
  if (input.mood === 'happy') {
    return { category: 'Content', detail: 'Enjoying the paper world' };
  }
  return { category: 'Exploring', detail: 'Taking in the silence' };
}

/**
 * Self-Directed Multi-Step Mini-Arcs & Interrupted-Activity Continuity (`miAutonomousArcs.ts`)
 * --------------------------------------------------------------------------------------------
 * Replaces disconnected random solo hops with coherent 2–3 step daily Project Carousel
 * mini-arcs (e.g., wind carousel -> sit listening on gazebo bench -> sketch at easel)
 * and tracks what Mi was doing right before the user spoke so she naturally references it.
 *
 * Pure helpers are deterministic and unit-tested without DOM/WebGL.
 */

import type { CarouselEra } from '../store/carouselStore';
import type { CarouselActionId } from './carouselYumiNet';

export interface AutonomousMiniArc {
  id: string;
  label: string;
  steps: readonly CarouselActionId[];
  /** Eras where this arc makes natural visual sense */
  preferredEras?: readonly CarouselEra[];
}

export const CAROUSEL_MINI_ARCS: readonly AutonomousMiniArc[] = [
  {
    id: 'carousel_music_break',
    label: 'winding the carousel and relaxing by the tune',
    steps: ['wind_carousel', 'sit_gazebo_bench', 'study_easel_sketch'],
  },
  {
    id: 'winter_warmth_arc',
    label: 'watching the snow then warming up by the amber lantern',
    steps: ['gaze_disc_edge', 'warm_by_lantern', 'read_pine_notes'],
    preferredEras: ['ep12_winter', 'twilight'],
  },
  {
    id: 'mirror_and_games_arc',
    label: 'testing her reflection then messing with the cups and blocks',
    steps: ['inspect_mirror', 'play_shell_cups', 'count_blocks'],
  },
  {
    id: 'garden_mail_arc',
    label: 'tending the crayon flowers and checking the mailbox',
    steps: ['admire_crayon_garden', 'check_mailbox'],
  },
  {
    id: 'sketch_and_play_arc',
    label: 'doodling then kicking the grey ball around',
    steps: ['study_easel_sketch', 'roll_ball', 'watch_butterflies'],
    preferredEras: ['daylight_void', 'ep12_winter'],
  },
];

export interface ActiveArcRuntime {
  arcId: string | null;
  arcLabel: string | null;
  steps: readonly CarouselActionId[];
  stepIndex: number;
  recentArcIds: string[];
  interruptedSummary: string | null;
  interruptedAtMs: number;
}

const INTERRUPTED_TTL_MS = 50_000;

export function createInitialArcRuntime(): ActiveArcRuntime {
  return {
    arcId: null,
    arcLabel: null,
    steps: [],
    stepIndex: 0,
    recentArcIds: [],
    interruptedSummary: null,
    interruptedAtMs: 0,
  };
}

/**
 * Pure helper: picks the next coherent action in an ongoing multi-step mini-arc,
 * or launches a fresh arc matching the current era & avoiding recent repeats.
 */
export function nextMiniArcStep(
  prev: ActiveArcRuntime,
  era: CarouselEra,
  rng: () => number = Math.random,
): { action: CarouselActionId; nextState: ActiveArcRuntime; startedNewArc: boolean } {
  if (era === 'white_void') {
    return {
      action: 'gaze_disc_edge',
      nextState: {
        ...prev,
        arcId: 'white_void_contemplation',
        arcLabel: 'wandering quietly in the blank white void',
        steps: ['gaze_disc_edge'],
        stepIndex: 0,
      },
      startedNewArc: prev.arcId !== 'white_void_contemplation',
    };
  }

  // Continue active arc if more steps remain
  if (prev.arcId && prev.stepIndex + 1 < prev.steps.length) {
    const nextIdx = prev.stepIndex + 1;
    return {
      action: prev.steps[nextIdx],
      nextState: {
        ...prev,
        stepIndex: nextIdx,
      },
      startedNewArc: false,
    };
  }

  // Pick a fresh mini-arc avoiding the last 2 completed arcs and favoring current era
  const recentSet = new Set(prev.recentArcIds.slice(-2));
  const candidates = CAROUSEL_MINI_ARCS.filter((a) => !recentSet.has(a.id));
  const pool = candidates.length > 0 ? candidates : CAROUSEL_MINI_ARCS;

  const weighted = pool.map((arc) => {
    const eraBoost = arc.preferredEras?.includes(era) ? 1.85 : 1.0;
    return { arc, weight: eraBoost };
  });
  const totalW = weighted.reduce((acc, w) => acc + w.weight, 0);
  let r = rng() * totalW;
  let chosen = weighted[0].arc;
  for (const entry of weighted) {
    r -= entry.weight;
    if (r <= 0) {
      chosen = entry.arc;
      break;
    }
  }

  return {
    action: chosen.steps[0],
    nextState: {
      ...prev,
      arcId: chosen.id,
      arcLabel: chosen.label,
      steps: chosen.steps,
      stepIndex: 0,
      recentArcIds: [...prev.recentArcIds, chosen.id].slice(-4),
    },
    startedNewArc: true,
  };
}

/**
 * Records what Mi was in the middle of doing right when the user interrupted her with chat.
 */
export function recordInterruptedActivity(
  prev: ActiveArcRuntime,
  currentActivityLabel: string | null,
  nowMs = Date.now(),
): ActiveArcRuntime {
  const cleanLabel = (currentActivityLabel || '').replace(/\s+/g, ' ').trim();
  if (!cleanLabel) return prev;
  const nextStep =
    prev.arcId && prev.stepIndex + 1 < prev.steps.length
      ? prev.steps[prev.stepIndex + 1].replace(/_/g, ' ')
      : null;
  const summary = nextStep
    ? `${cleanLabel.toLowerCase()} (was about to ${nextStep})`
    : cleanLabel.toLowerCase();
  return {
    ...prev,
    interruptedSummary: summary.slice(0, 88),
    interruptedAtMs: nowMs,
  };
}

export function formatInterruptedActivityLine(
  state: ActiveArcRuntime,
  nowMs = Date.now(),
): string | null {
  if (!state.interruptedSummary || nowMs - state.interruptedAtMs > INTERRUPTED_TTL_MS) {
    return null;
  }
  return state.interruptedSummary;
}

class MiAutonomousArcDirector {
  private state: ActiveArcRuntime = createInitialArcRuntime();

  public getState(): ActiveArcRuntime {
    return this.state;
  }

  public advance(era: CarouselEra): { action: CarouselActionId; arcLabel: string | null; stepNum: number; totalSteps: number } {
    const res = nextMiniArcStep(this.state, era);
    this.state = res.nextState;
    return {
      action: res.action,
      arcLabel: this.state.arcLabel,
      stepNum: this.state.stepIndex + 1,
      totalSteps: this.state.steps.length,
    };
  }

  public noteInterrupted(currentActivityLabel: string | null, nowMs = Date.now()): void {
    this.state = recordInterruptedActivity(this.state, currentActivityLabel, nowMs);
  }

  public getInterruptedSummary(nowMs = Date.now()): string | null {
    return formatInterruptedActivityLine(this.state, nowMs);
  }

  public clearInterrupted(): void {
    if (!this.state.interruptedSummary) return;
    this.state = { ...this.state, interruptedSummary: null, interruptedAtMs: 0 };
  }
}

export const miAutonomousArcDirector = new MiAutonomousArcDirector();

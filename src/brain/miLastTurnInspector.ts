/**
 * Structured Last-Turn Inspector Store (`miLastTurnInspector.ts`)
 * ---------------------------------------------------------------
 * Captures a clean, human-readable snapshot of Mi's most recent turn (prompt budget,
 * active game state, bond summary, live scene, recalled memories, raw output, guards
 * fired, anti-echo score, and latency) for instant inspection in OfflineCortexCard.
 */

import { useSyncExternalStore } from 'react';

export interface LastTurnInspectionSnapshot {
  turnSeq: number;
  timestamp: number;
  userText: string;
  engine: string;
  backend: string;
  presetId: string;
  latencyMs: number;
  tokensPerSec: number | null;
  promptTokensEst: number;
  trimmedHistoryTurns: number;
  activeGameLine: string | null;
  bondLine: string | null;
  liveSceneText: string;
  recalledMemories: string[];
  rawOutput: string;
  parsedExpr: string | null;
  parsedAction: string;
  guardsFired: string[];
  antiEchoSim: number;
  retryAdopted: boolean;
  finalReply: string;
}

class MiLastTurnInspectorStore {
  private current: LastTurnInspectionSnapshot | null = null;
  private seq = 0;
  private listeners = new Set<() => void>();

  public subscribe = (fn: () => void): (() => void) => {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  };

  public getSnapshot = (): LastTurnInspectionSnapshot | null => this.current;

  public recordTurn(data: Omit<LastTurnInspectionSnapshot, 'turnSeq' | 'timestamp'>): void {
    this.seq += 1;
    this.current = {
      ...data,
      turnSeq: this.seq,
      timestamp: Date.now(),
    };
    this.listeners.forEach((fn) => fn());
  }

  public clear(): void {
    this.current = null;
    this.listeners.forEach((fn) => fn());
  }
}

export const miLastTurnInspector = new MiLastTurnInspectorStore();

export function useLastTurnInspection(): LastTurnInspectionSnapshot | null {
  return useSyncExternalStore(
    miLastTurnInspector.subscribe,
    miLastTurnInspector.getSnapshot,
    miLastTurnInspector.getSnapshot,
  );
}

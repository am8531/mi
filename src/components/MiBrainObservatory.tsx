/**
 * MiBrainObservatory.tsx — Sci-Fi Biometric Neural Telemetry & Retinal HUD
 * ---------------------------------------------------------------------------
 * Deep-space obsidian-indigo holographic observatory ("Ghost-in-the-Machine /
 * Holographic Cortex") locked at 60 FPS on Android WebView:
 *  - LIVE CORTEX: Interactive pseudo-3D rotating icosahedral core + 5 orbiting
 *    cortical nodes + cubic-Bezier plasma packets + surprise shockwaves +
 *    live 768-dim spectral waveform + embedded Mind's Eye Retinal PIP Scanner,
 *    backed by the 3-module Tactical Telemetry Sub-Deck (MoE Personality Reactor,
 *    Emotional Phase-Space Radar, Inner Thought Decoder `th`).
 *  - MIND'S EYE:  Expanded Retinal Optical Scanner with crosshair reticle,
 *    scanline sweep, top-4 cosine lock bars, and one-tap Teach bar.
 *  - ENGRAMS:     Glowing recalled memory cards, 7 Named Landmark Familiarity
 *    Meters (LOCKED / UPDATING / ANOMALY, zero raw sector coords), Thought Stream.
 *  - ENGINES:     Dual-reactor cards for Slot 1 (LLM Cortex) & Slot 2 (Sensory
 *    NPU/CPU) + expandable monospace System Telemetry Log.
 */

import { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  ChevronDown,
  ChevronUp,
  Copy,
  Cpu,
  Database,
  Eye,
  Sparkles,
  Star,
  Terminal,
  Trash2,
  X,
  Zap,
} from 'lucide-react';
import {
  miFirstPersonVision,
  useFirstPersonVision,
  type MindInspectorTab,
} from '../brain/miFirstPersonVision';
import { useBrainSnapshot } from '../brain/miBrainRuntime';
import { EXPERT_META } from '../brain/miNeuralBrain';
import { useActiveInferenceSnapshot } from '../brain/miActiveInference';
import { useMindStream, type ThoughtTag } from '../brain/miMindStream';
import { miCortexRuntime, useCortexSnapshot } from '../brain/miCortexRuntime';
import { miNativeLlm, useNativeLlmSnapshot } from '../brain/miNativeLlm';
import { miNativeSenses, useNativeSensesSnapshot } from '../brain/miNativeSenses';
import { useUserAvatarPresence } from '../character/userAvatarPresence';
import { useDistillationSnapshot } from '../brain/miDistillationStore';
import { miWorkingMemory } from '../brain/miWorkingMemory';
import { onnxSenses } from '../brain/onnxSenses';
import { useLastTurnInspection } from '../brain/miLastTurnInspector';
import { miBondStore, resolveBondTier, useMiBondProfile } from '../brain/miEpisodicDistiller';
import { useMiGameBrainSnapshot } from '../brain/miGameStateEngine';
import {
  formatCortexParamBadge,
  useBuiltInCortexSnapshot,
} from '../brain/miBuiltInCortex';
import {
  miBrainWorker,
  useBrainWorkerSnapshot,
  useSemanticMemorySnapshot,
} from '../brain/miBrainWorker';
import { normalizeMemoryItemsToRecords } from '../brain/miSemanticMemory';
import { useEmotionStateSnapshot } from '../brain/miEmotionState';
import { useAgencySnapshot } from '../brain/miAgencyEngine';
import {
  miReflectionEngine,
  useReflectionSnapshot,
} from '../brain/miReflectionEngine';
import {
  MOE_REACTOR_COLORS,
  buildNamedLandmarkExpectations,
  formatLandmarkTacticalStatus,
  mapValenceArousalToPlot,
} from '../brain/observatoryMath';
import { useWorldStore, worldStore } from '../store/worldStore';
import { HolographicCortexCanvas } from './observatory/HolographicCortexCanvas';
import { RetinalScannerView, type VisionRenderMode } from './observatory/RetinalScannerView';

const OBSERVATORY_TABS: ReadonlyArray<{
  id: MindInspectorTab;
  label: string;
  Icon: typeof Activity;
}> = [
  { id: 'live', label: 'LIVE CORTEX', Icon: Activity },
  { id: 'vision', label: "MIND'S EYE", Icon: Eye },
  { id: 'memory', label: 'ENGRAMS', Icon: Database },
  { id: 'engines', label: 'ENGINES', Icon: Cpu },
];

const THOUGHT_TAG_STYLE: Record<ThoughtTag, { border: string; bg: string; text: string }> = {
  SEE: {
    border: 'rgba(34, 211, 238, 0.35)',
    bg: 'rgba(34, 211, 238, 0.12)',
    text: '#67E8F9',
  },
  HEAR: {
    border: 'rgba(56, 189, 248, 0.35)',
    bg: 'rgba(56, 189, 248, 0.12)',
    text: '#7DD3FC',
  },
  MEM: {
    border: 'rgba(167, 139, 250, 0.35)',
    bg: 'rgba(167, 139, 250, 0.12)',
    text: '#C4B5FD',
  },
  FEEL: {
    border: 'rgba(244, 114, 182, 0.35)',
    bg: 'rgba(244, 114, 182, 0.12)',
    text: '#F9A8D4',
  },
  DECIDE: {
    border: 'rgba(129, 140, 248, 0.35)',
    bg: 'rgba(129, 140, 248, 0.12)',
    text: '#A5B4FC',
  },
  SURPRISE: {
    border: 'rgba(251, 113, 133, 0.42)',
    bg: 'rgba(251, 113, 133, 0.14)',
    text: '#FDA4AF',
  },
};

function formatRelativeClock(ts: number): string {
  const diffSec = Math.max(0, Math.round((Date.now() - ts) / 1000));
  if (diffSec < 4) return 'NOW';
  if (diffSec < 60) return `${diffSec}S`;
  const mins = Math.floor(diffSec / 60);
  if (mins < 60) return `${mins}M`;
  return `${Math.floor(mins / 60)}H`;
}

// ---------------------------------------------------------------------------
// Module 1: MoE Personality Reactor (6 Radial Glowing Plasma Arcs)
// ---------------------------------------------------------------------------
function MoePersonalityReactor({
  expertWeights,
  dominantEmotion,
}: {
  expertWeights: ReadonlyArray<number>;
  dominantEmotion: string;
}) {
  const cx = 56;
  const cy = 56;
  const ringR = 40;
  const gateCount = Math.max(1, EXPERT_META.length);
  const slice = (Math.PI * 2) / gateCount;

  return (
    <section
      aria-label="MoE Personality Reactor"
      data-testid="moe-personality-reactor"
      className="obsidian-hud-card rounded-xl p-2.5 flex flex-col justify-between gap-2"
    >
      <div className="flex items-center justify-between gap-1">
        <h3 className="font-sketch-mono text-[9.5px] font-semibold uppercase tracking-wider text-sky-300 truncate">
          MOE REACTOR
        </h3>
        <span className="font-sketch-mono text-[9px] text-indigo-300 uppercase truncate">
          {dominantEmotion.replace(/_/g, ' ')}
        </span>
      </div>

      <div className="flex items-center gap-1.5">
        {/* Radial 12-Arc Plasma SVG */}
        <svg
          viewBox="0 0 112 112"
          className="w-[72px] h-[72px] shrink-0"
          role="img"
          aria-label="12 radial MoE personality gate arcs"
        >
          <circle
            cx={cx}
            cy={cy}
            r={ringR}
            fill="rgba(6, 9, 19, 0.72)"
            stroke="rgba(56, 189, 248, 0.14)"
            strokeWidth="1"
          />
          <circle
            cx={cx}
            cy={cy}
            r={22}
            fill="none"
            stroke="rgba(129, 140, 248, 0.18)"
            strokeDasharray="2 3"
            strokeWidth="1"
          />
          {EXPERT_META.map((meta, idx) => {
            const weight = Math.max(0.03, Math.min(1, expertWeights[idx] ?? 1 / gateCount));
            const color = MOE_REACTOR_COLORS[idx % MOE_REACTOR_COLORS.length];
            const gap = 0.085;
            const startAngle = -Math.PI / 2 + idx * slice + gap / 2;
            const maxSpan = slice - gap;
            const span = maxSpan * Math.max(0.28, Math.min(1, weight * 3.4));
            const endAngle = startAngle + span;
            const x1 = cx + Math.cos(startAngle) * ringR;
            const y1 = cy + Math.sin(startAngle) * ringR;
            const x2 = cx + Math.cos(endAngle) * ringR;
            const y2 = cy + Math.sin(endAngle) * ringR;
            const innerR = 26 + weight * 10;
            const midAngle = startAngle + maxSpan * 0.5;
            const tx = cx + Math.cos(midAngle) * innerR;
            const ty = cy + Math.sin(midAngle) * innerR;
            return (
              <g key={meta.id}>
                <path
                  d={`M ${x1.toFixed(1)} ${y1.toFixed(1)} A ${ringR} ${ringR} 0 0 1 ${x2.toFixed(1)} ${y2.toFixed(1)}`}
                  fill="none"
                  stroke={color}
                  strokeWidth={(2.8 + weight * 3.4).toFixed(1)}
                  strokeLinecap="round"
                  opacity={(0.42 + weight * 0.58).toFixed(2)}
                />
                <circle
                  cx={tx}
                  cy={ty}
                  r={1.35 + weight * 1.6}
                  fill={color}
                  opacity={(0.45 + weight * 0.55).toFixed(2)}
                />
              </g>
            );
          })}
          <text
            x={cx}
            y={cy - 1}
            textAnchor="middle"
            fill="#E2E8F0"
            fontSize="8.5"
            fontWeight="700"
            fontFamily="'IBM Plex Mono', ui-monospace, monospace"
          >
            {gateCount}-GATE
          </text>
          <text
            x={cx}
            y={cy + 9}
            textAnchor="middle"
            fill="#38BDF8"
            fontSize="7"
            fontFamily="'IBM Plex Mono', ui-monospace, monospace"
          >
            ACTIVE
          </text>
        </svg>

        {/* Compact 12-Gate Weight Readouts (2 columns x 6 rows) */}
        <div className="flex-1 min-w-0 grid grid-cols-2 gap-x-1.5 gap-y-0.5">
          {EXPERT_META.map((meta, idx) => {
            const pct = Math.round((expertWeights[idx] ?? 0) * 100);
            const color = MOE_REACTOR_COLORS[idx % MOE_REACTOR_COLORS.length];
            const compactLabel = meta.id === 'mischievous' ? 'Mischief' : meta.shortName;
            return (
              <div
                key={meta.id}
                className="flex items-center justify-between gap-0.5 font-sketch-mono text-[8px] leading-tight tabular-nums"
              >
                <span className="flex items-center gap-1 min-w-0 truncate text-slate-300">
                  <span
                    className="w-1.5 h-1.5 rounded-full shrink-0"
                    style={{ backgroundColor: color, boxShadow: `0 0 5px ${color}` }}
                  />
                  <span className="truncate">{compactLabel}</span>
                </span>
                <span className="text-sky-200/90 shrink-0">{pct}%</span>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}

// ---------------------------------------------------------------------------
// Module 2: Emotional Phase-Space Radar (Valence x Arousal + Rotating Sweep)
// ---------------------------------------------------------------------------
function EmotionalPhaseSpaceRadar({
  valence,
  arousal,
  moodTrail,
  stance,
}: {
  valence: number;
  arousal: number;
  moodTrail: ReadonlyArray<{ valence: number; arousal: number }>;
  stance: string;
}) {
  const size = 104;
  const half = size / 2;
  const r = 42;
  const currentPt = mapValenceArousalToPlot(valence, arousal, size, size, 12);
  const trailPts = moodTrail.map((p) => mapValenceArousalToPlot(p.valence, p.arousal, size, size, 12));

  return (
    <section
      aria-label="Emotional Phase-Space Radar"
      data-testid="emotional-phase-radar"
      className="obsidian-hud-card rounded-xl p-2.5 flex flex-col justify-between gap-1.5"
    >
      <div className="flex items-center justify-between gap-1">
        <h3 className="font-sketch-mono text-[9.5px] font-semibold uppercase tracking-wider text-sky-300 truncate">
          PHASE RADAR
        </h3>
        <span className="font-sketch-mono text-[9px] text-slate-300 tabular-nums shrink-0">
          V{valence >= 0 ? '+' : ''}
          {valence.toFixed(1)} A{arousal.toFixed(1)}
        </span>
      </div>

      <div className="flex items-center justify-center">
        <svg
          viewBox={`0 0 ${size} ${size}`}
          className="w-[92px] h-[92px]"
          role="img"
          aria-label="Circular phase-space radar plotting Valence by Arousal"
        >
          <defs>
            <linearGradient id="radarSweepGrad" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="rgba(56, 189, 248, 0)" />
              <stop offset="100%" stopColor="rgba(56, 189, 248, 0.34)" />
            </linearGradient>
          </defs>

          {/* Radar scope background & concentric rings */}
          <circle
            cx={half}
            cy={half}
            r={r}
            fill="rgba(6, 9, 19, 0.85)"
            stroke="rgba(56, 189, 248, 0.32)"
            strokeWidth="1"
          />
          <circle cx={half} cy={half} r={r * 0.66} fill="none" stroke="rgba(56, 189, 248, 0.14)" strokeWidth="0.8" />
          <circle cx={half} cy={half} r={r * 0.33} fill="none" stroke="rgba(56, 189, 248, 0.14)" strokeWidth="0.8" />

          {/* Crosshair axes */}
          <line x1={half} y1={half - r} x2={half} y2={half + r} stroke="rgba(129, 140, 248, 0.18)" strokeDasharray="2 2" />
          <line x1={half - r} y1={half} x2={half + r} y2={half} stroke="rgba(129, 140, 248, 0.18)" strokeDasharray="2 2" />

          {/* Rotating phosphor sweep beam */}
          <g className="hud-radar-sweep">
            <path
              d={`M ${half} ${half} L ${half} ${half - r} A ${r} ${r} 0 0 1 ${(half + r * 0.72).toFixed(1)} ${(half - r * 0.69).toFixed(1)} Z`}
              fill="url(#radarSweepGrad)"
            />
            <line x1={half} y1={half} x2={half} y2={half - r} stroke="#38BDF8" strokeWidth="1.1" opacity="0.85" />
          </g>

          {/* Phosphor Valence x Arousal trail */}
          {trailPts.length > 1 && (
            <polyline
              fill="none"
              stroke="rgba(34, 211, 238, 0.45)"
              strokeWidth="1.3"
              strokeLinecap="round"
              strokeLinejoin="round"
              points={trailPts.map((pt) => `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`).join(' ')}
            />
          )}
          {trailPts.map((pt, idx) => (
            <circle
              key={idx}
              cx={pt.x}
              cy={pt.y}
              r={1.8}
              fill={`rgba(56, 189, 248, ${(((idx + 1) / (trailPts.length + 2)) * 0.65).toFixed(2)})`}
            />
          ))}

          {/* Live target blip */}
          <circle cx={currentPt.x} cy={currentPt.y} r={6.5} fill="rgba(56, 189, 248, 0.2)" />
          <circle
            cx={currentPt.x}
            cy={currentPt.y}
            r={3}
            fill="#38BDF8"
            stroke="#F8FAFC"
            strokeWidth="1"
          />

          {/* Compact quadrant ticks */}
          <text x={half} y={9} textAnchor="middle" fill="rgba(148,163,184,0.75)" fontSize="6.5" fontFamily="'IBM Plex Mono', monospace">
            HIGH A
          </text>
          <text x={half} y={size - 3} textAnchor="middle" fill="rgba(148,163,184,0.75)" fontSize="6.5" fontFamily="'IBM Plex Mono', monospace">
            CALM
          </text>
        </svg>
      </div>

      <div className="flex items-center justify-between gap-1 font-sketch-mono text-[9px] text-slate-400">
        <span className="truncate">STANCE</span>
        <span className="text-sky-200 uppercase truncate">{stance.replace(/_/g, ' ')}</span>
      </div>
    </section>
  );
}

// ---------------------------------------------------------------------------
// Main Sci-Fi Biometric Neural Telemetry & Retinal HUD Component
// ---------------------------------------------------------------------------
export function MiBrainObservatory() {
  const vision = useFirstPersonVision();
  const brain = useBrainSnapshot();
  const activeInf = useActiveInferenceSnapshot();
  const stream = useMindStream();
  const cortex = useCortexSnapshot();
  const nativeLlm = useNativeLlmSnapshot();
  const nativeSenses = useNativeSensesSnapshot();
  const distill = useDistillationSnapshot();
  const builtInCortex = useBuiltInCortexSnapshot();
  const workerSnap = useBrainWorkerSnapshot();
  const emoSnap = useEmotionStateSnapshot();
  const semanticMem = useSemanticMemorySnapshot();
  const agencySnap = useAgencySnapshot();
  const reflectionSnap = useReflectionSnapshot();
  const avatarPresence = useUserAvatarPresence();
  const memories = useWorldStore((s) => s.memories);
  const easelDataUrl = useWorldStore((s) => s.easelDataUrl);
  const floorDataUrl = useWorldStore((s) => s.floorDataUrl);

  const [visionMode, setVisionMode] = useState<VisionRenderMode>('understood');
  const [teachInput, setTeachInput] = useState('');
  const [teachStatus, setTeachStatus] = useState<string | null>(null);
  const [teachingBusy, setTeachingBusy] = useState(false);
  const [llmDiagResult, setLlmDiagResult] = useState<string | null>(null);
  const [llmDiagBusy, setLlmDiagBusy] = useState(false);
  const [logsExpanded, setLogsExpanded] = useState(false);
  const [copiedLogs, setCopiedLogs] = useState(false);
  const [turnInspectorOpen, setTurnInspectorOpen] = useState(false);
  const [newMemoryDraft, setNewMemoryDraft] = useState('');
  const lastTurn = useLastTurnInspection();
  const bondProfile = useMiBondProfile();
  const gameBrain = useMiGameBrainSnapshot();

  const landmarks = useMemo(
    () => buildNamedLandmarkExpectations(activeInf.expectations),
    [activeInf.expectations],
  );

  const workingMemoryNote = useMemo(() => {
    const raw = miWorkingMemory.formatForHeader();
    return raw && raw.trim().length > 0 ? raw : 'Holding clearing landmarks in working memory.';
  }, [stream.currentThoughtAt, stream.thoughts.length]);

  const activeTab: MindInspectorTab = vision.activeTab;

  // Request an immediate live POV glance when opening LIVE CORTEX (for PIP) or MIND'S EYE
  useEffect(() => {
    if (vision.inspectorOpen && (activeTab === 'live' || activeTab === 'vision')) {
      miFirstPersonVision.requestImmediateGlance('observatory_open');
    }
  }, [vision.inspectorOpen, activeTab]);

  if (!vision.inspectorOpen) return null;

  const handleTeach = async (source: 'view' | 'canvas') => {
    const clean = teachInput.trim();
    if (!clean || teachingBusy) return;
    setTeachingBusy(true);
    setTeachStatus(null);
    try {
      const proto =
        source === 'view'
          ? await miCortexRuntime.teachCurrentViewByLabel(clean)
          : await miCortexRuntime.teachCurrentCanvasByLabel(clean);
      if (proto) {
        setTeachStatus(`ENCODED ENGRAM // "${proto.label.toUpperCase()}"`);
        setTeachInput('');
      } else {
        setTeachStatus('NO RETINAL FRAME LOCKED YET.');
      }
    } catch {
      setTeachStatus('ENCODE ERROR // RETRY');
    } finally {
      setTeachingBusy(false);
    }
  };

  const handleTestLlm = async () => {
    if (llmDiagBusy) return;
    setLlmDiagBusy(true);
    setLlmDiagResult(null);
    try {
      const res = await miNativeLlm.runDiagnosticTest();
      setLlmDiagResult(
        res.ok
          ? `PULSE OK · ${res.latencyMs}MS${res.reply ? ` · "${res.reply.slice(0, 30)}"` : ''}`
          : res.error || 'SLOT 1 LLM STANDBY.',
      );
    } catch {
      setLlmDiagResult('SLOT 1 UNAVAILABLE IN WEB PREVIEW.');
    } finally {
      setLlmDiagBusy(false);
    }
  };

  const handleCopyLogs = async () => {
    try {
      const text = cortex.onnx.runtimeLogs
        .map((l) => `[${new Date(l.ts).toLocaleTimeString()}] ${l.level.toUpperCase()} ${l.message}`)
        .join('\n');
      await navigator.clipboard.writeText(text || '(No telemetry logs yet)');
      setCopiedLogs(true);
      setTimeout(() => setCopiedLogs(false), 1600);
    } catch {
      /* ignore clipboard restrictions */
    }
  };

  const slot2LatencyMs = nativeSenses.eyesLatencyMs || vision.lastClipLatencyMs || 0;
  const earsLatencyMs = nativeSenses.earsLatencyMs || cortex.onnx.ears.lastLatencyMs || 0;
  const latencyBadgeText = nativeSenses.isNativePlatform
    ? `SLOT 2 · ${Math.round(slot2LatencyMs)}MS`
    : `${(vision.lastClipBackend || 'EYES').toUpperCase()} · ${Math.round(slot2LatencyMs)}MS`;

  const slot1Ready = Boolean(nativeLlm.activeModelKey || nativeLlm.activeCustomFilename);
  const slot1Busy = Boolean(nativeLlm.busyModelKey || nativeLlm.busyCustomFilename);

  const kvCacheStatus =
    stream.lastKvCacheHit === true
      ? 'WARM HIT'
      : stream.lastKvCacheHit === false
        ? 'PREFILL'
        : slot1Ready
          ? 'READY'
          : 'STANDBY';

  const surprisePct = Math.max(0, Math.min(100, Math.round(activeInf.currentSurprisePct)));
  const surpriseTone =
    surprisePct >= 42
      ? 'text-rose-300 border-rose-400/40 bg-rose-500/15'
      : surprisePct >= 20
        ? 'text-amber-300 border-amber-400/40 bg-amber-500/15'
        : 'text-sky-300 border-sky-400/35 bg-sky-500/12';

  return (
    <div
      role="dialog"
      aria-label="Mi's Mind Holographic Neural Telemetry Observatory"
      data-testid="mi-brain-observatory"
      className="fixed inset-x-2.5 top-[88px] bottom-[124px] sm:inset-auto sm:top-[92px] sm:right-4 sm:w-[540px] sm:max-h-[calc(100dvh-218px)] z-50 flex flex-col rounded-2xl obsidian-hud-shell text-slate-100 overflow-hidden"
    >
      {/* Tactical Corner Reticle Brackets on Outer Shell */}
      <span className="pointer-events-none absolute top-1.5 left-1.5 w-3 h-3 border-t-[1.5px] border-l-[1.5px] border-sky-400/65 z-20" />
      <span className="pointer-events-none absolute top-1.5 right-1.5 w-3 h-3 border-t-[1.5px] border-r-[1.5px] border-sky-400/65 z-20" />
      <span className="pointer-events-none absolute bottom-1.5 left-1.5 w-3 h-3 border-b-[1.5px] border-l-[1.5px] border-indigo-400/65 z-20" />
      <span className="pointer-events-none absolute bottom-1.5 right-1.5 w-3 h-3 border-b-[1.5px] border-r-[1.5px] border-indigo-400/65 z-20" />

      {/* Header Telemetry Bar */}
      <div className="flex items-center justify-between gap-2 px-4 pt-3 pb-2.5 border-b border-sky-400/20 bg-[#070B17]/90 shrink-0">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-7 h-7 rounded-lg border border-sky-400/40 bg-sky-500/15 flex items-center justify-center shrink-0 shadow-[0_0_12px_rgba(56,189,248,0.2)]">
            <Zap className="w-3.5 h-3.5 text-sky-300" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-1.5 flex-wrap">
              <h2 className="font-sketch-mono text-xs sm:text-[13px] font-bold tracking-wider uppercase text-slate-100 truncate">
                MI’S MIND // CORTEX HUD
              </h2>
              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded border border-sky-400/35 bg-sky-500/12 font-sketch-mono text-[9.5px] font-semibold uppercase text-sky-200 whitespace-nowrap">
                <span className="w-1.5 h-1.5 rounded-full bg-cyan-300 observatory-pulse-dot" />
                {brain.dominantEmotion}
              </span>
              <span
                data-testid="observatory-builtin-cortex-badge"
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded border border-violet-400/40 bg-violet-500/15 font-sketch-mono text-[9px] font-semibold text-violet-200 whitespace-nowrap tabular-nums"
              >
                Built-In Cortex · {formatCortexParamBadge(builtInCortex.paramCount)}
              </span>
              <span
                data-testid="worker-status-badge"
                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded border font-sketch-mono text-[9px] font-semibold whitespace-nowrap tabular-nums ${
                  workerSnap.mode === 'off_thread_active'
                    ? 'border-emerald-400/45 bg-emerald-500/15 text-emerald-200'
                    : 'border-amber-400/45 bg-amber-500/15 text-amber-200'
                }`}
              >
                <span
                  className={`w-1.5 h-1.5 rounded-full ${
                    workerSnap.mode === 'off_thread_active' ? 'bg-emerald-300' : 'bg-amber-300'
                  }`}
                />
                {workerSnap.statusLabel}
              </span>
              {avatarPresence.active && (
                <span
                  data-testid="observatory-avatar-presence-badge"
                  className="inline-flex items-center gap-1 px-2 py-0.5 rounded border border-emerald-400/40 bg-emerald-500/15 font-sketch-mono text-[9px] font-semibold text-emerald-200 whitespace-nowrap tabular-nums"
                >
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-300" />
                  Presence: With You ({avatarPresence.distanceToMi.toFixed(1)}m ·{' '}
                  {avatarPresence.hugPhase !== 'none'
                    ? 'Hugging'
                    : avatarPresence.isFirstPerson
                      ? '1st Person'
                      : '3rd Person'}
                  )
                </span>
              )}
            </div>
          </div>
        </div>
        <button
          type="button"
          aria-label="Close Mi's Mind Observatory"
          data-testid="close-observatory-btn"
          onClick={() => miFirstPersonVision.setInspectorOpen(false)}
          className="w-8 h-8 rounded-lg border border-sky-400/20 bg-slate-900/70 flex items-center justify-center text-slate-300 hover:text-sky-200 hover:border-sky-400/55 transition-colors cursor-pointer shrink-0"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* 4 Segmented Tactical Tabs */}
      <div
        role="tablist"
        aria-label="Brain Observatory sections"
        className="grid grid-cols-4 gap-1 px-3 py-2 border-b border-sky-400/15 bg-[#050811]/95 shrink-0"
      >
        {OBSERVATORY_TABS.map(({ id, label, Icon }) => {
          const selected = activeTab === id;
          return (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={selected}
              data-testid={`observatory-tab-${id}`}
              onClick={() => miFirstPersonVision.setActiveTab(id)}
              className={`relative min-h-[34px] px-1 sm:px-2 rounded-lg flex items-center justify-center gap-1 font-sketch-mono text-[9.5px] sm:text-[10.5px] font-semibold tracking-tight sm:tracking-wide whitespace-nowrap transition-colors duration-100 cursor-pointer ${
                selected
                  ? 'bg-sky-500/20 text-sky-100 border border-sky-400/60 shadow-[0_0_14px_rgba(56,189,248,0.22)]'
                  : 'text-slate-400 border border-transparent hover:text-slate-200 hover:bg-slate-800/50'
              }`}
            >
              <Icon className={`hidden sm:block w-3.5 h-3.5 shrink-0 ${selected ? 'text-sky-300' : 'text-slate-500'}`} />
              <span>{label}</span>
              {selected && (
                <span className="pointer-events-none absolute inset-x-2 -bottom-[1px] h-[2px] rounded-full bg-gradient-to-r from-sky-400 via-cyan-300 to-indigo-400" />
              )}
            </button>
          );
        })}
      </div>

      {/* Scrollable Body */}
      <div className="flex-1 overflow-y-auto obsidian-scroll px-3.5 py-3 space-y-3">
        {/* ======================== TAB 1: LIVE CORTEX ======================== */}
        {activeTab === 'live' && (
          <>
            <HolographicCortexCanvas
              expertWeights={brain.expertWeights}
              surprisePct={activeInf.currentSurprisePct}
              pulses={stream.pulses}
              frameRevision={vision.frameRevision}
              frameTimestamp={vision.frameTimestamp}
              lastObservedAt={activeInf.lastObservedAt}
              dominantEmotion={brain.dominantEmotion}
              projectedBoxes={vision.projectedBoxes}
              primaryFocus={vision.primaryFocus}
              topClip={vision.clipInterpretations[0] ?? null}
              slot2LatencyMs={slot2LatencyMs}
              embeddingDim={stream.embeddingDim}
              embeddingSource={stream.embeddingSource}
              onExpandVision={() => miFirstPersonVision.setActiveTab('vision')}
            />

            {/* Tactical Telemetry Sub-Deck: 3 Compact Sci-Fi Modules */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              <MoePersonalityReactor
                expertWeights={brain.expertWeights}
                dominantEmotion={
                  worldStore.anim.reactionEmotion &&
                  performance.now() < worldStore.anim.reactionExpiresAt
                    ? worldStore.anim.liveRigEmotion || brain.dominantEmotion
                    : brain.dominantEmotion
                }
              />
              <EmotionalPhaseSpaceRadar
                valence={brain.affective4D.valence}
                arousal={brain.affective4D.arousal}
                moodTrail={stream.moodTrail}
                stance={brain.attitudeStance}
              />
            </div>

            {/* Module 3: Inner Thought Decoder (`th`) Terminal Readout */}
            <section
              aria-label="Inner Thought Decoder"
              data-testid="inner-thought-decoder"
              className="obsidian-hud-card rounded-xl p-3 space-y-2"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-sketch-mono text-[10px] font-semibold uppercase tracking-wider text-sky-300 flex items-center gap-1.5">
                  <Terminal className="w-3.5 h-3.5 text-indigo-300" />
                  <span>INNER THOUGHT DECODER (TH)</span>
                </span>
                <span
                  className={`px-2 py-0.5 rounded border font-sketch-mono text-[9.5px] font-semibold tabular-nums whitespace-nowrap ${surpriseTone}`}
                >
                  SURPRISE {surprisePct}%
                </span>
              </div>

              <div className="rounded-lg bg-[#050812] border border-sky-400/18 px-2.5 py-2 font-sketch-mono text-[11px] text-sky-100 leading-relaxed">
                <span className="text-sky-400 mr-1.5">&gt;</span>
                {stream.currentThought}
              </div>

              <div className="flex items-start justify-between gap-2 font-sketch-mono text-[10px] text-slate-400">
                <span className="text-indigo-300/85 shrink-0">WM_LOCK:</span>
                <span className="text-slate-300 text-right leading-snug line-clamp-2">
                  {workingMemoryNote}
                </span>
              </div>
            </section>

            {/* Module 3B: Brain Activity -> Reflecting (Stateless NPU/Local Inner Reflection) */}
            <section
              aria-label="Brain Activity Reflecting"
              data-testid="brain-reflecting-card"
              className="obsidian-hud-card rounded-xl p-3 space-y-2.5"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-sketch-mono text-[10px] font-semibold uppercase tracking-wider text-violet-300 flex items-center gap-1.5">
                  <Sparkles className="w-3.5 h-3.5 text-violet-300" />
                  <span>REFLECTING</span>
                </span>

                <span
                  data-testid="reflecting-status-badge"
                  className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded border font-sketch-mono text-[9.5px] font-semibold whitespace-nowrap ${
                    reflectionSnap.isReflecting
                      ? 'border-cyan-400/60 bg-cyan-500/20 text-cyan-100'
                      : 'border-violet-400/35 bg-violet-500/12 text-violet-200'
                  }`}
                >
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      reflectionSnap.isReflecting
                        ? 'bg-cyan-300 observatory-pulse-dot'
                        : 'bg-violet-300'
                    }`}
                  />
                  {reflectionSnap.statusLabel}
                </span>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2">
                <label className="inline-flex items-center gap-2 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={reflectionSnap.autoReflectEnabled}
                    onChange={(e) => miReflectionEngine.setAutoReflectEnabled(e.target.checked)}
                    data-testid="toggle-auto-reflect"
                    className="sr-only peer"
                  />
                  <span
                    aria-hidden="true"
                    className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full border transition-colors ${
                      reflectionSnap.autoReflectEnabled
                        ? 'bg-violet-500/45 border-violet-400/70'
                        : 'bg-slate-800/90 border-slate-600/70'
                    }`}
                  >
                    <span
                      className={`inline-block h-3.5 w-3.5 rounded-full bg-white transition-transform ${
                        reflectionSnap.autoReflectEnabled ? 'translate-x-4' : 'translate-x-0.5'
                      }`}
                    />
                  </span>
                  <span className="font-sketch-mono text-[10px] text-slate-200">
                    Auto-Reflect when idle
                  </span>
                </label>

                <button
                  type="button"
                  data-testid="reflect-now-btn"
                  disabled={reflectionSnap.isReflecting}
                  onClick={() => void miReflectionEngine.reflectNow({ reason: 'manual reflection', manual: true })}
                  className="px-2.5 py-1 rounded-lg border border-violet-400/45 bg-violet-500/18 hover:bg-violet-500/28 disabled:opacity-50 font-sketch-mono text-[10px] font-semibold uppercase tracking-wide text-violet-100 transition-colors cursor-pointer"
                >
                  {reflectionSnap.isReflecting ? 'Reflecting…' : 'Reflect Now'}
                </button>
              </div>

              <div
                data-testid="last-reflection-readout"
                className="rounded-lg bg-[#050812] border border-violet-400/18 px-2.5 py-2 space-y-1 font-sketch-mono text-[10.5px]"
              >
                {reflectionSnap.lastReflectionText ? (
                  <>
                    <div className="flex items-center justify-between gap-2 text-[9px] text-slate-400">
                      <span className="text-violet-300/90 uppercase">
                        {reflectionSnap.lastReflectionSource ?? 'Cortex'}
                      </span>
                      <span className="tabular-nums">
                        {reflectionSnap.lastReflectionAt
                          ? new Date(reflectionSnap.lastReflectionAt).toLocaleTimeString([], {
                              hour: '2-digit',
                              minute: '2-digit',
                              second: '2-digit',
                            })
                          : ''}
                      </span>
                    </div>
                    <p className="text-violet-100 leading-relaxed">
                      “{reflectionSnap.lastReflectionText}”
                    </p>
                    {reflectionSnap.lastDriveShiftSummary && (
                      <div className="text-[9px] text-emerald-300/90">
                        DRIVE_SHIFT · {reflectionSnap.lastDriveShiftSummary}
                      </div>
                    )}
                    {reflectionSnap.lastCoreMem && (
                      <div className="text-[9px] text-amber-200/90">
                        CORE_MEM · {reflectionSnap.lastCoreMem}
                      </div>
                    )}
                  </>
                ) : (
                  <p className="text-slate-400 text-[10px]">
                    Quiet reflection ready — Mi will pause to reflect when idle, or tap Reflect Now.
                  </p>
                )}
              </div>
            </section>

            {/* Module 4: Last-Turn Inspector + Active Game & Bond Telemetry */}
            <section
              aria-label="Last Turn Inspector"
              data-testid="cortex-last-turn-inspector"
              className="obsidian-hud-card rounded-xl p-3 space-y-2"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 min-w-0">
                  <Eye className="w-3.5 h-3.5 text-sky-300 shrink-0" />
                  <span className="font-sketch-mono text-[10px] font-semibold uppercase tracking-wider text-sky-300 truncate">
                    LAST-TURN INSPECTOR{lastTurn ? ` #${lastTurn.turnSeq}` : ''}
                  </span>
                </div>
                <div className="flex items-center gap-1.5 shrink-0">
                  {gameBrain.activeKind !== 'none' && (
                    <span className="px-1.5 py-0.5 rounded border border-amber-400/45 bg-amber-500/15 text-amber-200 font-sketch-mono text-[9px] font-semibold">
                      {gameBrain.activeKind === 'twenty_questions'
                        ? `20Q · T${gameBrain.twentyQ.turnCount}`
                        : gameBrain.activeKind.replace(/_/g, ' ')}
                    </span>
                  )}
                  <span className="px-1.5 py-0.5 rounded border border-sky-400/30 bg-sky-500/10 text-sky-200 font-sketch-mono text-[9px]">
                    {resolveBondTier(bondProfile).label}
                  </span>
                  <button
                    type="button"
                    data-testid="toggle-turn-inspector-btn"
                    onClick={() => setTurnInspectorOpen((v) => !v)}
                    className="px-2 py-0.5 rounded border border-sky-400/40 bg-sky-500/15 hover:bg-sky-500/25 text-sky-100 font-sketch-mono text-[9px] font-semibold cursor-pointer"
                  >
                    {turnInspectorOpen ? 'Hide' : 'Inspect'}
                  </button>
                </div>
              </div>

              {turnInspectorOpen && (
                <div className="rounded-lg bg-[#050812] border border-sky-400/18 px-2.5 py-2 font-sketch-mono text-[9.5px] text-slate-200 space-y-1">
                  {!lastTurn ? (
                    <p className="text-slate-400">
                      Send a chat message to inspect live scene context, game state, memories, and guards.
                    </p>
                  ) : (
                    <>
                      <div className="flex flex-wrap gap-x-2 text-sky-300 font-semibold">
                        <span>{lastTurn.engine} ({lastTurn.backend})</span>
                        <span>· {lastTurn.latencyMs}ms</span>
                        {lastTurn.promptTokensEst > 0 && <span>· ~{lastTurn.promptTokensEst} tok</span>}
                        <span>· {lastTurn.presetId}</span>
                      </div>
                      <div>
                        <span className="text-slate-400">USER: </span>
                        <span>{lastTurn.userText}</span>
                      </div>
                      <div>
                        <span className="text-slate-400">PARSED: </span>
                        <span>
                          expr={lastTurn.parsedExpr ?? 'none'} · act={lastTurn.parsedAction}
                          {lastTurn.guardsFired.length > 0 ? ` · guards=[${lastTurn.guardsFired.join(', ')}]` : ''}
                        </span>
                      </div>
                      {lastTurn.activeGameLine && (
                        <div className="text-amber-200">
                          <span>GAME: </span>
                          <span>{lastTurn.activeGameLine}</span>
                        </div>
                      )}
                      {lastTurn.bondLine && (
                        <div className="text-emerald-300">
                          <span>BOND: </span>
                          <span>{lastTurn.bondLine}</span>
                        </div>
                      )}
                      {lastTurn.liveSceneText && (
                        <pre className="whitespace-pre-wrap break-words text-[8.8px] text-slate-300 bg-[#080E1E] rounded p-1.5 border border-sky-400/12">
                          {lastTurn.liveSceneText}
                        </pre>
                      )}
                    </>
                  )}
                </div>
              )}
            </section>

            {/* Module 5: Active Agency Desire & 7 Homeostatic Drives (Off-Thread Worker) */}
            <section
              aria-label="Active Agency Desire and Homeostatic Drives"
              data-testid="active-agency-desire"
              className="obsidian-hud-card rounded-xl p-3 space-y-2"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-sketch-mono text-[10px] font-semibold uppercase tracking-wider text-emerald-300">
                  ACTIVE AGENCY DESIRE
                </span>
                <span className="px-2 py-0.5 rounded border border-emerald-400/35 bg-emerald-500/12 font-sketch-mono text-[9.5px] font-semibold text-emerald-200 whitespace-nowrap truncate max-w-[260px]">
                  {agencySnap.activeDesire}
                </span>
              </div>
              <div className="grid grid-cols-4 sm:grid-cols-7 gap-1.5 font-sketch-mono text-[9px]">
                {(
                  [
                    ['LONE', workerSnap.drives.loneliness, 'bg-indigo-400'],
                    ['WARM', workerSnap.drives.warmth, 'bg-rose-400'],
                    ['CURI', workerSnap.drives.curiosity, 'bg-sky-400'],
                    ['PLAY', workerSnap.drives.playfulness, 'bg-amber-400'],
                    ['ENER', workerSnap.drives.energy, 'bg-emerald-400'],
                    ['TRST', workerSnap.drives.trust, 'bg-cyan-400'],
                    ['GRDG', Math.max(workerSnap.drives.grudge, emoSnap.grudgeScore), 'bg-red-400'],
                  ] as const
                ).map(([lbl, val, barColor]) => (
                  <div
                    key={lbl}
                    className="rounded-md bg-[#050812] border border-sky-400/15 px-1.5 py-1 space-y-1"
                  >
                    <div className="flex items-center justify-between text-[8.5px] text-slate-400">
                      <span>{lbl}</span>
                      <span className="text-slate-200 tabular-nums">{Math.round(val * 100)}</span>
                    </div>
                    <div className="h-1 w-full rounded-full bg-slate-800 overflow-hidden">
                      <div
                        className={`h-full rounded-full ${barColor}`}
                        style={{ width: `${Math.round(val * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </section>
          </>
        )}

        {/* ======================== TAB 2: MIND'S EYE ======================== */}
        {activeTab === 'vision' && (
          <RetinalScannerView
            mode={visionMode}
            onModeChange={setVisionMode}
            frameRevision={vision.frameRevision}
            projectedBoxes={vision.projectedBoxes}
            primaryFocus={vision.primaryFocus}
            clipInterpretations={vision.clipInterpretations}
            isGlancing={vision.isGlancing}
            focusLineEnabled={vision.focusLineEnabled}
            latencyBadgeText={latencyBadgeText}
            slot2LatencyMs={slot2LatencyMs}
            embeddingDim={stream.embeddingDim}
            teachInput={teachInput}
            onTeachInputChange={setTeachInput}
            teachStatus={teachStatus}
            teachingBusy={teachingBusy}
            canTeachSketch={Boolean(easelDataUrl || floorDataUrl)}
            onTeach={(src) => void handleTeach(src)}
            taughtDoodles={cortex.visionTaughtDoodles}
          />
        )}

        {/* ======================== TAB 3: ENGRAMS ======================== */}
        {activeTab === 'memory' && (
          <div className="space-y-3">
            {/* Live Stored Memories, Bond Profile & Persistent Rivalry Editor */}
            <section
              data-testid="engrams-memory-editor"
              className="obsidian-hud-card rounded-xl p-3 space-y-2.5"
            >
              <div className="flex items-center justify-between gap-2">
                <h3 className="font-sketch-mono text-[10.5px] font-semibold uppercase tracking-wider text-violet-300">
                  MEMORY, BOND & RIVALRY EDITOR
                </h3>
                <span className="font-sketch-mono text-[9.5px] text-violet-200/85 tabular-nums">
                  {memories.length} MEM · {resolveBondTier(bondProfile).label}
                </span>
              </div>

              {/* Bond Profile Chips */}
              <div className="rounded-lg bg-[#060B18] border border-violet-400/20 px-2.5 py-2 space-y-1.5">
                <div className="flex items-center justify-between gap-2 flex-wrap font-sketch-mono text-[10px]">
                  <span className="text-slate-300">
                    Bond: <strong className="text-violet-200">{resolveBondTier(bondProfile).label}</strong> ·{' '}
                    {bondProfile.turnsTogether} turns · {bondProfile.sessionsCount} session{bondProfile.sessionsCount === 1 ? '' : 's'}
                  </span>
                  {bondProfile.userName ? (
                    <button
                      type="button"
                      onClick={() => miBondStore.setUserName(null)}
                      title="Clear remembered friend name"
                      className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded border border-sky-400/35 bg-sky-500/15 text-sky-200 hover:bg-rose-500/20 hover:border-rose-400/40 transition-colors"
                    >
                      name: {bondProfile.userName}
                      <X className="w-2.5 h-2.5" />
                    </button>
                  ) : (
                    <span className="text-slate-500 text-[9.5px]">name: not shared yet</span>
                  )}
                </div>

                {bondProfile.favoriteThings.length > 0 && (
                  <div className="flex items-center gap-1.5 flex-wrap">
                    <span className="font-sketch-mono text-[9px] uppercase text-slate-400">Likes:</span>
                    {bondProfile.favoriteThings.map((fav) => (
                      <button
                        key={fav}
                        type="button"
                        data-testid={`remove-favorite-${fav}`}
                        onClick={() => miBondStore.removeFavoriteThing(fav)}
                        title={`Remove "${fav}"`}
                        className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full border border-emerald-400/30 bg-emerald-500/10 text-emerald-200 font-sketch-mono text-[9.5px] hover:bg-rose-500/20 hover:border-rose-400/40 transition-colors"
                      >
                        {fav}
                        <X className="w-2.5 h-2.5" />
                      </button>
                    ))}
                  </div>
                )}

                {/* Persistent Game Rivalry Scoreboard */}
                <div className="flex items-center gap-2 flex-wrap font-sketch-mono text-[9.5px] text-amber-200/90 pt-0.5 border-t border-white/5">
                  <span>TTT: Mi {gameBrain.rivalry.tttMiWins}–{gameBrain.rivalry.tttFriendWins} You</span>
                  {gameBrain.rivalry.tttCheats > 0 && (
                    <span className="text-rose-300">({gameBrain.rivalry.tttCheats} cheat{gameBrain.rivalry.tttCheats === 1 ? '' : 's'})</span>
                  )}
                  <span className="text-slate-600">·</span>
                  <span>Cups: You {gameBrain.rivalry.shellFriendWins}–{gameBrain.rivalry.shellMiWins} Mi</span>
                  <span className="text-slate-600">·</span>
                  <span>20Q: {gameBrain.rivalry.twentyQWins}</span>
                  <span className="text-slate-600">·</span>
                  <span>Sketch: {gameBrain.rivalry.pictionaryWins}</span>
                </div>
              </div>

              {/* Quick-add memory form */}
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  const txt = newMemoryDraft.trim();
                  if (!txt) return;
                  worldStore.addMemory(txt, 'fact');
                  miBrainWorker.syncMemories(normalizeMemoryItemsToRecords(worldStore.getState().memories));
                  setNewMemoryDraft('');
                }}
                className="flex items-center gap-1.5"
              >
                <input
                  type="text"
                  value={newMemoryDraft}
                  onChange={(e) => setNewMemoryDraft(e.target.value)}
                  placeholder="Add a memory for Mi to remember..."
                  className="flex-1 rounded-lg bg-[#060B18] border border-white/15 px-2.5 py-1.5 text-[11px] text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-violet-400/50"
                />
                <button
                  type="submit"
                  disabled={!newMemoryDraft.trim()}
                  className="px-2.5 py-1.5 rounded-lg border border-violet-400/35 bg-violet-500/20 text-violet-100 font-sketch-mono text-[10px] hover:bg-violet-500/30 disabled:opacity-40 transition-colors"
                >
                  Save
                </button>
              </form>

              {/* Stored Memories List with 1-tap Delete */}
              {memories.length > 0 ? (
                <div className="space-y-1.5 max-h-[180px] overflow-y-auto pr-0.5">
                  {[...memories].reverse().map((mem) => (
                    <div
                      key={mem.id}
                      className="flex items-center justify-between gap-2 rounded-lg bg-[#060B18] border border-white/10 px-2.5 py-1.5"
                    >
                      <div className="min-w-0 flex-1">
                        <p className="text-[11.5px] text-slate-200 leading-snug break-words">{mem.text}</p>
                        <span className="font-sketch-mono text-[8.5px] uppercase text-slate-500">{mem.kind}</span>
                      </div>
                      <button
                        type="button"
                        data-testid={`delete-memory-${mem.id}`}
                        onClick={() => {
                          worldStore.removeMemory(mem.id);
                          miBrainWorker.syncMemories(
                            normalizeMemoryItemsToRecords(worldStore.getState().memories),
                          );
                        }}
                        title="Forget this memory"
                        className="p-1.5 rounded-md border border-white/10 text-slate-400 hover:text-rose-300 hover:border-rose-400/40 hover:bg-rose-500/15 transition-colors shrink-0"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="font-sketch-mono text-[10.5px] text-slate-400">
                  No stored memories yet — chat with Mi or add one above.
                </p>
              )}
            </section>

            {/* Recalled Memories as Glowing Neural Cards */}
            <section className="obsidian-hud-card rounded-xl p-3 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <h3 className="font-sketch-mono text-[10.5px] font-semibold uppercase tracking-wider text-sky-300">
                  RECALLED ENGRAMS
                </h3>
                <span className="font-sketch-mono text-[10px] text-indigo-300 tabular-nums">
                  {stream.recalledMemories.length > 0
                    ? `${stream.recalledMemories.length} ACTIVE`
                    : `${memories.length} STORED`}
                </span>
              </div>

              {stream.recalledMemories.length > 0 ? (
                <div className="space-y-1.5">
                  {stream.recalledMemories.map((mem) => (
                    <div
                      key={mem.id}
                      className="flex items-start justify-between gap-2.5 rounded-lg bg-[#060B18] border border-sky-400/20 px-2.5 py-2 shadow-[0_0_12px_rgba(56,189,248,0.06)]"
                    >
                      <p className="text-xs text-slate-200 leading-snug">{mem.text}</p>
                      <span className="px-1.5 py-0.5 rounded border border-sky-400/35 bg-sky-500/15 text-sky-200 font-sketch-mono text-[10px] tabular-nums shrink-0">
                        {mem.relevancePct}% COS
                      </span>
                    </div>
                  ))}
                </div>
              ) : memories.length > 0 ? (
                <div className="space-y-1.5">
                  {memories
                    .slice(-4)
                    .reverse()
                    .map((mem) => (
                      <div
                        key={mem.id}
                        className="flex items-start justify-between gap-2.5 rounded-lg bg-[#060B18] border border-indigo-400/20 px-2.5 py-2"
                      >
                        <p className="text-xs text-slate-200 leading-snug">{mem.text}</p>
                        <span className="px-1.5 py-0.5 rounded border border-indigo-400/35 bg-indigo-500/15 text-indigo-200 font-sketch-mono text-[9.5px] shrink-0">
                          STORED
                        </span>
                      </div>
                    ))}
                </div>
              ) : (
                <p className="font-sketch-mono text-[11px] text-slate-400">
                  Chat or teach Mi something new to encode neural engrams here.
                </p>
              )}
            </section>

            {/* Hybrid Semantic Concept-Cluster & TF-IDF Recalled Memories */}
            <section
              data-testid="observatory-semantic-engrams"
              className="obsidian-hud-card rounded-xl p-3 space-y-2"
            >
              <div className="flex items-center justify-between gap-2">
                <h3 className="font-sketch-mono text-[10.5px] font-semibold uppercase tracking-wider text-emerald-300">
                  TOP RECALLED SEMANTIC MEMORIES
                </h3>
                <span className="font-sketch-mono text-[9.5px] text-emerald-200/85 tabular-nums">
                  {semanticMem.topHits.length > 0
                    ? `${semanticMem.topHits.length} MATCHED`
                    : `${workerSnap.memoryCount} INDEXED`}
                </span>
              </div>
              {semanticMem.topHits.length > 0 ? (
                <div className="space-y-1.5">
                  {semanticMem.topHits.slice(0, 4).map((hit) => (
                    <div
                      key={hit.id}
                      className="rounded-lg bg-[#060B18] border border-emerald-400/25 px-2.5 py-2 space-y-1"
                    >
                      <div className="flex items-start justify-between gap-2">
                        <p className="text-xs text-slate-200 leading-snug">{hit.text}</p>
                        <span className="px-1.5 py-0.5 rounded border border-emerald-400/35 bg-emerald-500/15 text-emerald-200 font-sketch-mono text-[9.5px] tabular-nums shrink-0">
                          {hit.scorePct}%
                        </span>
                      </div>
                      <div className="flex items-center gap-1.5 flex-wrap font-sketch-mono text-[9px] text-slate-400">
                        <span className="uppercase text-sky-300">{hit.tier}</span>
                        {hit.clusters.map((c) => (
                          <span
                            key={c}
                            className="px-1.5 py-0.5 rounded bg-emerald-500/12 border border-emerald-400/25 text-emerald-200"
                          >
                            #{c}
                          </span>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="font-sketch-mono text-[10.5px] text-slate-400">
                  Chat with Mi to activate 7-cluster semantic &amp; TF-IDF concept recall (0.55 semantic · 0.25 salience · 0.20 recency).
                </p>
              )}
            </section>

            {/* Continuous Modern Hopfield Associative Engrams (256-D Softmax Attention) */}
            <section
              data-testid="observatory-hopfield-engrams"
              className="obsidian-hud-card rounded-xl p-3 space-y-2"
            >
              <div className="flex items-center justify-between gap-2">
                <h3 className="font-sketch-mono text-[10.5px] font-semibold uppercase tracking-wider text-violet-300">
                  HOPFIELD ASSOCIATIVE MEMORY (256-D)
                </h3>
                <span className="font-sketch-mono text-[10px] text-violet-200/90 tabular-nums">
                  {builtInCortex.hopfieldCount} / {builtInCortex.hopfieldCapacity} SLOTS
                </span>
              </div>

              {builtInCortex.lastHopfieldHits.length > 0 ? (
                <div className="space-y-1.5">
                  {builtInCortex.lastHopfieldHits.slice(0, 4).map((hit) => (
                    <div
                      key={hit.id}
                      className="flex items-start justify-between gap-2.5 rounded-lg bg-[#060B18] border border-violet-400/25 px-2.5 py-2"
                    >
                      <div className="min-w-0">
                        <div className="font-sketch-mono text-[10px] font-semibold text-violet-200 truncate">
                          {hit.topic} · <span className="text-slate-400">{hit.landmark}</span>
                        </div>
                        <p className="text-xs text-slate-300 leading-snug truncate">
                          {hit.snippet}
                        </p>
                      </div>
                      <span className="px-1.5 py-0.5 rounded border border-violet-400/40 bg-violet-500/15 text-violet-200 font-sketch-mono text-[9.5px] tabular-nums shrink-0">
                        {hit.attentionPct}% ATTN
                      </span>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="font-sketch-mono text-[10.5px] text-slate-400">
                  Talk, caress, or sketch with Mi to surface continuous Hopfield associations.
                </p>
              )}
            </section>

            {/* Named Landmark Familiarity Meters (LOCKED / UPDATING / ANOMALY, ZERO sector_*) */}
            <section className="obsidian-hud-card rounded-xl p-3 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <h3 className="font-sketch-mono text-[10.5px] font-semibold uppercase tracking-wider text-sky-300">
                  LANDMARK FAMILIARITY METERS
                </h3>
                <span className="font-sketch-mono text-[10px] text-slate-400">
                  7 NAMED SECTORS
                </span>
              </div>

              <div className="grid grid-cols-2 gap-1.5" data-testid="named-landmarks-list">
                {landmarks.map((lm) => {
                  const code = formatLandmarkTacticalStatus(lm.status);
                  const badgeTone =
                    code === 'ANOMALY'
                      ? 'border-rose-400/45 bg-rose-500/15 text-rose-200'
                      : code === 'UPDATING'
                        ? 'border-amber-400/45 bg-amber-500/15 text-amber-200'
                        : 'border-sky-400/35 bg-sky-500/12 text-sky-200';
                  const barColor =
                    code === 'ANOMALY'
                      ? '#FB7185'
                      : code === 'UPDATING'
                        ? '#FBBF24'
                        : '#38BDF8';
                  const familiarityPct = Math.max(12, Math.min(100, 100 - lm.surprisePct));
                  return (
                    <div
                      key={lm.key}
                      className="rounded-lg bg-[#060B18] border border-sky-400/15 px-2.5 py-2 space-y-1.5"
                    >
                      <div className="flex items-center justify-between gap-1.5">
                        <span className="font-sketch-mono text-[11px] font-semibold text-slate-200 truncate">
                          {lm.displayName}
                        </span>
                        <span
                          className={`px-1.5 py-0.5 rounded border font-sketch-mono text-[8.5px] font-semibold whitespace-nowrap ${badgeTone}`}
                        >
                          {code}
                        </span>
                      </div>
                      <div className="h-1 rounded-full bg-slate-800/90 overflow-hidden">
                        <div
                          className="h-full rounded-full transition-all duration-300"
                          style={{
                            width: `${familiarityPct}%`,
                            backgroundColor: barColor,
                          }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </section>

            {/* Chronological Thought Stream */}
            <section className="obsidian-hud-card rounded-xl p-3 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <h3 className="font-sketch-mono text-[10.5px] font-semibold uppercase tracking-wider text-sky-300">
                  THOUGHT STREAM
                </h3>
                <span className="font-sketch-mono text-[10px] text-slate-400 tabular-nums">
                  {stream.thoughts.length} EVENTS
                </span>
              </div>

              <div className="space-y-1.5 max-h-[172px] overflow-y-auto obsidian-scroll pr-1">
                {stream.thoughts
                  .slice(-14)
                  .reverse()
                  .map((entry) => {
                    const style = THOUGHT_TAG_STYLE[entry.tag] ?? THOUGHT_TAG_STYLE.DECIDE;
                    return (
                      <div
                        key={entry.id}
                        className="flex items-start gap-2 text-xs leading-snug py-1 border-b border-sky-400/10 last:border-b-0"
                      >
                        <span
                          className="px-1.5 py-0.5 rounded border font-sketch-mono text-[9px] font-semibold shrink-0 mt-0.5"
                          style={{
                            backgroundColor: style.bg,
                            borderColor: style.border,
                            color: style.text,
                          }}
                        >
                          {entry.tag}
                        </span>
                        <span className="flex-1 text-slate-200/90">{entry.text}</span>
                        <span className="font-sketch-mono text-[9.5px] text-slate-500 tabular-nums shrink-0">
                          {formatRelativeClock(entry.ts)}
                        </span>
                      </div>
                    );
                  })}
              </div>
            </section>
          </div>
        )}

        {/* ======================== TAB 4: ENGINES ======================== */}
        {activeTab === 'engines' && (
          <div className="space-y-3">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {/* Reactor 1: Slot 1 (LLM Cortex) */}
              <section className="obsidian-hud-card rounded-xl p-3 flex flex-col justify-between gap-2.5">
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="font-sketch-mono text-[10px] font-semibold uppercase tracking-wider text-sky-300">
                      SLOT 1 // LLM CORTEX
                    </h3>
                    <span
                      className={`px-2 py-0.5 rounded border font-sketch-mono text-[9px] font-semibold whitespace-nowrap ${
                        slot1Ready
                          ? 'border-emerald-400/45 bg-emerald-500/15 text-emerald-200'
                          : 'border-sky-400/30 bg-sky-500/10 text-sky-200'
                      }`}
                    >
                      {slot1Ready
                        ? 'ONLINE'
                        : slot1Busy
                          ? 'BOOTING'
                          : nativeLlm.isNativePlatform
                            ? 'STANDBY'
                            : 'WEB SIM'}
                    </span>
                  </div>

                  <p
                    className="font-sketch-mono text-[11px] font-medium text-slate-100 truncate"
                    title={nativeLlm.activeModelLabel ?? undefined}
                  >
                    {nativeLlm.activeModelLabel || 'Built-in Neural Companion'}
                  </p>

                  <div className="grid grid-cols-2 gap-2 text-[11px]">
                    <div className="rounded-lg bg-[#050812] border border-sky-400/18 px-2.5 py-1.5">
                      <div className="font-sketch-mono text-[8.5px] uppercase text-slate-400">
                        THROUGHPUT
                      </div>
                      <div className="font-sketch-mono font-semibold text-sky-200 tabular-nums">
                        {nativeLlm.lastTokensPerSec !== null && nativeLlm.lastTokensPerSec > 0
                          ? `${nativeLlm.lastTokensPerSec.toFixed(1)} tok/s`
                          : '—'}
                      </div>
                    </div>
                    <div className="rounded-lg bg-[#050812] border border-sky-400/18 px-2.5 py-1.5">
                      <div className="font-sketch-mono text-[8.5px] uppercase text-slate-400">
                        KV CACHE
                      </div>
                      <div className="font-sketch-mono font-semibold text-indigo-200">
                        {kvCacheStatus}
                      </div>
                    </div>
                  </div>
                </div>

                <div className="space-y-1.5">
                  <button
                    type="button"
                    disabled={llmDiagBusy}
                    onClick={() => void handleTestLlm()}
                    data-testid="observatory-test-llm-btn"
                    className="w-full min-h-[34px] px-3 rounded-lg bg-sky-500/20 hover:bg-sky-500/30 border border-sky-400/55 text-sky-100 font-sketch-mono text-[11px] font-semibold whitespace-nowrap disabled:opacity-45 transition-colors cursor-pointer"
                  >
                    {llmDiagBusy ? 'PULSING SLOT 1…' : 'Test Pulse'}
                  </button>
                  {llmDiagResult && (
                    <p className="font-sketch-mono text-[10px] text-cyan-300 leading-snug">
                      {llmDiagResult}
                    </p>
                  )}
                </div>
              </section>

              {/* Reactor 2: Slot 2 (Sensory NPU / CPU) */}
              <section className="obsidian-hud-card rounded-xl p-3 flex flex-col justify-between gap-2.5">
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="font-sketch-mono text-[10px] font-semibold uppercase tracking-wider text-sky-300">
                      SLOT 2 // SENSORY NPU
                    </h3>
                    <span
                      className={`px-2 py-0.5 rounded border font-sketch-mono text-[9px] font-semibold whitespace-nowrap ${
                        nativeSenses.status === 'ready'
                          ? 'border-emerald-400/45 bg-emerald-500/15 text-emerald-200'
                          : 'border-indigo-400/35 bg-indigo-500/12 text-indigo-200'
                      }`}
                    >
                      {nativeSenses.status === 'ready'
                        ? 'ACTIVE'
                        : nativeSenses.isNativePlatform
                          ? nativeSenses.status.toUpperCase()
                          : 'CPU FALLBACK'}
                    </span>
                  </div>

                  <div className="flex items-center justify-between rounded-lg bg-[#050812] border border-sky-400/18 px-2.5 py-1.5">
                    <span className="font-sketch-mono text-[11px] font-medium text-slate-200">
                      Live Eyes
                    </span>
                    <button
                      type="button"
                      role="switch"
                      aria-checked={nativeSenses.liveEyesEnabled}
                      onClick={() =>
                        miNativeSenses.setLiveEyesEnabled(!nativeSenses.liveEyesEnabled)
                      }
                      className={`px-2.5 py-0.5 rounded border font-sketch-mono text-[10px] font-semibold whitespace-nowrap cursor-pointer transition-colors ${
                        nativeSenses.liveEyesEnabled
                          ? 'border-cyan-400/60 bg-cyan-500/25 text-cyan-100'
                          : 'border-slate-700 bg-slate-900 text-slate-400'
                      }`}
                    >
                      {nativeSenses.liveEyesEnabled ? 'ON' : 'OFF'}
                    </button>
                  </div>

                  <div className="grid grid-cols-2 gap-2 text-[11px]">
                    <div className="rounded-lg bg-[#050812] border border-sky-400/18 px-2.5 py-1.5">
                      <div className="font-sketch-mono text-[8.5px] uppercase text-slate-400">
                        EMBED MS
                      </div>
                      <div className="font-sketch-mono font-semibold text-sky-200 tabular-nums">
                        {Math.round(earsLatencyMs)} / {Math.round(slot2LatencyMs)}ms
                      </div>
                    </div>
                    <div className="rounded-lg bg-[#050812] border border-sky-400/18 px-2.5 py-1.5">
                      <div className="font-sketch-mono text-[8.5px] uppercase text-slate-400 flex items-center gap-1">
                        <Star className="w-2.5 h-2.5 text-amber-300 fill-amber-300" />
                        <span>DISTILL</span>
                      </div>
                      <div className="font-sketch-mono font-semibold text-amber-200 tabular-nums">
                        {distill.starredCount} ★ / {distill.savedCount}
                      </div>
                    </div>
                  </div>
                </div>

                <p className="font-sketch-mono text-[9.5px] text-slate-400 leading-snug">
                  768-D multimodal vectors drive live POV locks, spectral ripples &amp; taught sketches.
                </p>
              </section>
            </div>

            {/* Reactor 3: Always-On Built-In Neural Cortex (Pure Float32Array) */}
            <section
              data-testid="observatory-builtin-cortex-card"
              className="obsidian-hud-card rounded-xl p-3 space-y-2.5"
            >
              <div className="flex items-center justify-between gap-2">
                <h3 className="font-sketch-mono text-[10px] font-semibold uppercase tracking-wider text-violet-300">
                  BUILT-IN CORTEX // {formatCortexParamBadge(builtInCortex.paramCount).toUpperCase()} (
                  {builtInCortex.ramKb >= 1024
                    ? `${(builtInCortex.ramKb / 1024).toFixed(1)} MB`
                    : `${builtInCortex.ramKb} KB`}
                  )
                </h3>
                <span className="px-2 py-0.5 rounded border border-emerald-400/45 bg-emerald-500/15 font-sketch-mono text-[9px] font-semibold text-emerald-200 whitespace-nowrap">
                  ALWAYS ON
                </span>
              </div>

              <div className="grid grid-cols-4 gap-2 text-[11px]">
                <div className="rounded-lg bg-[#050812] border border-violet-400/20 px-2.5 py-1.5">
                  <div className="font-sketch-mono text-[8.5px] uppercase text-slate-400">
                    GRU NORM
                  </div>
                  <div className="font-sketch-mono font-semibold text-violet-200 tabular-nums">
                    {builtInCortex.gruNorm.toFixed(2)}
                  </div>
                </div>
                <div className="rounded-lg bg-[#050812] border border-violet-400/20 px-2.5 py-1.5">
                  <div className="font-sketch-mono text-[8.5px] uppercase text-slate-400">
                    HOPFIELD
                  </div>
                  <div className="font-sketch-mono font-semibold text-sky-200 tabular-nums">
                    {builtInCortex.hopfieldCount}/{builtInCortex.hopfieldCapacity}
                  </div>
                </div>
                <div className="rounded-lg bg-[#050812] border border-violet-400/20 px-2.5 py-1.5">
                  <div className="font-sketch-mono text-[8.5px] uppercase text-slate-400">
                    PLASTICITY
                  </div>
                  <div className="font-sketch-mono font-semibold text-emerald-200 tabular-nums">
                    {builtInCortex.plasticityUpdates} upd
                  </div>
                </div>
                <div className="rounded-lg bg-[#050812] border border-violet-400/20 px-2.5 py-1.5">
                  <div className="font-sketch-mono text-[8.5px] uppercase text-slate-400">
                    FORWARD
                  </div>
                  <div className="font-sketch-mono font-semibold text-cyan-200 tabular-nums">
                    {builtInCortex.lastForwardMs.toFixed(2)}ms
                  </div>
                </div>
              </div>

              <div className="flex items-center justify-between gap-2 font-sketch-mono text-[9.5px] text-slate-400 pt-1 border-t border-violet-400/15">
                <span>
                  NEURAL WORKER:{' '}
                  <strong
                    className={
                      workerSnap.mode === 'off_thread_active'
                        ? 'text-emerald-300'
                        : 'text-amber-300'
                    }
                  >
                    {workerSnap.statusLabel.toUpperCase()}
                  </strong>
                </span>
                <span className="tabular-nums text-sky-200">
                  {workerSnap.tickCount} ticks · {workerSnap.lastStepMs.toFixed(1)}ms step
                </span>
              </div>
            </section>

            {/* Expandable Monospace System Telemetry Log */}
            <section className="obsidian-hud-card rounded-xl overflow-hidden">
              <button
                type="button"
                aria-expanded={logsExpanded}
                onClick={() => setLogsExpanded((prev) => !prev)}
                data-testid="observatory-runtime-log-toggle"
                className="w-full px-3.5 py-2.5 flex items-center justify-between font-sketch-mono text-[11px] font-semibold text-sky-200 hover:bg-sky-500/10 cursor-pointer"
              >
                <span>
                  SYSTEM TELEMETRY LOG{' '}
                  <span className="text-slate-400 tabular-nums">
                    ({cortex.onnx.runtimeLogs.length})
                  </span>
                </span>
                {logsExpanded ? (
                  <ChevronUp className="w-4 h-4 text-sky-300 shrink-0" />
                ) : (
                  <ChevronDown className="w-4 h-4 text-sky-300 shrink-0" />
                )}
              </button>

              {logsExpanded && (
                <div className="px-3.5 pb-3 space-y-2 border-t border-sky-400/15 pt-2.5">
                  <div className="flex items-center justify-end gap-1.5">
                    <button
                      type="button"
                      onClick={() => void handleCopyLogs()}
                      className="px-2.5 py-1 rounded border border-sky-400/30 bg-[#050812] font-sketch-mono text-[10px] font-semibold text-sky-200 hover:border-sky-400/60 flex items-center gap-1 cursor-pointer"
                    >
                      <Copy className="w-3 h-3" />
                      <span>{copiedLogs ? 'COPIED' : 'COPY'}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => onnxSenses.clearRuntimeLogs()}
                      className="px-2.5 py-1 rounded border border-sky-400/30 bg-[#050812] font-sketch-mono text-[10px] font-semibold text-slate-300 hover:border-rose-400/50 hover:text-rose-200 flex items-center gap-1 cursor-pointer"
                    >
                      <Trash2 className="w-3 h-3" />
                      <span>CLEAR</span>
                    </button>
                  </div>
                  <div className="max-h-[152px] overflow-y-auto obsidian-scroll rounded-lg bg-[#040710] border border-sky-400/18 p-2.5 font-sketch-mono text-[10px] space-y-1 text-slate-300">
                    {cortex.onnx.runtimeLogs.length > 0 ? (
                      cortex.onnx.runtimeLogs
                        .slice(-24)
                        .reverse()
                        .map((log, idx) => (
                          <div key={`${log.ts}-${idx}`} className="break-words leading-snug">
                            <span className="text-sky-400/65">
                              [{new Date(log.ts).toLocaleTimeString([], { hour12: false })}]
                            </span>{' '}
                            {log.message}
                          </div>
                        ))
                    ) : (
                      <div className="text-slate-500">NO TELEMETRY EVENTS RECORDED YET.</div>
                    )}
                  </div>
                </div>
              )}
            </section>
          </div>
        )}
      </div>
    </div>
  );
}

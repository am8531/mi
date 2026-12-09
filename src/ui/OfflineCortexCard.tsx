import { useState } from 'react';
import {
  Cpu,
  Download,
  Ear,
  Eye,
  Grid3X3,
  PenTool,
  RefreshCw,
  Trash2,
} from 'lucide-react';
import { useBrainSnapshot } from '../brain/miBrainRuntime';
import { miCortexRuntime, useCortexSnapshot } from '../brain/miCortexRuntime';
import { EARS_INTENT_LABELS } from '../brain/miEarsBrain';
import { EXPERT_META } from '../brain/miNeuralBrain';
import { onnxSenses, type OnnxSenseState } from '../brain/onnxSenses';
import { useWorldStore, worldStore } from '../store/worldStore';

function formatSenseBadge(sense: OnnxSenseState): {
  text: string;
  tone: string;
} {
  if (sense.status === 'ready') {
    const dev = sense.device === 'webgpu' ? 'WebGPU' : 'WASM';
    const ms = sense.lastLatencyMs > 0 ? ` · ${sense.lastLatencyMs}ms` : '';
    return {
      text: `Cached Offline · ${dev}${ms}`,
      tone: 'bg-[#e8f4ec] text-[#265c3e] border-[#265c3e]/30',
    };
  }
  if (sense.status === 'downloading') {
    return {
      text: `Downloading ${sense.progress}%`,
      tone: 'bg-[#eef1fa] text-[#313466] border-[#313466]/30',
    };
  }
  if (sense.status === 'error') {
    return {
      text: 'Offline Fallback',
      tone: 'bg-[#faecea] text-[#8f3636] border-[#8f3636]/30',
    };
  }
  return {
    text: 'Not Downloaded',
    tone: 'bg-[#f4f2ec] text-[#5e5c66] border-[#242329]/20',
  };
}

/**
 * Offline ONNX Senses & 5-Brain Hybrid Cortex Dashboard inside Settings -> Mind -> Overview.
 */
export function OfflineCortexCard() {
  const moe = useBrainSnapshot();
  const cortex = useCortexSnapshot();
  const offlineFirstRouting = useWorldStore((s) => s.settings.offlineFirstRouting);
  const threshold = useWorldStore((s) => s.settings.earsEscalationThreshold);

  const [selectedSketch, setSelectedSketch] = useState<string>('star');
  const [busyDownload, setBusyDownload] = useState(false);
  const [showSlangList, setShowSlangList] = useState(false);

  const earsBadge = formatSenseBadge(cortex.onnx.ears);
  const eyesBadge = formatSenseBadge(cortex.onnx.eyes);

  const topExpertIdx = moe.expertWeights.reduce(
    (best, val, idx, arr) => (val > arr[best] ? idx : best),
    0,
  );
  const topExpert = EXPERT_META[topExpertIdx] ?? EXPERT_META[0];

  const handleDownloadAll = async () => {
    setBusyDownload(true);
    try {
      await onnxSenses.downloadAndCacheAll();
    } finally {
      setBusyDownload(false);
    }
  };

  const handleAskSketchNow = () => {
    worldStore.setActiveDrawer('none');
    void miCortexRuntime.triggerTestSketchNow(selectedSketch);
  };

  return (
    <div
      data-testid="offline-cortex-card"
      className="p-3 rounded-xl bg-[#f8f7f3] border border-[#242329]/20 space-y-3"
    >
      {/* Card Header */}
      <div className="flex items-start justify-between gap-2">
        <div className="flex items-start gap-2 min-w-0">
          <div className="w-6 h-6 rounded-md bg-[#242329] text-[#f8f7f3] flex items-center justify-center shrink-0 mt-0.5">
            <Cpu className="w-3.5 h-3.5" />
          </div>
          <div className="min-w-0">
            <div className="text-xs font-semibold text-[#242329]">
              Offline ONNX Senses &amp; Cortex
            </div>
            <div className="font-sketch-mono text-[10px] text-[#6c6a74] tabular-nums">
              5 local brains · {cortex.totalHybridParams.toLocaleString()} trainable Float32 params
            </div>
          </div>
        </div>
      </div>

      {/* ONNX Ears & Eyes Status Rows */}
      <div className="space-y-1.5">
        {(
          [
            {
              sense: cortex.onnx.ears,
              badge: earsBadge,
              icon: Ear,
              sub: 'MiniLM-L6-v2 (~23 MB)',
            },
            {
              sense: cortex.onnx.eyes,
              badge: eyesBadge,
              icon: Eye,
              sub: 'MobileNetV4 Small (~18 MB)',
            },
          ] as const
        ).map(({ sense, badge, icon: Icon, sub }) => (
          <div
            key={sense.id}
            data-testid={`onnx-status-${sense.id}`}
            className="p-2 rounded-lg bg-white border border-[#242329]/14 space-y-1"
          >
            <div className="flex flex-wrap items-center justify-between gap-1.5">
              <div className="flex items-center gap-1.5 min-w-0">
                <Icon className="w-3.5 h-3.5 text-[#313466] shrink-0" />
                <span className="text-[11px] font-medium text-[#242329]">
                  {sense.label}
                </span>
                <span className="font-sketch-mono text-[9px] text-[#6c6a74] truncate">
                  {sub}
                </span>
              </div>
              <span
                className={`px-1.5 py-0.5 rounded border font-sketch-mono text-[9px] font-medium shrink-0 ${badge.tone}`}
              >
                {badge.text}
              </span>
            </div>

            {sense.status === 'downloading' && (
              <div className="space-y-0.5">
                <div className="h-1.5 w-full rounded-full bg-[#e5e2da] overflow-hidden">
                  <div
                    className="h-full bg-[#313466] transition-all duration-200"
                    style={{ width: `${Math.max(4, sense.progress)}%` }}
                  />
                </div>
                {sense.activeFile && (
                  <div className="font-sketch-mono text-[9px] text-[#6c6a74] truncate">
                    {sense.activeFile}
                  </div>
                )}
              </div>
            )}

            {sense.error && (
              <p className="font-sketch-mono text-[9px] text-[#8f3636] break-words">
                {sense.error} (instant pure-TS fallback active)
              </p>
            )}
          </div>
        ))}
      </div>

      {/* Download / Clear ONNX Cache Controls */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
        <button
          type="button"
          data-testid="download-onnx-btn"
          disabled={
            busyDownload ||
            cortex.onnx.ears.status === 'downloading' ||
            cortex.onnx.eyes.status === 'downloading'
          }
          onClick={() => void handleDownloadAll()}
          className="py-1.5 px-2.5 rounded-lg bg-[#242329] text-[#f8f7f3] hover:bg-[#313466] disabled:opacity-45 text-[11px] font-sketch-mono flex items-center justify-center gap-1.5 cursor-pointer"
        >
          <Download className="w-3.5 h-3.5 shrink-0" />
          <span>Download &amp; Cache Offline Senses</span>
        </button>
        <button
          type="button"
          data-testid="clear-onnx-btn"
          onClick={() => void onnxSenses.clearCachedModels()}
          className="py-1.5 px-2.5 rounded-lg ink-btn text-[11px] font-sketch-mono flex items-center justify-center gap-1.5 cursor-pointer"
        >
          <Trash2 className="w-3.5 h-3.5 shrink-0" />
          <span>Clear Cached ONNX Models</span>
        </button>
      </div>

      {/* Offline-First Routing Toggle + Escalation Confidence Threshold */}
      <div className="p-2.5 rounded-lg bg-white border border-[#242329]/14 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="text-[11px] font-medium text-[#242329]">
              Offline-First Routing
            </div>
            <div className="font-sketch-mono text-[9px] text-[#6c6a74]">
              handle commands, sketches &amp; games locally; Gemini only for open chat
            </div>
          </div>
          <button
            type="button"
            role="switch"
            data-testid="toggle-offline-first-routing"
            aria-checked={offlineFirstRouting}
            onClick={() =>
              worldStore.updateSettings({
                offlineFirstRouting: !offlineFirstRouting,
              })
            }
            className={`px-2.5 py-1 rounded-md text-[10px] font-sketch-mono border border-[#242329] shrink-0 cursor-pointer ${
              offlineFirstRouting
                ? 'bg-[#2e6b4e] text-[#f8f7f3]'
                : 'bg-[#e5e2da] text-[#242329]'
            }`}
          >
            {offlineFirstRouting ? 'On' : 'Off'}
          </button>
        </div>

        <div className="space-y-0.5">
          <div className="flex items-center justify-between font-sketch-mono text-[10px]">
            <label htmlFor="ears-threshold-slider" className="text-[#43414c]">
              Escalation Confidence Threshold
            </label>
            <span className="tabular-nums font-medium text-[#242329]">
              {Math.round(threshold * 100)}%
            </span>
          </div>
          <input
            id="ears-threshold-slider"
            data-testid="ears-threshold-slider"
            type="range"
            min={0.3}
            max={0.9}
            step={0.02}
            value={threshold}
            onChange={(e) =>
              worldStore.updateSettings({
                earsEscalationThreshold: Number(e.target.value),
              })
            }
            className="w-full accent-[#313466]"
          />
        </div>
      </div>

      {/* Compact Live Summary Cards for All 5 Local Brains */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
        {/* 1. Embodied MoE */}
        <div
          data-testid="brain-card-moe"
          className="p-2 rounded-lg bg-white border border-[#242329]/14 space-y-0.5"
        >
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold text-[#242329]">
              1. Embodied MoE
            </span>
            <span className="font-sketch-mono text-[9px] text-[#6c6a74] tabular-nums">
              {(moe.paramCount / 1000).toFixed(1)}k w
            </span>
          </div>
          <div className="font-sketch-mono text-[10px] text-[#313466]">
            {topExpert.shortName} ({Math.round((moe.expertWeights[topExpertIdx] ?? 0) * 100)}%) ·{' '}
            {moe.dominantEmotion.replace('_', ' ')}
          </div>
        </div>

        {/* 2. Neural Ears */}
        <div
          data-testid="brain-card-ears"
          className="p-2 rounded-lg bg-white border border-[#242329]/14 space-y-1"
        >
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold text-[#242329]">
              2. Neural Ears
            </span>
            <span className="font-sketch-mono text-[9px] text-[#6c6a74] tabular-nums">
              {(cortex.earsParamCount / 1000).toFixed(1)}k w
            </span>
          </div>
          <div className="flex items-center justify-between font-sketch-mono text-[10px] text-[#43414c]">
            <span>{cortex.earsLearnedSlangCount} learned slang</span>
            {cortex.earsLearnedSlangCount > 0 && (
              <button
                type="button"
                onClick={() => setShowSlangList((v) => !v)}
                className="underline text-[#313466] cursor-pointer"
              >
                {showSlangList ? 'hide' : 'view'}
              </button>
            )}
          </div>
          {showSlangList && cortex.earsLearnedSlang.length > 0 && (
            <div className="pt-1 border-t border-[#242329]/10 space-y-1 max-h-24 overflow-y-auto">
              {cortex.earsLearnedSlang.map((p) => (
                <div
                  key={p.id}
                  className="flex items-center justify-between gap-1 font-sketch-mono text-[9px]"
                >
                  <span className="truncate text-[#242329]">
                    “{p.phrase}” → {EARS_INTENT_LABELS[p.intent]}
                  </span>
                  <button
                    type="button"
                    aria-label={`Delete slang ${p.phrase}`}
                    onClick={() => miCortexRuntime.removeLearnedSlang(p.id)}
                    className="text-[#8f3636] hover:underline shrink-0 cursor-pointer"
                  >
                    ×
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* 3. Neural Eyes + User-Taught Doodles Gallery */}
        <div
          data-testid="brain-card-vision"
          className="p-2 rounded-lg bg-white border border-[#242329]/14 space-y-1.5 sm:col-span-2"
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              <span className="text-[11px] font-semibold text-[#242329]">
                3. Neural Eyes
              </span>
              <span className="font-sketch-mono text-[9px] text-[#6c6a74]">
                {cortex.visionConceptCount} concepts · {cortex.visionTaughtDoodles.length} user-taught
              </span>
            </div>
            <button
              type="button"
              onClick={() => miCortexRuntime.retrainVisionFromPrototypes()}
              className="px-1.5 py-0.5 rounded bg-[#f5f3ed] border border-[#242329]/20 font-sketch-mono text-[9px] text-[#242329] hover:bg-[#e5e2da] inline-flex items-center gap-1 cursor-pointer"
            >
              <RefreshCw className="w-2.5 h-2.5" />
              <span>Retrain</span>
            </button>
          </div>

          {cortex.visionTaughtDoodles.length === 0 ? (
            <div className="font-sketch-mono text-[9px] text-[#6c6a74]">
              draw anything &amp; pause 2.5s — Mi guesses offline, or click Teach Mi to add new doodles here!
            </div>
          ) : (
            <div className="flex flex-wrap gap-1.5">
              {cortex.visionTaughtDoodles.map((d) => (
                <div
                  key={d.id}
                  className="flex items-center gap-1.5 px-1.5 py-1 rounded-md bg-[#f8f7f3] border border-[#242329]/18"
                >
                  {d.thumbnailDataUrl && (
                    <img
                      src={d.thumbnailDataUrl}
                      alt={d.label}
                      className="w-6 h-6 rounded border border-[#242329]/20 object-contain bg-white"
                    />
                  )}
                  <span className="font-sketch-mono text-[10px] text-[#242329]">
                    {d.label}
                  </span>
                  <button
                    type="button"
                    aria-label={`Delete taught doodle ${d.label}`}
                    onClick={() => miCortexRuntime.deleteTaughtDoodle(d.id)}
                    className="text-[#8f3636] hover:bg-[#faecea] rounded px-1 font-sketch-mono text-[10px] cursor-pointer"
                  >
                    ×
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* 4. Sketch Hand */}
        <div
          data-testid="brain-card-sketch"
          className="sm:col-span-2 p-2 rounded-lg bg-white border border-[#242329]/14 space-y-1.5"
        >
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-semibold text-[#242329] flex items-center gap-1">
              <PenTool className="w-3 h-3 text-[#313466]" />
              <span>4. Sketch Hand</span>
            </span>
            <span className="font-sketch-mono text-[9px] text-[#6c6a74] tabular-nums whitespace-nowrap">
              {(cortex.sketchParamCount / 1000).toFixed(1)}k w
            </span>
          </div>
          <div className="flex items-center gap-1.5">
            <select
              aria-label="Choose doodle concept for Mi to sketch"
              data-testid="sketch-concept-select"
              value={selectedSketch}
              onChange={(e) => setSelectedSketch(e.target.value)}
              className="flex-1 min-w-0 px-2 py-1 rounded bg-[#f8f7f3] border border-[#242329]/25 font-sketch-mono text-[10px] text-[#242329]"
            >
              {cortex.sketchConcepts.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
            <button
              type="button"
              data-testid="ask-mi-sketch-now-btn"
              onClick={handleAskSketchNow}
              className="px-2.5 py-1 rounded bg-[#313466] text-[#f8f7f3] hover:bg-[#242329] font-sketch-mono text-[10px] whitespace-nowrap cursor-pointer shrink-0"
            >
              Ask Mi to Sketch Now
            </button>
          </div>
        </div>

        {/* 5. Game Brain (Tic-Tac-Toe W/L/D + Live 3x3 Neural Policy Heatmap) */}
        <div
          data-testid="brain-card-game"
          className="sm:col-span-2 p-2 rounded-lg bg-white border border-[#242329]/14 space-y-1.5"
        >
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-semibold text-[#242329] flex items-center gap-1">
              <Grid3X3 className="w-3 h-3 text-[#313466]" />
              <span>5. Game Brain</span>
            </span>
            <span className="font-sketch-mono text-[9px] text-[#6c6a74] tabular-nums whitespace-nowrap">
              W {cortex.gameStats.wins} · L {cortex.gameStats.losses} · D {cortex.gameStats.draws}
            </span>
          </div>

          <div className="flex items-center gap-2.5">
            {/* Live 3x3 Neural Policy Heatmap */}
            <div
              data-testid="game-policy-heatmap-3x3"
              aria-label="Live 3x3 Tic-Tac-Toe neural policy heatmap"
              className="grid grid-cols-3 gap-0.5 p-1 rounded bg-[#f5f3ed] border border-[#242329]/20 shrink-0"
            >
              {cortex.gamePolicyHeatmap.map((p, idx) => {
                const alpha = Math.max(0.08, Math.min(1, p * 2.4));
                return (
                  <div
                    key={idx}
                    title={`Cell ${idx + 1}: ${Math.round(p * 100)}%`}
                    className="w-6 h-5 rounded-[3px] flex items-center justify-center font-sketch-mono text-[8px] tabular-nums border border-[#242329]/15"
                    style={{
                      backgroundColor: `rgba(49, 52, 102, ${alpha.toFixed(2)})`,
                      color: alpha > 0.48 ? '#ffffff' : '#242329',
                    }}
                  >
                    {Math.round(p * 100)}
                  </div>
                );
              })}
            </div>

            <div className="min-w-0 font-sketch-mono text-[9px] text-[#43414c] space-y-0.5">
              <div>{(cortex.gameParamCount / 1000).toFixed(1)}k policy+value w</div>
              <div>
                fair-play: {Math.round(cortex.gameStats.ruleAbidingScore * 100)}%
              </div>
              <div>{cortex.gameStats.learningUpdates} TD updates</div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

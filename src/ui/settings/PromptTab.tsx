import { useMemo, useRef, useState, type ChangeEvent } from 'react';
import {
  BookmarkPlus,
  ChevronDown,
  ChevronUp,
  Copy,
  Dice5,
  Eye,
  RotateCcw,
  Trash2,
  Upload,
} from 'lucide-react';
import {
  BUILT_IN_PROMPT_PRESETS,
  miPromptConfig,
  useMiPromptConfig,
  type MiPromptOutputMode,
} from '../../brain/miPromptConfig';
import { buildLiteRtChatPrompts } from '../../brain/miLiteRtLlmBridge';
import { buildSensoryWorldPacket } from '../../brain/miSensoryContext';
import { estimateTokenCount } from '../../brain/voicePromptAndParser';
import {
  CategoryHeader,
  SectionCard,
  TuneSegmented,
  TuneSlider,
  TuneToggle,
} from './ControlPrimitives';

const OUTPUT_MODE_OPTIONS: ReadonlyArray<{ value: MiPromptOutputMode; label: string }> = [
  { value: 'directives_3line', label: '3-Line Directives' },
  { value: 'freeform', label: 'Freeform' },
];

export function PromptTab() {
  const cfg = useMiPromptConfig();
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [showSaveAs, setShowSaveAs] = useState(false);
  const [newPresetName, setNewPresetName] = useState('');
  const [showImportBox, setShowImportBox] = useState(false);
  const [importDraft, setImportDraft] = useState('');
  const [previewOpen, setPreviewOpen] = useState(false);
  const [lastFixedSeed, setLastFixedSeed] = useState(42);
  const importFileRef = useRef<HTMLInputElement>(null);

  const allPresets = useMemo(
    () => [...BUILT_IN_PROMPT_PRESETS, ...cfg.customPresets],
    [cfg.customPresets],
  );

  const activePreset = useMemo(
    () => allPresets.find((p) => p.id === cfg.activePresetId) ?? null,
    [allPresets, cfg.activePresetId],
  );

  const livePreview = useMemo(() => {
    const sampleUserMsg = 'how are you feeling?';
    const sampleSensory = buildSensoryWorldPacket({
      skyPhase: 'bright daylight',
      miActivity: 'standing_idle',
      nearbyPropsWithin5m: ['wooden easel', 'bench'],
      avatar: {
        present: true,
        distanceM: 2.1,
        posture: 'standing',
        recentGesture: null,
      },
      recalledMemories: ['you sketched a tiny sleeping cat on the easel'],
      recentSensoryEvents: [],
      drives: { energy: 0.65, warmth: 0.72, playfulness: 0.45, loneliness: 0.2 },
      userMessage: sampleUserMsg,
      includeSky: cfg.context.includeSky,
      includeActivity: cfg.context.includeActivity,
      includeNearbyProps: cfg.context.includeNearbyProps,
      includeMood: cfg.context.includeMood,
      includeMemories: cfg.context.includeMemories,
    });

    const built = buildLiteRtChatPrompts(
      {
        mode: 'chat',
        sensoryPacket: sampleSensory.text,
        verifiedFact: '',
        recentExchanges: [
          { user: 'hey mi', assistant: 'oh. hi.' },
          { user: 'nice day out', assistant: 'yeah, quiet out here.' },
        ],
        userMessage: sampleUserMsg,
      },
      cfg,
    );

    const sysTokens = estimateTokenCount(built.systemPrompt);
    const usrTokens = estimateTokenCount(built.userPrompt);
    return {
      systemPrompt: built.systemPrompt,
      userPrompt: built.userPrompt,
      sysTokens,
      usrTokens,
      totalTokens: sysTokens + usrTokens,
    };
  }, [cfg]);

  const handleLoadPreset = (presetId: string) => {
    if (miPromptConfig.loadPreset(presetId)) {
      const matched = allPresets.find((p) => p.id === presetId);
      setStatusMsg(`Loaded preset: ${matched?.name ?? presetId}`);
    }
  };

  const handleSavePreset = () => {
    const trimmed = newPresetName.trim();
    if (!trimmed) {
      setStatusMsg('Enter a preset name first.');
      return;
    }
    const created = miPromptConfig.saveCustomPreset(trimmed);
    setNewPresetName('');
    setShowSaveAs(false);
    setStatusMsg(`Saved custom preset "${created.name}".`);
  };

  const handleDeletePreset = (id: string, name: string) => {
    if (miPromptConfig.deleteCustomPreset(id)) {
      setStatusMsg(`Deleted preset "${name}".`);
    }
  };

  const handleCopyJson = async () => {
    const json = miPromptConfig.exportConfigJson();
    try {
      if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(json);
        setStatusMsg('Copied prompt config JSON to clipboard.');
        return;
      }
    } catch {
      // Fallback below
    }
    setImportDraft(json);
    setShowImportBox(true);
    setStatusMsg('Clipboard unavailable — JSON placed in box below to copy.');
  };

  const handleImportPaste = () => {
    const res = miPromptConfig.importConfigJson(importDraft);
    if (res.ok) {
      setShowImportBox(false);
      setImportDraft('');
      setStatusMsg('Imported prompt & sampling config JSON.');
    } else {
      setStatusMsg(res.error);
    }
  };

  const handleImportFile = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const res = miPromptConfig.importConfigJson(String(reader.result || ''));
      setStatusMsg(res.ok ? 'Imported prompt config from JSON file.' : res.error);
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const handleReset = () => {
    miPromptConfig.resetToDefault();
    setStatusMsg('Restored Quiet Yumi default prompt & sampling settings.');
  };

  const isRandomSeed = cfg.sampling.seed < 0;

  return (
    <div className="space-y-3" data-testid="settings-prompt-tab">
      <CategoryHeader
        title="Prompt & Sampler"
        subtitle="Live-edit Mi's character card, examples, context blocks & decoding params on device"
        onReset={handleReset}
        resetTestId="prompt-reset-header-btn"
      />

      {statusMsg && (
        <div
          data-testid="prompt-status-banner"
          className="font-sketch-mono text-[10.5px] text-[#27315A] bg-white px-2.5 py-1.5 rounded-lg border border-[#242329]/18"
        >
          {statusMsg}
        </div>
      )}

      {/* 1. Presets Bar */}
      <SectionCard
        title="Presets"
        subtitle={activePreset?.description ?? 'Switch persona cards or save your current tuning'}
        testId="prompt-presets-card"
      >
        <div className="flex flex-wrap gap-1.5" role="group" aria-label="Prompt Presets">
          {allPresets.map((preset) => {
            const active = cfg.activePresetId === preset.id;
            return (
              <div key={preset.id} className="inline-flex items-center">
                <button
                  type="button"
                  data-testid={`prompt-preset-${preset.id}`}
                  aria-pressed={active}
                  onClick={() => handleLoadPreset(preset.id)}
                  className={`px-2.5 py-1.5 text-[10.5px] font-sketch-mono border cursor-pointer transition-colors ${
                    preset.builtIn ? 'rounded-lg' : 'rounded-l-lg border-r-0'
                  } ${
                    active
                      ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                      : 'bg-[#FAF8F3] text-[#242329] border-[#242329]/20 hover:bg-[#e5e2da]'
                  }`}
                >
                  {preset.name}
                </button>
                {!preset.builtIn && (
                  <button
                    type="button"
                    aria-label={`Delete preset ${preset.name}`}
                    data-testid={`prompt-preset-delete-${preset.id}`}
                    onClick={() => handleDeletePreset(preset.id, preset.name)}
                    className="px-1.5 py-1.5 rounded-r-lg border border-[#242329]/20 bg-[#FAF8F3] hover:bg-[#fef2f2] text-[#962f26] cursor-pointer"
                  >
                    <Trash2 className="w-3 h-3" />
                  </button>
                )}
              </div>
            );
          })}
        </div>

        <div className="grid grid-cols-2 gap-1.5 pt-0.5">
          <button
            type="button"
            data-testid="prompt-save-as-btn"
            onClick={() => {
              setShowSaveAs((v) => !v);
              setShowImportBox(false);
            }}
            className="py-1.5 px-2 rounded-lg bg-[#FAF8F3] border border-[#242329]/20 hover:bg-[#e5e2da] font-sketch-mono text-[10.5px] text-[#242329] flex items-center justify-center gap-1 cursor-pointer"
          >
            <BookmarkPlus className="w-3 h-3" />
            <span>Save As...</span>
          </button>
          <button
            type="button"
            data-testid="prompt-reset-btn"
            onClick={handleReset}
            className="py-1.5 px-2 rounded-lg bg-[#FAF8F3] border border-[#242329]/20 hover:bg-[#e5e2da] font-sketch-mono text-[10.5px] text-[#242329] flex items-center justify-center gap-1 cursor-pointer"
          >
            <RotateCcw className="w-3 h-3" />
            <span>Reset</span>
          </button>
          <button
            type="button"
            data-testid="prompt-copy-json-btn"
            onClick={() => void handleCopyJson()}
            className="py-1.5 px-2 rounded-lg bg-[#FAF8F3] border border-[#242329]/20 hover:bg-[#e5e2da] font-sketch-mono text-[10.5px] text-[#242329] flex items-center justify-center gap-1 cursor-pointer"
          >
            <Copy className="w-3 h-3" />
            <span>Copy JSON</span>
          </button>
          <button
            type="button"
            data-testid="prompt-import-json-btn"
            onClick={() => {
              setShowImportBox((v) => !v);
              setShowSaveAs(false);
            }}
            className="py-1.5 px-2 rounded-lg bg-[#FAF8F3] border border-[#242329]/20 hover:bg-[#e5e2da] font-sketch-mono text-[10.5px] text-[#242329] flex items-center justify-center gap-1 cursor-pointer"
          >
            <Upload className="w-3 h-3" />
            <span>Import JSON</span>
          </button>
        </div>

        {showSaveAs && (
          <div
            data-testid="prompt-save-as-box"
            className="p-2.5 rounded-lg bg-[#FAF8F3] border border-[#242329]/18 space-y-2"
          >
            <label
              htmlFor="prompt-new-preset-name"
              className="block font-sketch-mono text-[10.5px] text-[#4a4854]"
            >
              Preset Name
            </label>
            <div className="flex items-center gap-1.5">
              <input
                id="prompt-new-preset-name"
                data-testid="prompt-new-preset-input"
                type="text"
                value={newPresetName}
                onChange={(e) => setNewPresetName(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') handleSavePreset();
                }}
                placeholder="e.g. Dry Humor Mi"
                className="flex-1 px-2 py-1.5 rounded-lg bg-white border border-[#242329]/25 font-sketch-mono text-[11px] text-[#242329]"
              />
              <button
                type="button"
                data-testid="prompt-save-as-confirm"
                onClick={handleSavePreset}
                className="px-2.5 py-1.5 rounded-lg bg-[#27315A] text-[#FAF8F3] font-sketch-mono text-[10.5px] cursor-pointer"
              >
                Save
              </button>
            </div>
          </div>
        )}

        {showImportBox && (
          <div
            data-testid="prompt-import-box"
            className="p-2.5 rounded-lg bg-[#FAF8F3] border border-[#242329]/18 space-y-2"
          >
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor="prompt-import-textarea"
                className="font-sketch-mono text-[10.5px] text-[#4a4854]"
              >
                Paste Prompt Config JSON
              </label>
              <button
                type="button"
                onClick={() => importFileRef.current?.click()}
                className="font-sketch-mono text-[10px] text-[#27315A] underline cursor-pointer"
              >
                Load .json file
              </button>
              <input
                ref={importFileRef}
                type="file"
                accept="application/json"
                className="hidden"
                onChange={handleImportFile}
              />
            </div>
            <textarea
              id="prompt-import-textarea"
              data-testid="prompt-import-textarea"
              rows={4}
              value={importDraft}
              onChange={(e) => setImportDraft(e.target.value)}
              placeholder='{"sampling": {...}, "prompts": {...}}'
              className="w-full p-2 rounded-lg bg-white border border-[#242329]/25 font-sketch-mono text-[10.5px] text-[#242329] resize-y"
            />
            <div className="flex items-center justify-end gap-1.5">
              <button
                type="button"
                onClick={() => setShowImportBox(false)}
                className="px-2.5 py-1 rounded-lg bg-white border border-[#242329]/20 font-sketch-mono text-[10.5px] cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="button"
                data-testid="prompt-import-apply-btn"
                onClick={handleImportPaste}
                className="px-2.5 py-1 rounded-lg bg-[#27315A] text-[#FAF8F3] font-sketch-mono text-[10.5px] cursor-pointer"
              >
                Apply JSON
              </button>
            </div>
          </div>
        )}
      </SectionCard>

      {/* 2. Sampling Sliders */}
      <SectionCard
        title="Sampling Parameters"
        subtitle="Decoding controls forwarded live to Slot 1 on every turn"
        testId="prompt-sampling-card"
      >
        <TuneSlider
          id="prompt-temp"
          testId="prompt-temp-slider"
          label="Temperature"
          value={cfg.sampling.temperature}
          valueText={cfg.sampling.temperature.toFixed(2)}
          min={0}
          max={2}
          step={0.05}
          onChange={(temperature) => miPromptConfig.updateSampling({ temperature })}
        />
        <TuneSlider
          id="prompt-top-p"
          testId="prompt-top-p-slider"
          label="Top-P"
          value={cfg.sampling.topP}
          valueText={cfg.sampling.topP.toFixed(2)}
          min={0.05}
          max={1}
          step={0.01}
          onChange={(topP) => miPromptConfig.updateSampling({ topP })}
        />
        <TuneSlider
          id="prompt-top-k"
          testId="prompt-top-k-slider"
          label="Top-K"
          value={cfg.sampling.topK}
          valueText={String(cfg.sampling.topK)}
          min={1}
          max={128}
          step={1}
          onChange={(topK) => miPromptConfig.updateSampling({ topK })}
        />
        <TuneSlider
          id="prompt-min-p"
          testId="prompt-min-p-slider"
          label="Min-P"
          value={cfg.sampling.minP}
          valueText={cfg.sampling.minP.toFixed(2)}
          min={0}
          max={0.5}
          step={0.01}
          onChange={(minP) => miPromptConfig.updateSampling({ minP })}
        />
        <TuneSlider
          id="prompt-repeat-penalty"
          testId="prompt-repeat-penalty-slider"
          label="Repeat Penalty"
          value={cfg.sampling.repeatPenalty}
          valueText={cfg.sampling.repeatPenalty.toFixed(2)}
          min={1}
          max={1.5}
          step={0.01}
          onChange={(repeatPenalty) => miPromptConfig.updateSampling({ repeatPenalty })}
        />
        <TuneSlider
          id="prompt-max-tokens"
          testId="prompt-max-tokens-slider"
          label="Max Tokens"
          value={cfg.sampling.maxTokens}
          valueText={`${cfg.sampling.maxTokens} tok`}
          min={32}
          max={320}
          step={4}
          onChange={(maxTokens) => miPromptConfig.updateSampling({ maxTokens })}
        />

        {/* Seed Row */}
        <div className="space-y-1 pt-0.5">
          <div className="flex items-center justify-between gap-2">
            <label
              htmlFor="prompt-seed-input"
              className="font-sketch-mono text-[11px] text-[#4a4854]"
            >
              Seed
            </label>
            <span className="font-sketch-mono text-[10px] text-[#6c6a74]">
              {isRandomSeed ? 'Random every turn' : `Fixed #${cfg.sampling.seed}`}
            </span>
          </div>
          <div className="flex items-center gap-1.5">
            <input
              id="prompt-seed-input"
              data-testid="prompt-seed-input"
              type="number"
              min={-1}
              step={1}
              value={cfg.sampling.seed}
              onChange={(e) => {
                const parsed = Number(e.target.value);
                if (Number.isFinite(parsed)) {
                  const clean = Math.trunc(parsed);
                  if (clean >= 0) setLastFixedSeed(clean);
                  miPromptConfig.updateSampling({ seed: clean < 0 ? -1 : clean });
                }
              }}
              className="w-28 px-2 py-1 rounded-lg bg-[#FAF8F3] border border-[#242329]/22 font-sketch-mono text-[11px] tabular-nums text-[#242329]"
            />
            <button
              type="button"
              data-testid="prompt-seed-random-toggle"
              aria-pressed={isRandomSeed}
              onClick={() => {
                if (isRandomSeed) {
                  miPromptConfig.updateSampling({ seed: lastFixedSeed });
                } else {
                  setLastFixedSeed(cfg.sampling.seed >= 0 ? cfg.sampling.seed : 42);
                  miPromptConfig.updateSampling({ seed: -1 });
                }
              }}
              className={`flex-1 py-1 px-2 rounded-lg text-[10.5px] font-sketch-mono border flex items-center justify-center gap-1 cursor-pointer transition-colors ${
                isRandomSeed
                  ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                  : 'bg-[#FAF8F3] text-[#242329] border-[#242329]/22 hover:bg-[#e5e2da]'
              }`}
            >
              <Dice5 className="w-3 h-3" />
              <span>Random (-1)</span>
            </button>
          </div>
        </div>

        <p className="font-sketch-mono text-[9.5px] text-[#6c6a74] leading-relaxed pt-1 border-t border-[#242329]/10">
          llama.cpp: all sliders · LiteRT-LM GPU/CPU: Temp / Top-P / Top-K / Seed · SM8750 NPU:
          greedy decoding ignores sampler sliders.
        </p>
      </SectionCard>

      {/* 3. Prompt Manager */}
      <SectionCard
        title="Prompt Manager"
        subtitle="Character card, few-shot examples & post-history Author's Note"
        testId="prompt-manager-card"
      >
        <TuneSegmented<MiPromptOutputMode>
          label="Output Mode"
          subtitle={
            cfg.prompts.outputMode === 'directives_3line'
              ? 'Auto-appends EXPR / ACTION / SAY format contract for body actions'
              : 'Plain natural conversation without 3-line directive tags'
          }
          value={cfg.prompts.outputMode}
          options={OUTPUT_MODE_OPTIONS}
          onChange={(outputMode) => miPromptConfig.updatePrompts({ outputMode })}
          testIdPrefix="prompt-output-mode"
        />

        <div className="space-y-1">
          <label
            htmlFor="prompt-system-textarea"
            className="block text-xs font-medium text-[#242329]"
          >
            System Prompt (Persona)
          </label>
          <textarea
            id="prompt-system-textarea"
            data-testid="prompt-system-textarea"
            rows={6}
            value={cfg.prompts.systemPrompt}
            onChange={(e) => miPromptConfig.updatePrompts({ systemPrompt: e.target.value })}
            className="w-full p-2 rounded-lg bg-[#FAF8F3] border border-[#242329]/22 font-sketch-mono text-[10.5px] leading-relaxed text-[#242329] resize-y"
          />
        </div>

        <div className="space-y-1">
          <label
            htmlFor="prompt-examples-textarea"
            className="block text-xs font-medium text-[#242329]"
          >
            Example Dialogue
          </label>
          <textarea
            id="prompt-examples-textarea"
            data-testid="prompt-examples-textarea"
            rows={5}
            value={cfg.prompts.exampleDialogue}
            onChange={(e) => miPromptConfig.updatePrompts({ exampleDialogue: e.target.value })}
            placeholder="Optional few-shot User / EXPR / ACTION / SAY examples..."
            className="w-full p-2 rounded-lg bg-[#FAF8F3] border border-[#242329]/22 font-sketch-mono text-[10.5px] leading-relaxed text-[#242329] resize-y"
          />
        </div>

        <div className="space-y-1">
          <label
            htmlFor="prompt-authors-note-textarea"
            className="block text-xs font-medium text-[#242329]"
          >
            Author&apos;s Note (Post-History Nudge)
          </label>
          <p className="font-sketch-mono text-[9.5px] text-[#6c6a74]">
            Injected as [NOTE] right before the final User: line when non-empty.
          </p>
          <textarea
            id="prompt-authors-note-textarea"
            data-testid="prompt-authors-note-textarea"
            rows={2}
            value={cfg.prompts.authorsNote}
            onChange={(e) => miPromptConfig.updatePrompts({ authorsNote: e.target.value })}
            placeholder="e.g. reply concisely in dry lowercase; stay grounded."
            className="w-full p-2 rounded-lg bg-[#FAF8F3] border border-[#242329]/22 font-sketch-mono text-[10.5px] leading-relaxed text-[#242329] resize-y"
          />
        </div>
      </SectionCard>

      {/* 4. Live Context Toggles */}
      <SectionCard
        title="Live Context Injection"
        subtitle="Control what enters [LIVE SCENE] and rolling chat history"
        testId="prompt-context-card"
      >
        <TuneSlider
          id="prompt-history-turns"
          testId="prompt-history-turns-slider"
          label="History Turns"
          value={cfg.context.historyTurns}
          valueText={`${cfg.context.historyTurns} turns`}
          min={0}
          max={12}
          step={1}
          onChange={(historyTurns) => miPromptConfig.updateContext({ historyTurns })}
        />
        <TuneToggle
          label="Sky / Weather"
          subtitle="Always include Sky line (still included if user asks about sky/weather)"
          checked={cfg.context.includeSky}
          onToggle={() => miPromptConfig.updateContext({ includeSky: !cfg.context.includeSky })}
          testId="prompt-toggle-sky"
        />
        <TuneToggle
          label="Current Activity"
          subtitle="Include Mi's physical activity & live last-action status"
          checked={cfg.context.includeActivity}
          onToggle={() =>
            miPromptConfig.updateContext({ includeActivity: !cfg.context.includeActivity })
          }
          testId="prompt-toggle-activity"
        />
        <TuneToggle
          label="Nearby Props"
          subtitle="Include closest meadow prop within 5m"
          checked={cfg.context.includeNearbyProps}
          onToggle={() =>
            miPromptConfig.updateContext({ includeNearbyProps: !cfg.context.includeNearbyProps })
          }
          testId="prompt-toggle-props"
        />
        <TuneToggle
          label="Mood"
          subtitle="Include plain-English homeostatic mood words"
          checked={cfg.context.includeMood}
          onToggle={() => miPromptConfig.updateContext({ includeMood: !cfg.context.includeMood })}
          testId="prompt-toggle-mood"
        />
        <TuneToggle
          label="Slot 2 Memories"
          subtitle="Include recalled episodic memories & visual impressions"
          checked={cfg.context.includeMemories}
          onToggle={() =>
            miPromptConfig.updateContext({ includeMemories: !cfg.context.includeMemories })
          }
          testId="prompt-toggle-memories"
        />
        <TuneToggle
          label="Action Guard"
          subtitle="Downgrade stray sit_together & upgrade draw promises"
          checked={cfg.context.actionGuardEnabled}
          onToggle={() =>
            miPromptConfig.updateContext({ actionGuardEnabled: !cfg.context.actionGuardEnabled })
          }
          testId="prompt-toggle-action-guard"
        />
      </SectionCard>

      {/* 5. Collapsible Live Prompt Preview */}
      <SectionCard testId="prompt-preview-card">
        <button
          type="button"
          data-testid="prompt-preview-toggle"
          aria-expanded={previewOpen}
          onClick={() => setPreviewOpen((v) => !v)}
          className="w-full flex items-center justify-between gap-2 text-left cursor-pointer"
        >
          <div className="flex items-center gap-1.5 min-w-0">
            <Eye className="w-3.5 h-3.5 text-[#27315A] shrink-0" />
            <span className="text-xs font-semibold text-[#242329]">Live Prompt Preview</span>
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <span
              data-testid="prompt-preview-token-count"
              className="font-sketch-mono text-[10px] text-[#27315A] tabular-nums"
            >
              ~{livePreview.totalTokens} tok
            </span>
            {previewOpen ? (
              <ChevronUp className="w-4 h-4 text-[#6c6a74]" />
            ) : (
              <ChevronDown className="w-4 h-4 text-[#6c6a74]" />
            )}
          </div>
        </button>

        {previewOpen && (
          <div className="space-y-2.5 pt-1" data-testid="prompt-preview-body">
            <div className="space-y-1">
              <div className="flex items-center justify-between font-sketch-mono text-[10px] text-[#6c6a74]">
                <span>SYSTEM PROMPT</span>
                <span className="tabular-nums">~{livePreview.sysTokens} tok</span>
              </div>
              <pre
                data-testid="prompt-preview-system"
                className="p-2 rounded-lg bg-[#FAF8F3] border border-[#242329]/16 font-sketch-mono text-[10px] text-[#242329] whitespace-pre-wrap break-words max-h-48 overflow-y-auto"
              >
                {livePreview.systemPrompt}
              </pre>
            </div>
            <div className="space-y-1">
              <div className="flex items-center justify-between font-sketch-mono text-[10px] text-[#6c6a74]">
                <span>SAMPLE USER PROMPT</span>
                <span className="tabular-nums">~{livePreview.usrTokens} tok</span>
              </div>
              <pre
                data-testid="prompt-preview-user"
                className="p-2 rounded-lg bg-[#FAF8F3] border border-[#242329]/16 font-sketch-mono text-[10px] text-[#242329] whitespace-pre-wrap break-words max-h-48 overflow-y-auto"
              >
                {livePreview.userPrompt}
              </pre>
            </div>
          </div>
        )}
      </SectionCard>
    </div>
  );
}

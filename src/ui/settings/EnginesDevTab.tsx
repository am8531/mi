import { useEffect, useRef, useState, type ChangeEvent } from 'react';
import {
  ArrowRight,
  Brain,
  Check,
  ChevronDown,
  ChevronUp,
  Download,
  FlaskConical,
  FolderOpen,
  RotateCcw,
  Upload,
} from 'lucide-react';
import { worldStore, useWorldStore } from '../../store/worldStore';
import {
  AI_STUDIO_MODEL_OPTIONS,
  sanitizeAiStudioModelSlug,
} from '../../utils/saveValidation';
import {
  fetchProviderStatus,
  type ServerProviderStatus,
} from '../../ai/geminiClient';
import { miFirstPersonVision } from '../../brain/miFirstPersonVision';
import { MiMindInspector } from '../MiMindInspector';
import { OfflineCortexCard } from '../OfflineCortexCard';
import { PWAInstallSection } from '../PWAInstallSection';
import { SettingsFilesTab } from '../SettingsFilesTab';
import type { ThinkingLevelOption } from '../../types';
import { CategoryHeader, SectionCard, TuneToggle } from './ControlPrimitives';

export function EnginesDevTab() {
  const settings = useWorldStore((s) => s.settings);

  const [serverStatus, setServerStatus] = useState<ServerProviderStatus | null>(
    null,
  );
  const [customSlugDraft, setCustomSlugDraft] = useState(
    settings.customAiStudioModel,
  );
  const [filesOpen, setFilesOpen] = useState(false);
  const [devLabOpen, setDevLabOpen] = useState(false);
  const [importFeedback, setImportFeedback] = useState<string | null>(null);
  const [confirmResetWorld, setConfirmResetWorld] = useState(false);

  const filesSectionRef = useRef<HTMLDivElement>(null);
  const saveFileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    setCustomSlugDraft(settings.customAiStudioModel);
  }, [settings.customAiStudioModel]);

  useEffect(() => {
    let mounted = true;
    fetchProviderStatus().then((st) => {
      if (mounted) setServerStatus(st);
    });
    return () => {
      mounted = false;
    };
  }, []);

  const customSlugInvalid =
    customSlugDraft.trim().length > 0 &&
    sanitizeAiStudioModelSlug(customSlugDraft) === '';

  const handleOpenFiles = () => {
    setFilesOpen(true);
    requestAnimationFrame(() => {
      filesSectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  };

  const handleExportSave = () => {
    const json = worldStore.exportSaveJson();
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `atelier-mi-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportSave = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const result = worldStore.importSaveJson(String(reader.result || ''));
      setImportFeedback(result.ok ? 'Atelier save restored.' : result.error);
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  return (
    <div className="space-y-3.5">
      <CategoryHeader
        title="Engines & Developer Lab"
        subtitle="Slot 1 & Slot 2 local runtimes, model files, Cloud Gemini & Mind Lab"
      />

      {/* 1. Open Live Brain Observatory CTA */}
      <button
        type="button"
        data-testid="open-observatory-from-settings-btn"
        onClick={() => {
          worldStore.setActiveDrawer('none');
          miFirstPersonVision.setActiveTab('live');
          miFirstPersonVision.setInspectorOpen(true);
        }}
        className="w-full px-4 py-3 rounded-xl bg-[#27315A] text-[#FAF8F3] hover:bg-[#1f274a] transition-colors flex items-center justify-between gap-3 shadow-sm cursor-pointer"
      >
        <div className="flex items-center gap-2.5 min-w-0 text-left">
          <div className="w-8 h-8 rounded-full bg-white/12 flex items-center justify-center shrink-0">
            <Brain className="w-4 h-4 text-[#FAF8F3]" />
          </div>
          <div className="min-w-0">
            <div className="text-xs font-semibold tracking-wide">
              Open Live Brain Observatory
            </div>
            <div className="text-[10.5px] text-[#FAF8F3]/75 truncate">
              Live neural constellation, Mi&apos;s POV eyes, memories &amp; engine telemetry
            </div>
          </div>
        </div>
        <ArrowRight className="w-4 h-4 shrink-0" />
      </button>

      {/* 2. Native Slot 1 (llama.cpp + LiteRT-LM GPU/CPU) & Slot 2 (LiteRT Hardware + llama.cpp) */}
      <OfflineCortexCard onOpenFilesTab={handleOpenFiles} mode="slots_only" />

      {/* 3. Model Files, Import/Export & HF Token */}
      <div
        ref={filesSectionRef}
        className="rounded-xl bg-white border border-[#242329]/20 overflow-hidden"
      >
        <button
          type="button"
          aria-expanded={filesOpen}
          data-testid="engines-files-accordion-toggle"
          onClick={() => setFilesOpen((prev) => !prev)}
          className="w-full px-3.5 py-3 flex items-center justify-between gap-2 text-left hover:bg-[#FAF8F3] transition-colors cursor-pointer"
        >
          <div className="flex items-center gap-2 min-w-0">
            <FolderOpen className="w-4 h-4 text-[#27315A] shrink-0" />
            <div className="min-w-0">
              <div className="text-xs font-semibold text-[#242329]">
                Local Model Files, Import/Export &amp; HF Token
              </div>
              <div className="font-sketch-mono text-[10px] text-[#6c6a74] truncate">
                .gguf &amp; .litertlm storage, SAF import, JSONL distillation export
              </div>
            </div>
          </div>
          {filesOpen ? (
            <ChevronUp className="w-4 h-4 text-[#27315A] shrink-0" />
          ) : (
            <ChevronDown className="w-4 h-4 text-[#27315A] shrink-0" />
          )}
        </button>
        {filesOpen && (
          <div className="p-3 border-t border-[#242329]/12 bg-[#FAF8F3]/50">
            <SettingsFilesTab />
          </div>
        )}
      </div>

      {/* 4. Cloud Gemini API */}
      <SectionCard testId="cloud-gemini-header">
        <div className="flex items-center justify-between gap-2">
          <div>
            <div className="text-xs font-semibold text-[#242329]">
              Cloud Gemini API
            </div>
            <div className="font-sketch-mono text-[10px] text-[#6c6a74]">
              Uses server-side GEMINI_API_KEY via /api/companion
            </div>
          </div>
          {serverStatus && (
            <span
              className={`font-sketch-mono text-[10px] shrink-0 ${
                serverStatus.hasGeminiKey ? 'text-[#395e42]' : 'text-[#8c3d3d]'
              }`}
            >
              {serverStatus.hasGeminiKey ? 'server key ready' : 'server key not set'}
            </span>
          )}
        </div>

        <div className="space-y-1.5">
          {AI_STUDIO_MODEL_OPTIONS.map((opt) => {
            const active =
              !settings.customAiStudioModel && settings.model === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                onClick={() => {
                  setCustomSlugDraft('');
                  worldStore.updateSettings({
                    model: opt.id,
                    customAiStudioModel: '',
                  });
                }}
                className={`w-full px-3 py-2 rounded-xl border text-left flex items-center justify-between gap-2 transition-colors cursor-pointer ${
                  active
                    ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                    : 'bg-[#FAF8F3] text-[#242329] border-[#242329]/20 hover:bg-[#e5e2da]'
                }`}
              >
                <div className="min-w-0">
                  <div className="text-xs font-medium truncate">{opt.label}</div>
                  <div
                    className={`font-sketch-mono text-[10px] truncate ${
                      active ? 'text-[#FAF8F3]/80' : 'text-[#6c6a74]'
                    }`}
                  >
                    {opt.id} · {opt.tag}
                  </div>
                </div>
                {active && <Check className="w-4 h-4 shrink-0" />}
              </button>
            );
          })}
        </div>

        <div className="space-y-1">
          <label
            htmlFor="custom-aistudio-model"
            className="block font-sketch-mono text-[10.5px] text-[#6c6a74]"
          >
            Custom Gemini model slug (optional override)
          </label>
          <input
            id="custom-aistudio-model"
            type="text"
            value={customSlugDraft}
            onChange={(e) => {
              const v = e.target.value;
              setCustomSlugDraft(v);
              const cleaned = sanitizeAiStudioModelSlug(v);
              if (v.trim() === '' || cleaned !== '') {
                worldStore.updateSettings({ customAiStudioModel: cleaned });
              }
            }}
            placeholder="e.g. gemini-3-flash-preview"
            className="w-full px-3 py-1.5 text-xs font-sketch-mono rounded-lg bg-[#FAF8F3] border border-[#242329]/25 focus:outline-none focus:border-[#27315A]"
          />
          {customSlugInvalid && (
            <p className="font-sketch-mono text-[10px] text-[#962f26]">
              Enter a valid modern Gemini slug (deprecated 1.5/2.0 models are blocked)
            </p>
          )}
        </div>

        <div className="space-y-1.5">
          <div className="flex items-center justify-between font-sketch-mono text-[10.5px] text-[#6c6a74]">
            <span>Thinking depth</span>
            <span className="text-[#242329] font-semibold">
              {settings.thinkingLevel}
            </span>
          </div>
          <div className="grid grid-cols-4 gap-1">
            {(['auto', 'low', 'medium', 'high'] as ThinkingLevelOption[]).map(
              (lvl) => (
                <button
                  key={lvl}
                  type="button"
                  onClick={() =>
                    worldStore.updateSettings({ thinkingLevel: lvl })
                  }
                  className={`py-1.5 rounded-lg text-xs font-sketch-mono border cursor-pointer ${
                    settings.thinkingLevel === lvl
                      ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                      : 'bg-[#FAF8F3] text-[#242329] border-[#242329]/20 hover:bg-[#e5e2da]'
                  }`}
                >
                  {lvl}
                </button>
              ),
            )}
          </div>
        </div>

        <div className="pt-2 border-t border-[#242329]/10 space-y-2.5">
          <TuneToggle
            label="Send Canvas Snapshots"
            subtitle="Let Mi see floor & easel drawings"
            checked={settings.visionEnabled}
            onToggle={() =>
              worldStore.updateSettings({ visionEnabled: !settings.visionEnabled })
            }
          />
          <TuneToggle
            label="Hidden Coordinate Grid"
            subtitle="Improves tic-tac-toe & doodle aim"
            checked={settings.visionCoordGrid}
            onToggle={() =>
              worldStore.updateSettings({
                visionCoordGrid: !settings.visionCoordGrid,
              })
            }
          />

          <div className="space-y-1">
            <div className="font-sketch-mono text-[10.5px] text-[#6c6a74]">
              Vision snapshot resolution
            </div>
            <div className="grid grid-cols-3 gap-1.5">
              {([384, 512, 768] as const).map((res) => (
                <button
                  key={res}
                  type="button"
                  onClick={() =>
                    worldStore.updateSettings({ visionResolution: res })
                  }
                  className={`py-1.5 rounded-lg text-xs font-sketch-mono border cursor-pointer ${
                    settings.visionResolution === res
                      ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                      : 'bg-[#FAF8F3] text-[#242329] border-[#242329]/20 hover:bg-[#e5e2da]'
                  }`}
                >
                  {res}px
                </button>
              ))}
            </div>
          </div>

          <div>
            <label
              htmlFor="history-window-range"
              className="flex justify-between font-sketch-mono text-[10.5px] text-[#6c6a74] mb-1"
            >
              <span>Conversation memory window</span>
              <span className="tabular-nums text-[#27315A] font-semibold">
                {settings.historyWindow} turns
              </span>
            </label>
            <input
              id="history-window-range"
              type="range"
              min={6}
              max={24}
              step={2}
              value={settings.historyWindow}
              onChange={(e) =>
                worldStore.updateSettings({
                  historyWindow: Number(e.target.value),
                })
              }
              className="w-full accent-[#27315A] cursor-pointer"
            />
          </div>
        </div>
      </SectionCard>

      {/* 5. Atelier World Save Backup & PWA */}
      <SectionCard
        title="Atelier World Save Backup"
        subtitle="Export or restore drawings, toys, memories, diary & wardrobe"
      >
        <div className="flex gap-2">
          <button
            type="button"
            onClick={handleExportSave}
            className="flex-1 py-2 px-3 rounded-xl ink-btn text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Export Save</span>
          </button>
          <button
            type="button"
            onClick={() => saveFileInputRef.current?.click()}
            className="flex-1 py-2 px-3 rounded-xl ink-btn text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5" />
            <span>Import Save</span>
          </button>
          <input
            ref={saveFileInputRef}
            type="file"
            accept="application/json"
            className="hidden"
            onChange={handleImportSave}
          />
        </div>
        {importFeedback && (
          <p className="font-sketch-mono text-xs text-[#395e42]">
            {importFeedback}
          </p>
        )}

        <div className="pt-1 border-t border-[#242329]/10">
          {!confirmResetWorld ? (
            <button
              type="button"
              onClick={() => setConfirmResetWorld(true)}
              className="w-full py-2 px-3 rounded-xl border border-[#962f26] text-[#962f26] hover:bg-[#962f26]/10 text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Clear Memory &amp; Reset Garden</span>
            </button>
          ) : (
            <div className="space-y-2 pt-1">
              <p className="font-sketch-mono text-xs text-[#962f26]">
                Wipe toys, drawings, memories, and diary?
              </p>
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={() => {
                    worldStore.clearAllMemoryAndWorld();
                    setConfirmResetWorld(false);
                    worldStore.setActiveDrawer('none');
                  }}
                  className="flex-1 py-2 rounded-lg bg-[#962f26] text-[#fbf8f2] text-xs font-medium cursor-pointer"
                >
                  Yes, Wipe
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmResetWorld(false)}
                  className="flex-1 py-2 rounded-lg ink-btn text-xs font-medium cursor-pointer"
                >
                  Cancel
                </button>
              </div>
            </div>
          )}
        </div>
      </SectionCard>

      <PWAInstallSection />

      {/* 6. Single Collapsed Developer Mind Lab (Advanced) Accordion */}
      <section className="rounded-xl bg-white border border-[#242329]/20 overflow-hidden">
        <button
          type="button"
          aria-expanded={devLabOpen}
          data-testid="dev-mind-lab-accordion-toggle"
          onClick={() => setDevLabOpen((prev) => !prev)}
          className="w-full px-3.5 py-3 flex items-center justify-between gap-2 text-left hover:bg-[#FAF8F3] transition-colors cursor-pointer"
        >
          <div className="flex items-center gap-2 min-w-0">
            <FlaskConical className="w-4 h-4 text-[#27315A] shrink-0" />
            <div className="min-w-0">
              <div className="text-xs font-semibold text-[#242329]">
                Developer Mind Lab (Advanced)
              </div>
              <div className="font-sketch-mono text-[10px] text-[#6c6a74] truncate">
                39 expressions &amp; blending, drive testers, synapses &amp; neural weights
              </div>
            </div>
          </div>
          {devLabOpen ? (
            <ChevronUp className="w-4 h-4 text-[#27315A] shrink-0" />
          ) : (
            <ChevronDown className="w-4 h-4 text-[#27315A] shrink-0" />
          )}
        </button>

        {devLabOpen && (
          <div
            data-testid="dev-mind-lab-content"
            className="p-3 border-t border-[#242329]/12 bg-[#FAF8F3]/60"
          >
            <MiMindInspector />
          </div>
        )}
      </section>
    </div>
  );
}

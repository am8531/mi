import { useEffect, useRef, useState, type ChangeEvent } from 'react';
import {
  Check,
  Clock,
  CloudRain,
  Download,
  Flower2,
  Moon,
  RotateCcw,
  SlidersHorizontal,
  Sun,
  Sunset,
  Upload,
  Volume2,
  VolumeX,
  Wind,
  X,
} from 'lucide-react';
import { worldStore, useWorldStore } from '../store/worldStore';
import {
  AI_STUDIO_MODEL_OPTIONS,
  createDefaultSettings,
  sanitizeAiStudioModelSlug,
} from '../utils/saveValidation';
import {
  fetchProviderStatus,
  type ServerProviderStatus,
} from '../ai/geminiClient';
import { useBrainSnapshot } from '../brain/miBrainRuntime';
import { formatClockHour, getCircadianPhase } from '../utils/circadian';
import { MiMindInspector } from './MiMindInspector';
import { PWAInstallSection } from './PWAInstallSection';
import { SettingsFilesTab } from './SettingsFilesTab';
import type {
  CircadianClockMode,
  DialogueStyleOption,
  GardenWeather,
  HairColorId,
  HatStyleOption,
  MischiefLevel,
  OutfitThemeId,
  StringLightsMode,
  ThinkingLevelOption,
  TimeOfDay,
  VoicePitchOption,
  WalkSpeedOption,
} from '../types';

type SettingsTab = 'api' | 'companion' | 'files' | 'style' | 'world';

const HAIR_SWATCHES: { id: HairColorId; label: string; hex: string }[] = [
  { id: 'midnight', label: 'Indigo', hex: '#282b52' },
  { id: 'espresso', label: 'Ink', hex: '#242329' },
  { id: 'walnut', label: 'Walnut', hex: '#563829' },
  { id: 'auburn', label: 'Auburn', hex: '#7a3d33' },
  { id: 'honey', label: 'Cream', hex: '#c5a578' },
];

const OUTFIT_SWATCHES: {
  id: OutfitThemeId;
  label: string;
  primary: string;
  accent: string;
}[] = [
  { id: 'cobalt', label: 'Twilight', primary: '#313466', accent: '#5a2f52' },
  { id: 'plum', label: 'Plum', primary: '#5a2f52', accent: '#313466' },
  { id: 'sage', label: 'Slate', primary: '#44555b', accent: '#6c6a74' },
  { id: 'terracotta', label: 'Rosewood', primary: '#7c454a', accent: '#3d3948' },
];

/**
 * Mi Settings Drawer (2-Brain Architecture):
 * - API: Cloud Gemini API ONLY (model selector, thinking depth, canvas vision, memory window)
 * - Mi: Live "Mi's Mind" Neural Inspector + movement, personality & voice preferences
 * - Style: Wardrobe, hair & cloak palettes
 * - World: 24-Hour Circadian Clock, Offline PWA Install Card, weather, visuals, sound & backup
 */
export function SettingsModal() {
  const activeDrawer = useWorldStore((s) => s.activeDrawer);
  const settings = useWorldStore((s) => s.settings);
  const brainSnap = useBrainSnapshot();

  const [tab, setTab] = useState<SettingsTab>('api');
  const [serverStatus, setServerStatus] = useState<ServerProviderStatus | null>(
    null,
  );
  const [customSlugDraft, setCustomSlugDraft] = useState(
    settings.customAiStudioModel,
  );
  const [importFeedback, setImportFeedback] = useState<string | null>(null);
  const [confirmResetWorld, setConfirmResetWorld] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const wasOpenRef = useRef(false);

  useEffect(() => {
    const isOpen = activeDrawer === 'settings';
    if (!isOpen) {
      wasOpenRef.current = false;
      return;
    }
    if (!wasOpenRef.current) {
      wasOpenRef.current = true;
      setCustomSlugDraft(settings.customAiStudioModel);
    }
    let mounted = true;
    fetchProviderStatus().then((st) => {
      if (mounted) setServerStatus(st);
    });
    return () => {
      mounted = false;
    };
  }, [activeDrawer, settings.customAiStudioModel]);

  if (activeDrawer !== 'settings') return null;

  const customSlugInvalid =
    customSlugDraft.trim().length > 0 &&
    sanitizeAiStudioModelSlug(customSlugDraft) === '';

  const handleExport = () => {
    const json = worldStore.exportSaveJson();
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `atelier-mi-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportFile = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const result = worldStore.importSaveJson(String(reader.result || ''));
      setImportFeedback(
        result.ok ? 'Atelier save restored.' : result.error,
      );
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  return (
    <div
      className="fixed inset-0 z-30 flex justify-end bg-[#242329]/25"
      onClick={() => worldStore.setActiveDrawer('none')}
    >
      <aside
        role="dialog"
        aria-label="Settings"
        data-testid="settings-drawer"
        onClick={(e) => e.stopPropagation()}
        className="w-[min(460px,96vw)] h-full bg-[#f8f7f3] border-l-[1.5px] border-[#242329] shadow-[-10px_0_32px_rgba(24,24,32,0.14)] flex flex-col"
      >
        {/* Header */}
        <div className="flex items-center justify-between px-4 py-3.5 border-b border-[#242329]/16">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-[#242329] text-[#f8f7f3] flex items-center justify-center">
              <SlidersHorizontal className="w-4 h-4" />
            </div>
            <div>
              <h2 className="font-sketch-mono text-base font-semibold text-[#242329] leading-tight">
                settings
              </h2>
              <p className="font-sketch-mono text-[11px] text-[#6c6a74]">
                api · mind · files · style · world
              </p>
            </div>
          </div>
          <button
            type="button"
            aria-label="Close Settings"
            onClick={() => worldStore.setActiveDrawer('none')}
            className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg hover:bg-[#e5e2da] cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* 5-Tab Bar */}
        <div
          role="tablist"
          aria-label="Settings categories"
          className="grid grid-cols-5 gap-1 p-2 border-b border-[#242329]/16 bg-[#f1efe9]"
        >
          {(
            [
              ['api', 'API'],
              ['companion', 'Mind'],
              ['files', 'Files'],
              ['style', 'Style'],
              ['world', 'World'],
            ] as [SettingsTab, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              role="tab"
              data-testid={`settings-tab-${id}`}
              aria-selected={tab === id}
              onClick={() => setTab(id)}
              className={`py-2 px-1 text-[11px] sm:text-xs font-medium rounded-lg transition-colors whitespace-nowrap cursor-pointer ${
                tab === id
                  ? 'bg-[#242329] text-[#f8f7f3]'
                  : 'text-[#242329] hover:bg-white'
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {/* Scrollable Content */}
        <div className="flex-1 overflow-y-auto sketch-scroll p-4 space-y-4">
          {tab === 'api' && (
            <>
              <div
                data-testid="cloud-gemini-header"
                className="px-1 pt-0.5 space-y-1"
              >
                <div className="flex items-center justify-between gap-2">
                  <h3 className="text-xs font-semibold uppercase tracking-wide text-[#242329]">
                    Cloud Gemini API
                  </h3>
                  {serverStatus && (
                    <span
                      className={`font-sketch-mono text-[10px] shrink-0 ${
                        serverStatus.hasGeminiKey
                          ? 'text-[#395e42]'
                          : 'text-[#8c3d3d]'
                      }`}
                    >
                      {serverStatus.hasGeminiKey
                        ? 'server key ready'
                        : 'server key not set'}
                    </span>
                  )}
                </div>
                <p className="font-sketch-mono text-[10px] text-[#6b5e51] leading-relaxed">
                  typed chat, canvas vision, drawing, games, standees &amp; diary
                </p>
              </div>

              {/* Gemini Model Selector */}
              <section className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-3">
                <div>
                  <div className="text-sm font-medium text-[#2a231d]">
                    Gemini Model
                  </div>
                  <p className="font-sketch-mono text-[11px] text-[#6b5e51]">
                    uses server-side GEMINI_API_KEY via /api/companion — never stored in browser
                  </p>
                </div>

                <div className="space-y-1.5">
                  {AI_STUDIO_MODEL_OPTIONS.map((opt) => {
                    const active =
                      !settings.customAiStudioModel &&
                      settings.model === opt.id;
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
                            ? 'bg-[#313466] text-[#f8f7f3] border-[#2a231d]'
                            : 'bg-[#f8f7f3] text-[#242329] border-[#242329]/25 hover:bg-[#e5e2da]'
                        }`}
                      >
                        <div className="min-w-0">
                          <div className="text-xs font-medium truncate">
                            {opt.label}
                          </div>
                          <div
                            className={`font-sketch-mono text-[10px] truncate ${
                              active ? 'text-[#fbf8f2]/85' : 'text-[#6b5e51]'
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

                {/* Custom Gemini Model Override */}
                <div className="pt-1 space-y-1">
                  <label
                    htmlFor="custom-aistudio-model"
                    className="block font-sketch-mono text-[11px] text-[#6b5e51]"
                  >
                    custom Gemini model slug (optional override)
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
                        worldStore.updateSettings({
                          customAiStudioModel: cleaned,
                        });
                      }
                    }}
                    placeholder="e.g. gemini-4-hydrogen"
                    className="w-full px-3 py-2 text-xs font-sketch-mono rounded-lg bg-[#f7f1e6] border border-[#2a231d] focus:outline-none"
                  />
                  {customSlugInvalid && (
                    <p className="font-sketch-mono text-[10px] text-[#962f26]">
                      enter a valid modern Gemini slug (deprecated 1.5/2.0 models are blocked)
                    </p>
                  )}
                </div>

                {/* Thinking Depth */}
                <div className="pt-1 space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="font-sketch-mono text-[11px] text-[#6b5e51]">
                      thinking depth (Gemini 3 &amp; 4 models)
                    </span>
                    <span className="font-sketch-mono text-[10px] text-[#2a231d]">
                      {settings.thinkingLevel}
                    </span>
                  </div>
                  <div className="grid grid-cols-4 gap-1">
                    {(
                      ['auto', 'low', 'medium', 'high'] as ThinkingLevelOption[]
                    ).map((lvl) => (
                      <button
                        key={lvl}
                        type="button"
                        onClick={() =>
                          worldStore.updateSettings({ thinkingLevel: lvl })
                        }
                        className={`py-1.5 rounded-lg text-xs font-sketch-mono border cursor-pointer ${
                          settings.thinkingLevel === lvl
                            ? 'bg-[#313466] text-[#f8f7f3] border-[#2a231d]'
                            : 'bg-[#f8f7f3] text-[#242329] border-[#242329]/25 hover:bg-[#e5e2da]'
                        }`}
                      >
                        {lvl}
                      </button>
                    ))}
                  </div>
                </div>
              </section>

              {/* Canvas Vision & Context Controls */}
              <section className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-3">
                <div className="text-sm font-medium text-[#2a231d]">
                  Canvas Vision &amp; Context
                </div>

                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-medium text-[#2a231d]">
                      Send Canvas Snapshots
                    </div>
                    <div className="font-sketch-mono text-[10px] text-[#6b5e51]">
                      let Mi see floor &amp; easel drawings
                    </div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={settings.visionEnabled}
                    onClick={() =>
                      worldStore.updateSettings({
                        visionEnabled: !settings.visionEnabled,
                      })
                    }
                    className={`px-3 py-1.5 rounded-lg text-xs font-sketch-mono border border-[#2a231d] cursor-pointer ${
                      settings.visionEnabled
                        ? 'bg-[#5a2f52] text-[#f8f7f3]'
                        : 'bg-[#e5e2da] text-[#242329]'
                    }`}
                  >
                    {settings.visionEnabled ? 'On' : 'Off'}
                  </button>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-medium text-[#2a231d]">
                      Hidden Coordinate Grid
                    </div>
                    <div className="font-sketch-mono text-[10px] text-[#6b5e51]">
                      improves tic-tac-toe &amp; doodle aim
                    </div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={settings.visionCoordGrid}
                    onClick={() =>
                      worldStore.updateSettings({
                        visionCoordGrid: !settings.visionCoordGrid,
                      })
                    }
                    className={`px-3 py-1.5 rounded-lg text-xs font-sketch-mono border border-[#2a231d] cursor-pointer ${
                      settings.visionCoordGrid
                        ? 'bg-[#5a2f52] text-[#f8f7f3]'
                        : 'bg-[#e5e2da] text-[#242329]'
                    }`}
                  >
                    {settings.visionCoordGrid ? 'On' : 'Off'}
                  </button>
                </div>

                <div className="space-y-1.5">
                  <div className="font-sketch-mono text-[11px] text-[#6b5e51]">
                    vision snapshot resolution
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
                            ? 'bg-[#313466] text-[#f8f7f3] border-[#2a231d]'
                            : 'bg-[#f8f7f3] text-[#242329] border-[#242329]/25 hover:bg-[#e5e2da]'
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
                    className="flex justify-between font-sketch-mono text-[11px] text-[#6b5e51] mb-1"
                  >
                    <span>conversation memory window</span>
                    <span className="tabular-nums text-[#2a231d]">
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
                    className="w-full accent-[#313466]"
                  />
                </div>
              </section>
            </>
          )}

          {tab === 'companion' && (
            <>
              {/* Live Embodied Neural Brain Inspector */}
              <MiMindInspector onOpenFilesTab={() => setTab('files')} />

              {/* Living Presence & Movement */}
              <section className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-3.5">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-sm font-medium text-[#2a231d]">
                      Cursor Eye &amp; Head Tracking
                    </div>
                    <div className="font-sketch-mono text-[11px] text-[#6b5e51]">
                      Mi watches your pointer gently when idle
                    </div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={settings.cursorTracking}
                    onClick={() =>
                      worldStore.updateSettings({
                        cursorTracking: !settings.cursorTracking,
                      })
                    }
                    className={`px-3 py-1.5 rounded-lg text-xs font-sketch-mono border border-[#2a231d] cursor-pointer ${
                      settings.cursorTracking
                        ? 'bg-[#5a2f52] text-[#f8f7f3]'
                        : 'bg-[#e5e2da] text-[#242329]'
                    }`}
                  >
                    {settings.cursorTracking ? 'On' : 'Off'}
                  </button>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-sm font-medium text-[#2a231d]">
                      Thought/Mood Bubbles
                    </div>
                    <div className="font-sketch-mono text-[11px] text-[#6b5e51]">
                      floating comic glyphs (?, !, hearts, and thinking clouds)
                    </div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-label="Thought/Mood Bubbles"
                    data-testid="toggle-emote-glyphs"
                    aria-checked={settings.showEmoteGlyphs}
                    onClick={() =>
                      worldStore.updateSettings({
                        showEmoteGlyphs: !settings.showEmoteGlyphs,
                      })
                    }
                    className={`px-3 py-1.5 rounded-lg text-xs font-sketch-mono border border-[#2a231d] cursor-pointer ${
                      settings.showEmoteGlyphs
                        ? 'bg-[#5a2f52] text-[#f8f7f3]'
                        : 'bg-[#e5e2da] text-[#242329]'
                    }`}
                  >
                    {settings.showEmoteGlyphs ? 'On' : 'Off'}
                  </button>
                </div>

                <div>
                  <div className="text-xs font-medium text-[#2a231d]">
                    Walking Pace (neural wandering &amp; WASD / arrows)
                  </div>
                  <div className="grid grid-cols-3 gap-1.5 mt-1.5">
                    {(
                      [
                        ['relaxed', 'Relaxed'],
                        ['normal', 'Normal'],
                        ['lively', 'Lively'],
                      ] as [WalkSpeedOption, string][]
                    ).map(([val, label]) => (
                      <button
                        key={val}
                        type="button"
                        onClick={() =>
                          worldStore.updateSettings({ walkSpeed: val })
                        }
                        className={`py-1.5 rounded-lg text-xs font-medium border cursor-pointer ${
                          settings.walkSpeed === val
                            ? 'bg-[#313466] text-[#f8f7f3] border-[#2a231d]'
                            : 'bg-[#f8f7f3] text-[#242329] border-[#242329]/25 hover:bg-[#e5e2da]'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                <div>
                  <div className="text-xs font-medium text-[#2a231d]">
                    Voice Chime Pitch
                  </div>
                  <div className="grid grid-cols-3 gap-1.5 mt-1.5">
                    {(
                      [
                        ['low', 'Mellow'],
                        ['warm', 'Warm'],
                        ['bright', 'Bright'],
                      ] as [VoicePitchOption, string][]
                    ).map(([val, label]) => (
                      <button
                        key={val}
                        type="button"
                        onClick={() =>
                          worldStore.updateSettings({ voicePitch: val })
                        }
                        className={`py-1.5 rounded-lg text-xs font-medium border cursor-pointer ${
                          settings.voicePitch === val
                            ? 'bg-[#313466] text-[#f8f7f3] border-[#2a231d]'
                            : 'bg-[#f8f7f3] text-[#242329] border-[#242329]/25 hover:bg-[#e5e2da]'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>
              </section>

              <section className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-3.5">
                <div>
                  <div className="text-sm font-medium text-[#2a231d]">
                    Rule-Bending Mischief
                  </div>
                  <div className="font-sketch-mono text-[11px] text-[#6b5e51] mb-2">
                    how often Mi bends unspoken rules in drawn games
                  </div>
                  <div className="grid grid-cols-3 gap-1.5">
                    {(
                      [
                        ['polite', 'Polite'],
                        ['playful', 'Playful'],
                        ['chaotic', 'Chaotic'],
                      ] as [MischiefLevel, string][]
                    ).map(([val, label]) => (
                      <button
                        key={val}
                        type="button"
                        onClick={() =>
                          worldStore.updateSettings({ mischiefLevel: val })
                        }
                        className={`py-2 rounded-lg text-xs font-medium border cursor-pointer ${
                          settings.mischiefLevel === val
                            ? 'bg-[#313466] text-[#f8f7f3] border-[#2a231d]'
                            : 'bg-[#f8f7f3] text-[#242329] border-[#242329]/25 hover:bg-[#e5e2da]'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                <div>
                  <div className="text-sm font-medium text-[#2a231d]">
                    Dialogue Rhythm
                  </div>
                  <div className="font-sketch-mono text-[11px] text-[#6b5e51] mb-2">
                    control Mi&apos;s speech bubble length
                  </div>
                  <div className="grid grid-cols-3 gap-1.5">
                    {(
                      [
                        ['terse', 'Terse'],
                        ['normal', 'Normal'],
                        ['expressive', 'Expressive'],
                      ] as [DialogueStyleOption, string][]
                    ).map(([val, label]) => (
                      <button
                        key={val}
                        type="button"
                        onClick={() =>
                          worldStore.updateSettings({ dialogueStyle: val })
                        }
                        className={`py-2 rounded-lg text-xs font-medium border cursor-pointer ${
                          settings.dialogueStyle === val
                            ? 'bg-[#313466] text-[#f8f7f3] border-[#2a231d]'
                            : 'bg-[#f8f7f3] text-[#242329] border-[#242329]/25 hover:bg-[#e5e2da]'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                <div>
                  <label
                    htmlFor="custom-persona-note"
                    className="block text-sm font-medium text-[#2a231d] mb-1"
                  >
                    Custom Persona Note
                  </label>
                  <textarea
                    id="custom-persona-note"
                    rows={3}
                    maxLength={240}
                    value={settings.customPersonaNote}
                    onChange={(e) =>
                      worldStore.updateSettings({
                        customPersonaNote: e.target.value,
                      })
                    }
                    placeholder="e.g. loves apricot tea, teases gently about wobbly circles, collects brass pins..."
                    className="w-full px-3 py-2 text-xs font-sketch-mono rounded-lg bg-[#f7f1e6] border border-[#2a231d] focus:outline-none resize-none"
                  />
                </div>
              </section>

              <section className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-sm font-medium text-[#2a231d]">
                      Instant Offline Command Reflex
                    </div>
                    <div className="font-sketch-mono text-[11px] text-[#6b5e51]">
                      handle direct lamp, toy, sky &amp; hat commands offline without cloud calls
                    </div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    data-testid="toggle-local-fast-actions"
                    aria-checked={settings.localFastActions}
                    onClick={() =>
                      worldStore.updateSettings({
                        localFastActions: !settings.localFastActions,
                      })
                    }
                    className={`px-3 py-1.5 rounded-lg text-xs font-sketch-mono border border-[#2a231d] cursor-pointer ${
                      settings.localFastActions
                        ? 'bg-[#5a2f52] text-[#f8f7f3]'
                        : 'bg-[#e5e2da] text-[#242329]'
                    }`}
                  >
                    {settings.localFastActions ? 'On' : 'Off'}
                  </button>
                </div>
              </section>
            </>
          )}

          {tab === 'files' && <SettingsFilesTab />}

          {tab === 'style' && (
            <>
              {/* Removable Accessories */}
              <section className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-3.5">
                <div>
                  <div className="text-sm font-medium text-[#242329]">
                    Wardrobe &amp; Accessories
                  </div>
                  <p className="font-sketch-mono text-[11px] text-[#6c6a74]">
                    tap Mi’s hat directly in 3D to pop it on or off
                  </p>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-medium text-[#242329]">
                      Wear Hat
                    </div>
                    <div className="font-sketch-mono text-[10px] text-[#6c6a74]">
                      ribbon sun hat or beret, removable anytime
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    <div
                      role="group"
                      aria-label="Hat Style"
                      className="inline-flex rounded-lg border border-[#242329] overflow-hidden"
                    >
                      {(
                        [
                          ['sunhat', 'Sun Hat'],
                          ['beret', 'Beret'],
                        ] as [HatStyleOption, string][]
                      ).map(([styleVal, styleLabel]) => {
                        const active = settings.hatStyle === styleVal;
                        return (
                          <button
                            key={styleVal}
                            type="button"
                            data-testid={`hat-style-${styleVal}`}
                            aria-pressed={active}
                            onClick={() =>
                              worldStore.updateSettings({ hatStyle: styleVal })
                            }
                            className={`px-2 py-1.5 text-[11px] font-sketch-mono cursor-pointer transition-colors ${
                              active
                                ? 'bg-[#313466] text-[#f8f7f3]'
                                : 'bg-[#f8f7f3] text-[#242329] hover:bg-[#e5e2da]'
                            }`}
                          >
                            {styleLabel}
                          </button>
                        );
                      })}
                    </div>
                    <button
                      type="button"
                      role="switch"
                      aria-label="Wear Hat"
                      data-testid="toggle-hat-switch"
                      aria-checked={settings.wearHat}
                      onClick={() => worldStore.toggleHat()}
                      className={`px-3 py-1.5 rounded-lg text-xs font-sketch-mono border border-[#242329] cursor-pointer ${
                        settings.wearHat
                          ? 'bg-[#5a2f52] text-[#f8f7f3]'
                          : 'bg-[#e5e2da] text-[#242329]'
                      }`}
                    >
                      {settings.wearHat ? 'Wearing' : 'Off'}
                    </button>
                  </div>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-medium text-[#242329]">
                      Small Neck Bow
                    </div>
                    <div className="font-sketch-mono text-[10px] text-[#6c6a74]">
                      tiny plum ribbon tied beneath her collar
                    </div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={settings.wearHairpin}
                    onClick={() =>
                      worldStore.updateSettings({
                        wearHairpin: !settings.wearHairpin,
                      })
                    }
                    className={`px-3 py-1.5 rounded-lg text-xs font-sketch-mono border border-[#242329] cursor-pointer ${
                      settings.wearHairpin
                        ? 'bg-[#5a2f52] text-[#f8f7f3]'
                        : 'bg-[#e5e2da] text-[#242329]'
                    }`}
                  >
                    {settings.wearHairpin ? 'On' : 'Off'}
                  </button>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-medium text-[#242329]">
                      Fluffy Fur Collar
                    </div>
                    <div className="font-sketch-mono text-[10px] text-[#6c6a74]">
                      soft cream collar tucked around her cloak
                    </div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={settings.wearScarf}
                    onClick={() =>
                      worldStore.updateSettings({
                        wearScarf: !settings.wearScarf,
                      })
                    }
                    className={`px-3 py-1.5 rounded-lg text-xs font-sketch-mono border border-[#242329] cursor-pointer ${
                      settings.wearScarf
                        ? 'bg-[#5a2f52] text-[#f8f7f3]'
                        : 'bg-[#e5e2da] text-[#242329]'
                    }`}
                  >
                    {settings.wearScarf ? 'On' : 'Off'}
                  </button>
                </div>

                <div className="flex items-center justify-between gap-2 pt-2 border-t border-[#242329]/12">
                  <div>
                    <div className="text-xs font-medium text-[#242329]">
                      Halftone Shading
                    </div>
                    <div className="font-sketch-mono text-[10px] text-[#6c6a74]">
                      comic screen-tone dots across Mi&apos;s cel shadows
                    </div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-label="Halftone Shading"
                    data-testid="toggle-halftone-shading"
                    aria-checked={settings.halftoneEnabled}
                    onClick={() =>
                      worldStore.updateSettings({
                        halftoneEnabled: !settings.halftoneEnabled,
                      })
                    }
                    className={`px-3 py-1.5 rounded-lg text-xs font-sketch-mono border border-[#242329] cursor-pointer ${
                      settings.halftoneEnabled
                        ? 'bg-[#5a2f52] text-[#f8f7f3]'
                        : 'bg-[#e5e2da] text-[#242329]'
                    }`}
                  >
                    {settings.halftoneEnabled ? 'On' : 'Off'}
                  </button>
                </div>
              </section>

              {/* Hair Color Swatches */}
              <section className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-2.5">
                <div className="text-sm font-medium text-[#2a231d]">
                  Hair Color
                </div>
                <div className="grid grid-cols-5 gap-1.5">
                  {HAIR_SWATCHES.map((swatch) => {
                    const active = settings.hairColor === swatch.id;
                    return (
                      <button
                        key={swatch.id}
                        type="button"
                        data-testid={`hair-${swatch.id}`}
                        onClick={() =>
                          worldStore.updateSettings({ hairColor: swatch.id })
                        }
                        className={`p-2 rounded-xl border flex flex-col items-center gap-1.5 cursor-pointer transition-colors ${
                          active
                            ? 'bg-[#e5e2da] border-[#313466] ring-1 ring-[#313466]'
                            : 'bg-[#f8f7f3] border-[#242329]/25 hover:bg-[#e5e2da]'
                        }`}
                      >
                        <span
                          className="w-6 h-6 rounded-full border border-[#242329]/40"
                          style={{ backgroundColor: swatch.hex }}
                        />
                        <span className="font-sketch-mono text-[10px] text-[#242329]">
                          {swatch.label}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </section>

              {/* Outfit Theme Palettes */}
              <section className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-2.5">
                <div className="text-sm font-medium text-[#242329]">
                  Cloak &amp; Dress Palette
                </div>
                <div className="grid grid-cols-2 gap-2">
                  {OUTFIT_SWATCHES.map((theme) => {
                    const active = settings.outfitTheme === theme.id;
                    return (
                      <button
                        key={theme.id}
                        type="button"
                        data-testid={`outfit-${theme.id}`}
                        onClick={() =>
                          worldStore.updateSettings({ outfitTheme: theme.id })
                        }
                        className={`px-3 py-2.5 rounded-xl border flex items-center justify-between gap-2 cursor-pointer transition-colors ${
                          active
                            ? 'bg-[#313466] text-[#f8f7f3] border-[#2a231d]'
                            : 'bg-[#f8f7f3] text-[#242329] border-[#242329]/25 hover:bg-[#e5e2da]'
                        }`}
                      >
                        <span className="text-xs font-medium">{theme.label}</span>
                        <span className="flex items-center gap-1">
                          <span
                            className="w-4 h-4 rounded-full border border-[#fbf8f2]/70"
                            style={{ backgroundColor: theme.primary }}
                          />
                          <span
                            className="w-3.5 h-3.5 rounded-full border border-[#fbf8f2]/70"
                            style={{ backgroundColor: theme.accent }}
                          />
                        </span>
                      </button>
                    );
                  })}
                </div>
              </section>
            </>
          )}

          {tab === 'world' && (
            <>
              {/* Continuous 24-Hour Circadian Clock */}
              <section
                data-testid="circadian-clock-section"
                className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-3"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Clock className="w-4 h-4 text-[#313466]" />
                    <div className="text-sm font-medium text-[#242329]">
                      24-Hour Circadian Clock
                    </div>
                  </div>
                  <span className="font-sketch-mono text-xs text-[#313466] font-medium tabular-nums">
                    {brainSnap.circadianTime} · {brainSnap.circadianPhase}
                  </span>
                </div>

                <div className="grid grid-cols-3 gap-1.5">
                  {(
                    [
                      ['realtime', 'Real Local'],
                      ['accelerated', 'Cozy 12m'],
                      ['manual', 'Manual'],
                    ] as [CircadianClockMode, string][]
                  ).map(([mode, label]) => (
                    <button
                      key={mode}
                      type="button"
                      data-testid={`clock-mode-${mode}`}
                      onClick={() =>
                        worldStore.updateSettings({ clockMode: mode })
                      }
                      className={`py-2 px-2 rounded-lg text-xs font-medium border cursor-pointer ${
                        settings.clockMode === mode
                          ? 'bg-[#313466] text-[#f8f7f3] border-[#242329]'
                          : 'bg-[#f8f7f3] text-[#242329] border-[#242329]/25 hover:bg-[#e5e2da]'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                <div>
                  <label
                    htmlFor="circadian-manual-hour"
                    className="flex justify-between font-sketch-mono text-[11px] text-[#6b5e51] mb-1"
                  >
                    <span>sky &amp; sun/moon time slider</span>
                    <span className="tabular-nums text-[#242329]">
                      {formatClockHour(settings.manualHour)} ({getCircadianPhase(settings.manualHour)})
                    </span>
                  </label>
                  <input
                    id="circadian-manual-hour"
                    data-testid="circadian-hour-slider"
                    type="range"
                    min={0}
                    max={23.75}
                    step={0.25}
                    value={settings.manualHour}
                    onChange={(e) =>
                      worldStore.updateSettings({
                        clockMode: 'manual',
                        manualHour: Number(e.target.value),
                      })
                    }
                    className="w-full accent-[#313466]"
                  />
                </div>

                <div className="grid grid-cols-3 gap-1.5 pt-0.5">
                  {(
                    [
                      ['golden', 'Paper', Sun],
                      ['morning', 'Mist', Sunset],
                      ['twilight', 'Dusk', Moon],
                    ] as [TimeOfDay, string, typeof Sun][]
                  ).map(([id, label, Icon]) => (
                    <button
                      key={id}
                      type="button"
                      onClick={() =>
                        worldStore.updateSettings({ timeOfDay: id })
                      }
                      className={`py-1.5 px-2 rounded-lg text-xs font-medium border flex items-center justify-center gap-1.5 cursor-pointer ${
                        settings.timeOfDay === id && settings.clockMode === 'manual'
                          ? 'bg-[#313466] text-[#f8f7f3] border-[#242329]'
                          : 'bg-[#f8f7f3] text-[#242329] border-[#242329]/25 hover:bg-[#e5e2da]'
                      }`}
                    >
                      <Icon className="w-3.5 h-3.5 shrink-0" />
                      <span>{label}</span>
                    </button>
                  ))}
                </div>
              </section>

              {/* Offline-First Installable PWA Section */}
              <PWAInstallSection />

              {/* Weather & Ambient Life */}
              <section className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-3.5">
                <div>
                  <div className="text-sm font-medium text-[#242329]">
                    Paper Weather
                  </div>
                  <div className="grid grid-cols-3 gap-1.5 mt-1.5">
                    {(
                      [
                        ['breeze', 'Quiet', Wind],
                        ['petals', 'Flecks', Flower2],
                        ['drizzle', 'Rain', CloudRain],
                      ] as [GardenWeather, string, typeof Wind][]
                    ).map(([id, label, Icon]) => (
                      <button
                        key={id}
                        type="button"
                        data-testid={`weather-${id}`}
                        onClick={() =>
                          worldStore.updateSettings({ weather: id })
                        }
                        className={`py-2 px-2 rounded-lg text-xs font-medium border flex items-center justify-center gap-1.5 cursor-pointer ${
                          settings.weather === id
                            ? 'bg-[#313466] text-[#f8f7f3] border-[#242329]'
                            : 'bg-[#f8f7f3] text-[#242329] border-[#242329]/25 hover:bg-[#e5e2da]'
                        }`}
                      >
                        <Icon className="w-3.5 h-3.5 shrink-0" />
                        <span>{label}</span>
                      </button>
                    ))}
                  </div>
                </div>

                <div>
                  <div className="text-xs font-medium text-[#2a231d]">
                    Draped String Fairy Lights
                  </div>
                  <div className="grid grid-cols-3 gap-1.5 mt-1.5">
                    {(
                      [
                        ['auto', 'Auto'],
                        ['on', 'Always On'],
                        ['off', 'Off'],
                      ] as [StringLightsMode, string][]
                    ).map(([id, label]) => (
                      <button
                        key={id}
                        type="button"
                        onClick={() =>
                          worldStore.updateSettings({ stringLights: id })
                        }
                        className={`py-1.5 rounded-lg text-xs font-medium border cursor-pointer ${
                          settings.stringLights === id
                            ? 'bg-[#313466] text-[#f8f7f3] border-[#2a231d]'
                            : 'bg-[#f8f7f3] text-[#242329] border-[#242329]/25 hover:bg-[#e5e2da]'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-medium text-[#2a231d]">
                      Garden Butterflies &amp; Fireflies
                    </div>
                    <div className="font-sketch-mono text-[10px] text-[#6b5e51]">
                      ambient living creatures around the meadow
                    </div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={settings.ambientLife}
                    onClick={() =>
                      worldStore.updateSettings({
                        ambientLife: !settings.ambientLife,
                      })
                    }
                    className={`px-3 py-1.5 rounded-lg text-xs font-sketch-mono border border-[#2a231d] cursor-pointer ${
                      settings.ambientLife
                        ? 'bg-[#5a2f52] text-[#f8f7f3]'
                        : 'bg-[#e5e2da] text-[#242329]'
                    }`}
                  >
                    {settings.ambientLife ? 'On' : 'Off'}
                  </button>
                </div>
              </section>

              {/* Visual Quality, Lighting & Camera */}
              <section className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-3.5">
                <div className="text-sm font-medium text-[#2a231d]">
                  Visuals &amp; Camera
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label
                      htmlFor="scene-exposure-range"
                      className="flex justify-between font-sketch-mono text-[11px] text-[#6b5e51] mb-1"
                    >
                      <span>exposure</span>
                      <span className="tabular-nums text-[#2a231d]">
                        {settings.exposure.toFixed(2)}
                      </span>
                    </label>
                    <input
                      id="scene-exposure-range"
                      type="range"
                      min={0.85}
                      max={1.35}
                      step={0.02}
                      value={settings.exposure}
                      onChange={(e) =>
                        worldStore.updateSettings({
                          exposure: Number(e.target.value),
                        })
                      }
                      className="w-full accent-[#313466]"
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="camera-fov-range"
                      className="flex justify-between font-sketch-mono text-[11px] text-[#6b5e51] mb-1"
                    >
                      <span>lens FOV</span>
                      <span className="tabular-nums text-[#2a231d]">
                        {settings.cameraFov}°
                      </span>
                    </label>
                    <input
                      id="camera-fov-range"
                      type="range"
                      min={32}
                      max={50}
                      step={1}
                      value={settings.cameraFov}
                      onChange={(e) =>
                        worldStore.updateSettings({
                          cameraFov: Number(e.target.value),
                        })
                      }
                      className="w-full accent-[#313466]"
                    />
                  </div>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-medium text-[#2a231d]">
                      Soft Sun Shadows
                    </div>
                    <div className="font-sketch-mono text-[10px] text-[#6b5e51]">
                      real-time shadow maps on GPU devices
                    </div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={settings.shadowsEnabled}
                    onClick={() =>
                      worldStore.updateSettings({
                        shadowsEnabled: !settings.shadowsEnabled,
                      })
                    }
                    className={`px-3 py-1.5 rounded-lg text-xs font-sketch-mono border border-[#2a231d] cursor-pointer ${
                      settings.shadowsEnabled
                        ? 'bg-[#5a2f52] text-[#f8f7f3]'
                        : 'bg-[#e5e2da] text-[#242329]'
                    }`}
                  >
                    {settings.shadowsEnabled ? 'On' : 'Off'}
                  </button>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-medium text-[#2a231d]">
                      Animated Paper Grain
                    </div>
                    <div className="font-sketch-mono text-[10px] text-[#6b5e51]">
                      subtle living linen texture overlay
                    </div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={settings.paperGrainEnabled}
                    onClick={() =>
                      worldStore.updateSettings({
                        paperGrainEnabled: !settings.paperGrainEnabled,
                      })
                    }
                    className={`px-3 py-1.5 rounded-lg text-xs font-sketch-mono border border-[#2a231d] cursor-pointer ${
                      settings.paperGrainEnabled
                        ? 'bg-[#5a2f52] text-[#f8f7f3]'
                        : 'bg-[#e5e2da] text-[#242329]'
                    }`}
                  >
                    {settings.paperGrainEnabled ? 'On' : 'Off'}
                  </button>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-medium text-[#2a231d]">
                      Auto-Camera Follow
                    </div>
                    <div className="font-sketch-mono text-[10px] text-[#6b5e51]">
                      gently frame Mi while she walks or sketches
                    </div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={settings.autoCameraFollow}
                    onClick={() =>
                      worldStore.updateSettings({
                        autoCameraFollow: !settings.autoCameraFollow,
                      })
                    }
                    className={`px-3 py-1.5 rounded-lg text-xs font-sketch-mono border border-[#2a231d] cursor-pointer ${
                      settings.autoCameraFollow
                        ? 'bg-[#5a2f52] text-[#f8f7f3]'
                        : 'bg-[#e5e2da] text-[#242329]'
                    }`}
                  >
                    {settings.autoCameraFollow ? 'On' : 'Manual'}
                  </button>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-medium text-[#2a231d]">
                      Lantern Gazebo Pavilion
                    </div>
                    <div className="font-sketch-mono text-[10px] text-[#6b5e51]">
                      octagonal paper lantern roof over the bench
                    </div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    data-testid="toggle-gazebo"
                    aria-checked={settings.gazeboEnabled}
                    onClick={() => worldStore.toggleGazebo('user')}
                    className={`px-3 py-1.5 rounded-lg text-xs font-sketch-mono border border-[#2a231d] cursor-pointer ${
                      settings.gazeboEnabled
                        ? 'bg-[#5a2f52] text-[#f8f7f3]'
                        : 'bg-[#e5e2da] text-[#242329]'
                    }`}
                  >
                    {settings.gazeboEnabled ? 'On' : 'Off'}
                  </button>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-medium text-[#2a231d]">
                      Live AI State Card
                    </div>
                    <div className="font-sketch-mono text-[10px] text-[#6b5e51]">
                      compact top-right activity badge
                    </div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    data-testid="toggle-ai-state-card"
                    aria-checked={settings.showAiStateCard}
                    onClick={() =>
                      worldStore.updateSettings({
                        showAiStateCard: !settings.showAiStateCard,
                      })
                    }
                    className={`px-3 py-1.5 rounded-lg text-xs font-sketch-mono border border-[#2a231d] cursor-pointer ${
                      settings.showAiStateCard
                        ? 'bg-[#5a2f52] text-[#f8f7f3]'
                        : 'bg-[#e5e2da] text-[#242329]'
                    }`}
                  >
                    {settings.showAiStateCard ? 'On' : 'Off'}
                  </button>
                </div>

                <div className="space-y-1.5">
                  <div className="font-sketch-mono text-[11px] text-[#6b5e51]">
                    speech bubble display time
                  </div>
                  <div className="grid grid-cols-4 gap-1.5">
                    {(
                      [
                        [5, '5s'],
                        [10, '10s'],
                        [15, '15s'],
                        [0, 'Stay'],
                      ] as [number, string][]
                    ).map(([sec, label]) => (
                      <button
                        key={sec}
                        type="button"
                        onClick={() =>
                          worldStore.updateSettings({ speechDurationSec: sec })
                        }
                        className={`py-1.5 rounded-lg text-xs font-sketch-mono border cursor-pointer ${
                          settings.speechDurationSec === sec
                            ? 'bg-[#313466] text-[#f8f7f3] border-[#2a231d]'
                            : 'bg-[#f8f7f3] text-[#242329] border-[#242329]/25 hover:bg-[#e5e2da]'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>
              </section>

              {/* Sound & Foley */}
              <section className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-3.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    {settings.muted ? (
                      <VolumeX className="w-4 h-4 text-[#6b5e51]" />
                    ) : (
                      <Volume2 className="w-4 h-4 text-[#2a231d]" />
                    )}
                    <div>
                      <div className="text-sm font-medium text-[#2a231d]">
                        Sound &amp; Studio Foley
                      </div>
                      <div className="font-sketch-mono text-[11px] text-[#6b5e51]">
                        voice blips, chimes, ukulele &amp; pen scratches
                      </div>
                    </div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={!settings.muted}
                    onClick={() =>
                      worldStore.updateSettings({ muted: !settings.muted })
                    }
                    className={`px-3 py-1.5 rounded-lg text-xs font-sketch-mono border border-[#2a231d] cursor-pointer ${
                      !settings.muted
                        ? 'bg-[#5a2f52] text-[#f8f7f3]'
                        : 'bg-[#e5e2da] text-[#242329]'
                    }`}
                  >
                    {settings.muted ? 'Muted' : 'On'}
                  </button>
                </div>

                <div>
                  <label
                    htmlFor="master-volume-range"
                    className="flex justify-between font-sketch-mono text-[11px] text-[#6b5e51] mb-1"
                  >
                    <span>master volume</span>
                    <span className="tabular-nums text-[#2a231d]">
                      {Math.round(settings.masterVolume * 100)}%
                    </span>
                  </label>
                  <input
                    id="master-volume-range"
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={settings.masterVolume}
                    onChange={(e) =>
                      worldStore.updateSettings({
                        masterVolume: Number(e.target.value),
                      })
                    }
                    className="w-full accent-[#313466]"
                  />
                </div>
              </section>

              {/* Save Backup & Reset */}
              <section className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-2.5">
                <div className="text-sm font-medium text-[#2a231d]">
                  Atelier Save Backup
                </div>
                <p className="font-sketch-mono text-[11px] text-[#6b5e51]">
                  export or restore drawings, toys, memories, diary &amp; wardrobe
                </p>
                <div className="flex gap-2">
                  <button
                    type="button"
                    onClick={handleExport}
                    className="flex-1 py-2 px-3 rounded-xl ink-btn text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                    <span>Export JSON</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    className="flex-1 py-2 px-3 rounded-xl ink-btn text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer"
                  >
                    <Upload className="w-3.5 h-3.5" />
                    <span>Import JSON</span>
                  </button>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="application/json"
                    className="hidden"
                    onChange={handleImportFile}
                  />
                </div>
                {importFeedback && (
                  <p className="font-sketch-mono text-xs text-[#42634c]">
                    {importFeedback}
                  </p>
                )}

                <div className="pt-1.5 space-y-2 border-t border-[#2a231d]/15">
                  <button
                    type="button"
                    onClick={() => {
                      const fresh = createDefaultSettings();
                      worldStore.updateSettings(fresh);
                      setCustomSlugDraft('');
                      setImportFeedback('Settings restored to defaults.');
                    }}
                    className="w-full py-2 px-3 rounded-xl ink-btn text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    <span>Reset Settings to Defaults</span>
                  </button>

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
                        wipe toys, drawings, memories, and diary?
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
                          Yes, Reset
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
              </section>
            </>
          )}
        </div>
      </aside>
    </div>
  );
}

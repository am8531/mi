import { useRef, useState, type ChangeEvent } from 'react';
import {
  Download,
  RotateCcw,
  SlidersHorizontal,
  Upload,
  X,
} from 'lucide-react';
import { worldStore, useWorldStore } from '../store/worldStore';
import { miTuneStore } from '../config/miTuneConfig';
import { createDefaultSettings } from '../utils/saveValidation';
import { miFirstPersonVision } from '../brain/miFirstPersonVision';
import { miNativeSenses } from '../brain/miNativeSenses';
import { miPromptConfig } from '../brain/miPromptConfig';
import { WorldGroundTab } from './settings/WorldGroundTab';
import { CameraFocusTab } from './settings/CameraFocusTab';
import { BrainInferenceTab } from './settings/BrainInferenceTab';
import { MemoryLearningTab } from './settings/MemoryLearningTab';
import { SensesTab } from './settings/SensesTab';
import { BodyAudioTab } from './settings/BodyAudioTab';
import { AvatarCoPlayTab } from './settings/AvatarCoPlayTab';
import { EnginesDevTab } from './settings/EnginesDevTab';
import { PromptTab } from './settings/PromptTab';

type SettingsTab =
  | 'world'
  | 'camera'
  | 'avatar'
  | 'brain'
  | 'memory'
  | 'senses'
  | 'body'
  | 'engines'
  | 'prompt';

const TAB_ITEMS: ReadonlyArray<{ id: SettingsTab; label: string }> = [
  { id: 'world', label: 'World' },
  { id: 'camera', label: 'Camera' },
  { id: 'avatar', label: 'Avatar' },
  { id: 'brain', label: 'Brain' },
  { id: 'memory', label: 'Memory' },
  { id: 'senses', label: 'Senses' },
  { id: 'body', label: 'Body' },
  { id: 'engines', label: 'Engines' },
  { id: 'prompt', label: 'Prompt' },
];

export function SettingsModal() {
  const activeDrawer = useWorldStore((s) => s.activeDrawer);
  if (activeDrawer !== 'settings') return null;
  return <SettingsModalContent />;
}

function SettingsModalContent() {
  const [tab, setTab] = useState<SettingsTab>('world');
  const [confirmResetAll, setConfirmResetAll] = useState(false);
  const [feedback, setFeedback] = useState<string | null>(null);
  const importConfigRef = useRef<HTMLInputElement>(null);

  const handleExportSettings = () => {
    const json = miTuneStore.exportJson();
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `mi-control-settings-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
    setFeedback('Exported Deep Control settings JSON.');
  };

  const handleImportSettings = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const res = miTuneStore.importJson(String(reader.result || ''));
      setFeedback(res.ok ? 'Deep Control settings imported.' : res.error);
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const handleConfirmResetAll = () => {
    miTuneStore.resetAll();
    miPromptConfig.resetToDefault();
    worldStore.updateSettings(createDefaultSettings());
    miFirstPersonVision.setFocusLineEnabled(false);
    miNativeSenses.setLiveEyesEnabled(true);
    setConfirmResetAll(false);
    setFeedback('All settings restored to factory defaults.');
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
        className="w-[min(480px,96vw)] h-full bg-[#f8f7f3] border-l-[1.5px] border-[#242329] shadow-[-10px_0_32px_rgba(24,24,32,0.14)] flex flex-col"
      >
        {/* Header */}
        <div className="flex items-center justify-between px-4 py-3 border-b border-[#242329]/16 shrink-0">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-8 h-8 rounded-lg bg-[#27315A] text-[#FAF8F3] flex items-center justify-center shrink-0">
              <SlidersHorizontal className="w-4 h-4" />
            </div>
            <div className="min-w-0">
              <h2 className="font-sketch-mono text-sm font-semibold text-[#242329] leading-tight truncate">
                deep control center
              </h2>
              <p className="font-sketch-mono text-[10.5px] text-[#6c6a74] truncate">
                world · camera · avatar · brain · memory · senses · body · engines · prompt
              </p>
            </div>
          </div>
          <button
            type="button"
            aria-label="Close Settings"
            data-testid="close-settings-btn"
            onClick={() => worldStore.setActiveDrawer('none')}
            className="min-h-[38px] min-w-[38px] flex items-center justify-center rounded-lg hover:bg-[#e5e2da] cursor-pointer shrink-0"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* 9-Category Scannable Tab Bar (3 clean rows of 3) */}
        <div
          role="tablist"
          aria-label="Deep Control Categories"
          className="grid grid-cols-3 gap-1 p-2 border-b border-[#242329]/16 bg-[#f1efe9] shrink-0"
        >
          {TAB_ITEMS.map(({ id, label }) => {
            const active = tab === id;
            return (
              <button
                key={id}
                type="button"
                role="tab"
                data-testid={`settings-tab-${id}`}
                aria-selected={active}
                onClick={() => setTab(id)}
                className={`py-1.5 px-1 text-[10.5px] font-sketch-mono font-medium rounded-lg transition-colors whitespace-nowrap cursor-pointer border text-center ${
                  active
                    ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                    : 'bg-white/80 text-[#242329] border-[#242329]/15 hover:bg-white'
                }`}
              >
                {label}
              </button>
            );
          })}
        </div>

        {/* Scrollable Category Content */}
        <div className="flex-1 overflow-y-auto sketch-scroll p-3.5">
          {tab === 'world' && <WorldGroundTab />}
          {tab === 'camera' && <CameraFocusTab />}
          {tab === 'avatar' && <AvatarCoPlayTab />}
          {tab === 'brain' && <BrainInferenceTab />}
          {tab === 'memory' && <MemoryLearningTab />}
          {tab === 'senses' && <SensesTab />}
          {tab === 'body' && <BodyAudioTab />}
          {tab === 'engines' && <EnginesDevTab />}
          {tab === 'prompt' && <PromptTab />}
        </div>

        {/* Global Settings Export / Import / Reset All Footer */}
        <div className="px-3.5 py-2.5 border-t border-[#242329]/16 bg-[#f1efe9] space-y-2 shrink-0">
          {feedback && (
            <div
              data-testid="settings-footer-feedback"
              className="font-sketch-mono text-[10.5px] text-[#27315A] bg-white px-2.5 py-1 rounded-lg border border-[#242329]/15"
            >
              {feedback}
            </div>
          )}

          {!confirmResetAll ? (
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                data-testid="settings-export-json-btn"
                onClick={handleExportSettings}
                className="flex-1 py-1.5 px-2 rounded-lg bg-white border border-[#242329]/22 hover:bg-[#ebe7dc] font-sketch-mono text-[10.5px] text-[#242329] flex items-center justify-center gap-1 cursor-pointer"
              >
                <Download className="w-3 h-3" />
                <span>Export JSON</span>
              </button>
              <button
                type="button"
                data-testid="settings-import-json-btn"
                onClick={() => importConfigRef.current?.click()}
                className="flex-1 py-1.5 px-2 rounded-lg bg-white border border-[#242329]/22 hover:bg-[#ebe7dc] font-sketch-mono text-[10.5px] text-[#242329] flex items-center justify-center gap-1 cursor-pointer"
              >
                <Upload className="w-3 h-3" />
                <span>Import JSON</span>
              </button>
              <input
                ref={importConfigRef}
                type="file"
                accept="application/json"
                className="hidden"
                onChange={handleImportSettings}
              />
              <button
                type="button"
                data-testid="settings-reset-all-btn"
                onClick={() => setConfirmResetAll(true)}
                className="py-1.5 px-2.5 rounded-lg border border-[#962f26]/50 bg-white hover:bg-[#fef2f2] font-sketch-mono text-[10.5px] text-[#962f26] flex items-center justify-center gap-1 cursor-pointer shrink-0"
              >
                <RotateCcw className="w-3 h-3" />
                <span>Reset All</span>
              </button>
            </div>
          ) : (
            <div
              data-testid="settings-reset-all-confirm-bar"
              className="flex items-center justify-between gap-2 p-2 rounded-lg bg-[#fef2f2] border border-[#962f26]/40"
            >
              <span className="font-sketch-mono text-[10.5px] text-[#962f26]">
                Reset all 9 categories to default?
              </span>
              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  data-testid="settings-reset-all-yes"
                  onClick={handleConfirmResetAll}
                  className="px-2.5 py-1 rounded-lg bg-[#962f26] text-white font-sketch-mono text-[10.5px] font-medium cursor-pointer"
                >
                  Yes, Reset
                </button>
                <button
                  type="button"
                  data-testid="settings-reset-all-cancel"
                  onClick={() => setConfirmResetAll(false)}
                  className="px-2.5 py-1 rounded-lg bg-white border border-[#242329]/20 font-sketch-mono text-[10.5px] cursor-pointer"
                >
                  Cancel
                </button>
              </div>
            </div>
          )}
        </div>
      </aside>
    </div>
  );
}

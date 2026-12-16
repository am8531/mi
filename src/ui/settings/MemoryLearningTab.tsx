import { Trash2 } from 'lucide-react';
import { miTuneStore, useMiTuneConfig } from '../../config/miTuneConfig';
import { miWorkingMemory, useWorkingMemory } from '../../brain/miWorkingMemory';
import { miCortexRuntime, useCortexSnapshot } from '../../brain/miCortexRuntime';
import {
  CategoryHeader,
  SectionCard,
  TuneSlider,
  TuneToggle,
} from './ControlPrimitives';

const SEVEN_DAYS_MS = 7 * 24 * 60 * 60 * 1000;

export function MemoryLearningTab() {
  const tune = useMiTuneConfig();
  const m = tune.memory;
  const workingMem = useWorkingMemory();
  const cortex = useCortexSnapshot();

  const doodles = cortex.visionTaughtDoodles;
  const now = Date.now();
  const staleDoodles = doodles.filter(
    (d) => now - (d.updatedAt ?? d.createdAt ?? 0) > SEVEN_DAYS_MS,
  );

  return (
    <div className="space-y-3.5">
      <CategoryHeader
        title="Memory & Learning"
        subtitle="Episodic recall, working memory state & taught visual concepts"
        resetTestId="reset-category-memory"
        onReset={() => miTuneStore.resetCategory('memory')}
      />

      {/* Episodic Recall & Deduplication */}
      <SectionCard
        title="Episodic Recall & Storage"
        subtitle="Controls vector similarity recall and diary memory deduplication"
      >
        <TuneSlider
          id="tune-topk-recall"
          testId="slider-topk-recall"
          label="Top-K Memory Recall"
          value={m.topKRecall}
          valueText={`${m.topKRecall} memories`}
          min={1}
          max={10}
          step={1}
          onChange={(v) => miTuneStore.updateParam('memory', 'topKRecall', v)}
        />

        <TuneSlider
          id="tune-dedup-sim"
          label="Dedup Similarity Threshold"
          value={m.dedupSimilarityThreshold}
          valueText={`${Math.round(m.dedupSimilarityThreshold * 100)}%`}
          min={0.65}
          max={0.98}
          step={0.01}
          onChange={(v) =>
            miTuneStore.updateParam('memory', 'dedupSimilarityThreshold', v)
          }
        />

        <TuneSlider
          id="tune-recency-balance"
          label="Recency vs Semantic Balance"
          value={m.recencyVsSemantic}
          valueText={`${Math.round(m.recencyVsSemantic * 100)}% recent`}
          min={0.0}
          max={1.0}
          step={0.05}
          onChange={(v) => miTuneStore.updateParam('memory', 'recencyVsSemantic', v)}
        />

        <TuneToggle
          label="Auto-Save Episodic Memories"
          subtitle="Automatically record notable moments and conversations"
          checked={m.autoSaveEpisodic}
          onToggle={() =>
            miTuneStore.updateParam('memory', 'autoSaveEpisodic', !m.autoSaveEpisodic)
          }
        />
      </SectionCard>

      {/* Live Working Memory Editor */}
      <SectionCard
        title="Live Working Memory Editor"
        subtitle="Inspect or directly edit Mi's active short-term conversational state"
        testId="working-memory-editor"
      >
        <div className="space-y-2.5">
          {(
            [
              ['userName', 'User Name', 'e.g. Alex'],
              ['recentTopic', 'Recent Topic', 'e.g. sketching foxes'],
              ['activeGame', 'Active Game', 'e.g. tic-tac-toe'],
              ['unresolvedPromise', 'Unresolved Promise', 'e.g. draw a star later'],
              ['lastUserMood', 'Detected User Mood', 'e.g. cheerful'],
            ] as const
          ).map(([field, label, placeholder]) => (
            <div key={field} className="space-y-1">
              <label
                htmlFor={`wm-${field}`}
                className="block font-sketch-mono text-[10.5px] text-[#4a4854]"
              >
                {label}
              </label>
              <input
                id={`wm-${field}`}
                data-testid={`wm-input-${field}`}
                type="text"
                value={workingMem[field] ?? ''}
                placeholder={placeholder}
                onChange={(e) => {
                  const raw = e.target.value;
                  miWorkingMemory.patchState({
                    [field]: raw.trim().length > 0 ? raw : null,
                  });
                }}
                className="w-full px-2.5 py-1.5 text-xs font-sketch-mono rounded-lg bg-[#FAF8F3] border border-[#242329]/22 focus:outline-none focus:border-[#27315A]"
              />
            </div>
          ))}
        </div>

        <button
          type="button"
          data-testid="wm-clear-btn"
          onClick={() => miWorkingMemory.reset()}
          className="w-full py-1.5 px-3 rounded-lg border border-[#242329]/22 bg-[#FAF8F3] hover:bg-[#ebe7dc] text-xs font-sketch-mono text-[#242329] cursor-pointer transition-colors"
        >
          Clear Working Memory
        </button>
      </SectionCard>

      {/* Taught Visual Concepts */}
      <SectionCard
        title="Taught Visual Concepts"
        subtitle="Visual recognition threshold and saved doodle/object prototypes"
      >
        <TuneSlider
          id="tune-visual-match"
          label="Visual Match Threshold"
          value={m.visualMatchThreshold}
          valueText={`${Math.round(m.visualMatchThreshold * 100)}%`}
          min={0.3}
          max={0.9}
          step={0.02}
          onChange={(v) =>
            miTuneStore.updateParam('memory', 'visualMatchThreshold', v)
          }
        />

        <div className="flex items-center justify-between gap-2 pt-1">
          <span className="font-sketch-mono text-[10.5px] text-[#4a4854]">
            {doodles.length} taught concept{doodles.length === 1 ? '' : 's'}
          </span>
          {staleDoodles.length > 0 && (
            <button
              type="button"
              onClick={() => {
                for (const d of staleDoodles) {
                  miCortexRuntime.deleteTaughtDoodle(d.id);
                }
              }}
              className="px-2 py-1 rounded-lg border border-[#962f26]/40 text-[#962f26] hover:bg-[#962f26]/10 font-sketch-mono text-[10px] cursor-pointer"
            >
              Clear Stale ({staleDoodles.length})
            </button>
          )}
        </div>

        {doodles.length === 0 ? (
          <p className="font-sketch-mono text-[10.5px] text-[#7c7985] py-2 text-center bg-[#FAF8F3] rounded-lg border border-dashed border-[#242329]/15">
            No taught concepts yet — use Teach Mi to label doodles or objects.
          </p>
        ) : (
          <div className="space-y-1.5 max-h-44 overflow-y-auto sketch-scroll pr-0.5">
            {doodles.map((d) => (
              <div
                key={d.id}
                className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg bg-[#FAF8F3] border border-[#242329]/15"
              >
                <div className="min-w-0">
                  <div className="text-xs font-medium text-[#242329] truncate">
                    {d.label}
                  </div>
                  <div className="font-sketch-mono text-[9.5px] text-[#6c6a74]">
                    {d.sampleCount} sample{d.sampleCount === 1 ? '' : 's'}
                  </div>
                </div>
                <button
                  type="button"
                  aria-label={`Delete taught concept ${d.label}`}
                  onClick={() => miCortexRuntime.deleteTaughtDoodle(d.id)}
                  className="p-1.5 rounded-lg text-[#962f26] hover:bg-[#962f26]/10 cursor-pointer shrink-0"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            ))}
          </div>
        )}
      </SectionCard>
    </div>
  );
}

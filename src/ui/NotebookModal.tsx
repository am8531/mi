import { useEffect, useState, type FormEvent } from 'react';
import { Check, Pencil, Plus, RefreshCw, Settings, Trash2, X } from 'lucide-react';
import { worldStore, useWorldStore } from '../store/worldStore';
import { miCortexRuntime, useCortexSnapshot } from '../brain/miCortexRuntime';
import { useActiveInferenceSnapshot } from '../brain/miActiveInference';
import { miWorldModel } from '../brain/miWorldModel';
import type { StoredWorldMemory } from '../brain/brainStorage';

type NotebookTab = 'memories' | 'diary' | 'sketches' | 'taught';

/**
 * Monochrome paper-and-ink slide-over Notebook Drawer:
 * Inspect Mi's Memories & Learned Rules, read Diary Entries, save/load Sketches,
 * and manage Taught Drawings + Taught World Nicknames/Facts (`Notes -> Taught`).
 */
export function NotebookModal() {
  const activeDrawer = useWorldStore((s) => s.activeDrawer);
  const memories = useWorldStore((s) => s.memories);
  const diary = useWorldStore((s) => s.diary);
  const sketches = useWorldStore((s) => s.sketches);
  const cortex = useCortexSnapshot();
  const activeInf = useActiveInferenceSnapshot();

  const [tab, setTab] = useState<NotebookTab>('memories');
  const [newRule, setNewRule] = useState('');
  const [worldMemories, setWorldMemories] = useState<StoredWorldMemory[]>(() =>
    miWorldModel.getTaughtMemories(),
  );
  const [editingDoodleId, setEditingDoodleId] = useState<string | null>(null);
  const [editingDoodleLabel, setEditingDoodleLabel] = useState('');
  const [editingMemId, setEditingMemId] = useState<string | null>(null);
  const [editingMemText, setEditingMemText] = useState('');
  const [trainStatus, setTrainStatus] = useState<string | null>(null);

  useEffect(() => {
    setWorldMemories(miWorldModel.getTaughtMemories());
    return miWorldModel.subscribe(() => {
      setWorldMemories(miWorldModel.getTaughtMemories());
    });
  }, []);

  if (activeDrawer !== 'notebook') return null;

  const handleAddRule = (e: FormEvent) => {
    e.preventDefault();
    if (!newRule.trim()) return;
    worldStore.addMemory(newRule.trim(), 'rule');
    setNewRule('');
  };

  const handleTrainMemories = () => {
    const res = miCortexRuntime.trainOnAllTaughtMemories();
    setTrainStatus(`Trained ${res.stepsRun} online steps · loss ${res.avgLoss.toFixed(4)}`);
  };

  return (
    <div
      className="fixed inset-0 z-30 flex justify-end bg-[#242329]/25"
      onClick={() => worldStore.setActiveDrawer('none')}
    >
      <aside
        role="dialog"
        aria-label="Notebook"
        data-testid="notebook-drawer"
        onClick={(e) => e.stopPropagation()}
        className="w-[min(430px,94vw)] h-full bg-[#f8f7f3] border-l-[1.5px] border-[#242329] shadow-[-10px_0_32px_rgba(24,24,32,0.14)] flex flex-col"
      >
        {/* Header */}
        <div className="flex items-center justify-between px-4 py-3.5 border-b border-[#242329]/16">
          <div>
            <h2 className="font-sketch-mono text-base font-semibold text-[#242329]">
              notebook
            </h2>
            <p className="font-sketch-mono text-[11px] text-[#6c6a74]">
              memories · diary · sketches · taught
            </p>
          </div>
          <div className="flex items-center gap-1">
            <button
              type="button"
              aria-label="Open Settings"
              onClick={() => worldStore.setActiveDrawer('settings')}
              className="min-h-[38px] px-2.5 flex items-center gap-1 rounded-lg ink-btn text-xs font-medium cursor-pointer"
              title="Open API & World Settings"
            >
              <Settings className="w-3.5 h-3.5" />
              <span>Settings</span>
            </button>
            <button
              type="button"
              aria-label="Close Notebook"
              onClick={() => worldStore.setActiveDrawer('none')}
              className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg hover:bg-[#e5e2da] cursor-pointer"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
        </div>

        {/* Segmented Tab Strip */}
        <div
          role="tablist"
          aria-label="Notebook sections"
          className="grid grid-cols-4 gap-1 p-2 border-b border-[#242329]/16 bg-[#f1efe9]"
        >
          {(
            [
              ['memories', 'Memories'],
              ['diary', 'Diary'],
              ['sketches', 'Sketches'],
              ['taught', 'Taught'],
            ] as [NotebookTab, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              role="tab"
              data-testid={`notebook-tab-${id}`}
              aria-selected={tab === id}
              onClick={() => setTab(id)}
              className={`py-2 px-1 text-xs font-medium rounded-lg transition-colors whitespace-nowrap cursor-pointer ${
                tab === id
                  ? 'bg-[#242329] text-[#f8f7f3]'
                  : 'text-[#242329] hover:bg-white'
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {/* Tab Body */}
        <div className="flex-1 overflow-y-auto sketch-scroll p-4 space-y-4">
          {tab === 'memories' && (
            <>
              <form onSubmit={handleAddRule} className="flex gap-1.5">
                <input
                  type="text"
                  value={newRule}
                  onChange={(e) => setNewRule(e.target.value)}
                  placeholder="teach mi a rule or fact..."
                  aria-label="Teach Mi a new rule or memory"
                  maxLength={180}
                  className="flex-1 min-w-0 px-3 py-2 text-xs font-sketch-mono rounded-lg bg-white border border-[#242329]/45 focus:outline-none"
                />
                <button
                  type="submit"
                  aria-label="Add rule"
                  disabled={!newRule.trim()}
                  className="min-h-[38px] px-3 rounded-lg ink-btn-active text-xs font-medium flex items-center gap-1 disabled:opacity-40 cursor-pointer"
                >
                  <Plus className="w-3.5 h-3.5" />
                  <span>Add</span>
                </button>
              </form>

              <div className="space-y-2">
                {memories.length === 0 ? (
                  <p className="font-sketch-mono text-xs text-[#6c6a74] italic">
                    nothing written down yet.
                  </p>
                ) : (
                  memories.map((mem) => (
                    <div
                      key={mem.id}
                      className="p-3 rounded-lg bg-white border border-[#242329]/22 flex items-start justify-between gap-2"
                    >
                      <div className="min-w-0">
                        <span className="font-sketch-mono text-[10px] text-[#6c6a74] flex items-center gap-1.5 mb-0.5">
                          <span>
                            {mem.kind === 'rule' ? 'learned rule' : 'memory'} ·{' '}
                            {new Date(mem.createdAt).toLocaleDateString()}
                          </span>
                          {(mem.strength ?? 1) > 1 && (
                            <span className="px-1.5 py-0.2 rounded bg-[#eef1fa] text-[#313466] border border-[#313466]/25 text-[9px] font-semibold tabular-nums">
                              ×{mem.strength}
                            </span>
                          )}
                        </span>
                        <p className="font-sketch-mono text-xs text-[#242329] leading-relaxed break-words">
                          {mem.text}
                        </p>
                      </div>
                      <button
                        type="button"
                        aria-label={`Delete memory: ${mem.text}`}
                        onClick={() => worldStore.removeMemory(mem.id)}
                        className="p-1.5 rounded-lg hover:bg-[#e5e2da] text-[#6c6a74] hover:text-[#242329] shrink-0 cursor-pointer"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ))
                )}
              </div>
            </>
          )}

          {tab === 'diary' && (
            <div className="space-y-3">
              {diary.length === 0 ? (
                <p className="font-sketch-mono text-xs text-[#6c6a74] italic">
                  no journal entries yet.
                </p>
              ) : (
                diary.map((entry) => (
                  <article
                    key={entry.id}
                    className="p-3 rounded-lg bg-white border border-[#242329]/22"
                  >
                    <div className="font-sketch-mono text-[10px] text-[#6c6a74] mb-1">
                      {new Date(entry.createdAt).toLocaleTimeString([], {
                        hour: '2-digit',
                        minute: '2-digit',
                      })}{' '}
                      · mood: {entry.mood}
                    </div>
                    <p className="font-sketch-mono text-xs text-[#242329] leading-relaxed">
                      &ldquo;{entry.text}&rdquo;
                    </p>
                  </article>
                ))
              )}
            </div>
          )}

          {tab === 'sketches' && (
            <div className="space-y-3">
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={() => worldStore.saveCurrentSketch('floor')}
                  className="flex-1 py-2 px-3 rounded-lg ink-btn text-xs font-medium cursor-pointer"
                >
                  Save Floor Ink
                </button>
                <button
                  type="button"
                  onClick={() => worldStore.saveCurrentSketch('easel')}
                  className="flex-1 py-2 px-3 rounded-lg ink-btn text-xs font-medium cursor-pointer"
                >
                  Save Easel Canvas
                </button>
              </div>

              {sketches.length === 0 ? (
                <p className="font-sketch-mono text-xs text-[#6c6a74] italic">
                  no saved sketches yet. draw on the floor or easel and save it here.
                </p>
              ) : (
                <div className="grid grid-cols-2 gap-2.5">
                  {sketches.map((sk) => (
                    <div
                      key={sk.id}
                      className="rounded-lg bg-white border border-[#242329]/35 overflow-hidden flex flex-col"
                    >
                      <div className="aspect-square bg-[#FAF8F3] p-2 flex items-center justify-center border-b border-[#242329]/16">
                        <img
                          src={sk.thumbnailDataUrl || sk.dataUrl}
                          alt={sk.title}
                          className={`w-full h-full object-contain ${
                            sk.thumbnailDataUrl ? '' : 'contrast-125'
                          }`}
                        />
                      </div>
                      <div className="p-2 flex flex-col gap-1.5">
                        <span className="font-sketch-mono text-[11px] text-[#242329] truncate">
                          {sk.title}
                        </span>
                        <div className="flex items-center gap-1">
                          <button
                            type="button"
                            onClick={() => {
                              worldStore.loadSavedSketch(sk.id, 'floor');
                              worldStore.setActiveDrawer('none');
                            }}
                            className="flex-1 py-1 text-[10px] font-sketch-mono rounded ink-btn cursor-pointer"
                          >
                            Floor
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              worldStore.loadSavedSketch(sk.id, 'easel');
                              worldStore.setActiveDrawer('none');
                            }}
                            className="flex-1 py-1 text-[10px] font-sketch-mono rounded ink-btn cursor-pointer"
                          >
                            Easel
                          </button>
                          <button
                            type="button"
                            aria-label={`Delete ${sk.title}`}
                            onClick={() => worldStore.deleteSavedSketch(sk.id)}
                            className="p-1 rounded hover:bg-[#e5e2da] text-[#6c6a74] cursor-pointer"
                          >
                            <Trash2 className="w-3 h-3" />
                          </button>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {tab === 'taught' && (
            <div data-testid="notebook-taught-panel" className="space-y-4">
              {/* Train Brain on Taught Memories CTA */}
              <div className="p-3 rounded-lg bg-white border border-[#242329]/25 space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-semibold text-[#242329]">
                      Personal Memory Consolidation
                    </div>
                    <div className="font-sketch-mono text-[10px] text-[#6c6a74]">
                      {cortex.visionTaughtDoodles.length} drawings · {worldMemories.length} nicknames &amp; facts
                    </div>
                  </div>
                  <button
                    type="button"
                    data-testid="train-taught-memories-btn"
                    onClick={handleTrainMemories}
                    className="px-2.5 py-1.5 rounded-lg bg-[#242329] text-[#f8f7f3] hover:bg-[#313466] font-sketch-mono text-[10px] inline-flex items-center gap-1 cursor-pointer shrink-0"
                  >
                    <RefreshCw className="w-3 h-3" />
                    <span>Train Brain on Taught Memories</span>
                  </button>
                </div>
                {trainStatus && (
                  <p className="font-sketch-mono text-[10px] text-[#265c3e]">
                    {trainStatus}
                  </p>
                )}
              </div>

              {/* Taught Drawings Gallery */}
              <section className="space-y-2">
                <h3 className="font-sketch-mono text-[11px] font-semibold text-[#313466] uppercase tracking-wide">
                  Taught Drawings ({cortex.visionTaughtDoodles.length})
                </h3>
                {cortex.visionTaughtDoodles.length === 0 ? (
                  <p className="font-sketch-mono text-xs text-[#6c6a74] italic">
                    draw anything and use the Teach Mi bar (or say &ldquo;that&apos;s a heart&rdquo;) to build Mi&apos;s personal visual library.
                  </p>
                ) : (
                  <div className="grid grid-cols-2 gap-2.5">
                    {cortex.visionTaughtDoodles.map((d) => {
                      const isEditing = editingDoodleId === d.id;
                      return (
                        <div
                          key={d.id}
                          data-testid={`taught-drawing-card-${d.label}`}
                          className="rounded-lg bg-white border border-[#242329]/28 overflow-hidden flex flex-col"
                        >
                          <div className="aspect-square bg-[#f8f7f3] p-2 flex items-center justify-center border-b border-[#242329]/14">
                            {d.thumbnailDataUrl ? (
                              <img
                                src={d.thumbnailDataUrl}
                                alt={d.label}
                                className="w-full h-full object-contain"
                              />
                            ) : (
                              <span className="font-sketch-mono text-[10px] text-[#6c6a74]">
                                {d.label}
                              </span>
                            )}
                          </div>
                          <div className="p-2 space-y-1.5">
                            {isEditing ? (
                              <div className="flex items-center gap-1">
                                <input
                                  type="text"
                                  value={editingDoodleLabel}
                                  onChange={(e) => setEditingDoodleLabel(e.target.value)}
                                  maxLength={24}
                                  className="flex-1 min-w-0 px-1.5 py-0.5 rounded bg-[#f8f7f3] border border-[#242329]/30 font-sketch-mono text-[10px]"
                                />
                                <button
                                  type="button"
                                  aria-label="Save drawing label"
                                  onClick={() => {
                                    if (editingDoodleLabel.trim()) {
                                      miCortexRuntime.renameTaughtDoodle(d.id, editingDoodleLabel);
                                    }
                                    setEditingDoodleId(null);
                                  }}
                                  className="p-1 rounded bg-[#242329] text-white cursor-pointer"
                                >
                                  <Check className="w-3 h-3" />
                                </button>
                              </div>
                            ) : (
                              <div className="flex items-center justify-between gap-1">
                                <div className="min-w-0">
                                  <div className="font-sketch-mono text-[11px] font-semibold text-[#242329] truncate">
                                    {d.label}
                                  </div>
                                  <div className="font-sketch-mono text-[9px] text-[#6c6a74]">
                                    {d.sampleCount ?? 1} {(d.sampleCount ?? 1) === 1 ? 'sample' : 'samples'}
                                  </div>
                                </div>
                                <div className="flex items-center gap-0.5 shrink-0">
                                  <button
                                    type="button"
                                    aria-label={`Edit ${d.label}`}
                                    onClick={() => {
                                      setEditingDoodleId(d.id);
                                      setEditingDoodleLabel(d.label);
                                    }}
                                    className="p-1 rounded hover:bg-[#e5e2da] text-[#43414c] cursor-pointer"
                                  >
                                    <Pencil className="w-3 h-3" />
                                  </button>
                                  <button
                                    type="button"
                                    aria-label={`Delete ${d.label}`}
                                    onClick={() => miCortexRuntime.deleteTaughtDoodle(d.id)}
                                    className="p-1 rounded hover:bg-[#faecea] text-[#8f3636] cursor-pointer"
                                  >
                                    <Trash2 className="w-3 h-3" />
                                  </button>
                                </div>
                              </div>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </section>

              {/* Taught World Nicknames & Facts */}
              <section className="space-y-2">
                <h3 className="font-sketch-mono text-[11px] font-semibold text-[#313466] uppercase tracking-wide">
                  Taught World Nicknames &amp; Facts ({worldMemories.length})
                </h3>
                {worldMemories.length === 0 ? (
                  <p className="font-sketch-mono text-xs text-[#6c6a74] italic">
                    say &ldquo;call the tree Barnaby&rdquo; or &ldquo;remember that I like rain&rdquo; in chat to teach Mi about her world.
                  </p>
                ) : (
                  <div className="space-y-2">
                    {worldMemories.map((mem) => {
                      const isEditing = editingMemId === mem.id;
                      return (
                        <div
                          key={mem.id}
                          data-testid={`taught-world-memory-${mem.id}`}
                          className="p-2.5 rounded-lg bg-white border border-[#242329]/22 flex items-start justify-between gap-2"
                        >
                          <div className="min-w-0 flex-1">
                            <span className="font-sketch-mono text-[9px] text-[#313466] uppercase">
                              {mem.kind === 'nickname'
                                ? `nickname · ${mem.objectId ?? 'world'}`
                                : 'taught fact'}
                            </span>
                            {isEditing ? (
                              <div className="flex items-center gap-1 mt-1">
                                <input
                                  type="text"
                                  value={editingMemText}
                                  onChange={(e) => setEditingMemText(e.target.value)}
                                  className="flex-1 min-w-0 px-2 py-1 rounded bg-[#f8f7f3] border border-[#242329]/30 font-sketch-mono text-[11px]"
                                />
                                <button
                                  type="button"
                                  aria-label="Save memory edit"
                                  onClick={() => {
                                    if (editingMemText.trim()) {
                                      void miWorldModel.updateTaughtMemory(mem.id, {
                                        text: editingMemText.trim(),
                                        ...(mem.kind === 'nickname'
                                          ? { label: editingMemText.trim().slice(0, 32) }
                                          : {}),
                                      });
                                    }
                                    setEditingMemId(null);
                                  }}
                                  className="p-1.5 rounded bg-[#242329] text-white cursor-pointer"
                                >
                                  <Check className="w-3 h-3" />
                                </button>
                              </div>
                            ) : (
                              <p className="font-sketch-mono text-xs text-[#242329] break-words">
                                {mem.text}
                              </p>
                            )}
                          </div>
                          {!isEditing && (
                            <div className="flex items-center gap-0.5 shrink-0">
                              <button
                                type="button"
                                aria-label={`Edit ${mem.text}`}
                                onClick={() => {
                                  setEditingMemId(mem.id);
                                  setEditingMemText(mem.text);
                                }}
                                className="p-1 rounded hover:bg-[#e5e2da] text-[#43414c] cursor-pointer"
                              >
                                <Pencil className="w-3.5 h-3.5" />
                              </button>
                              <button
                                type="button"
                                aria-label={`Delete ${mem.text}`}
                                onClick={() => miWorldModel.deleteTaughtMemory(mem.id)}
                                className="p-1 rounded hover:bg-[#faecea] text-[#8f3636] cursor-pointer"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                              </button>
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </section>

              {/* Learned World Expectations (Active Inference) */}
              <section
                data-testid="notebook-world-expectations"
                className="space-y-2"
              >
                <div className="flex items-center justify-between gap-2">
                  <h3 className="font-sketch-mono text-[11px] font-semibold text-[#313466] uppercase tracking-wide">
                    Learned World Expectations ({activeInf.learnedTargetCount})
                  </h3>
                  <span className="font-sketch-mono text-[9.5px] text-[#6c6a74] tabular-nums">
                    surprise {activeInf.currentSurprisePct}%
                  </span>
                </div>
                {activeInf.expectations.length === 0 ? (
                  <p className="font-sketch-mono text-xs text-[#6c6a74] italic">
                    as Mi glances around her clearing and easel, she builds visual priors for each landmark so changes spark genuine curiosity.
                  </p>
                ) : (
                  <div className="space-y-1.5">
                    {activeInf.expectations.map((exp) => {
                      const statusClass =
                        exp.status === 'surprised'
                          ? 'bg-[#fdf0e8] text-[#a14328] border-[#a14328]/35'
                          : exp.status === 'updating'
                            ? 'bg-[#eef1fa] text-[#313466] border-[#313466]/30'
                            : 'bg-[#ebf5ef] text-[#2d5e43] border-[#2d5e43]/30';
                      return (
                        <div
                          key={exp.target}
                          className="px-2.5 py-2 rounded-lg bg-white border border-[#242329]/20 flex items-center justify-between gap-2"
                        >
                          <div className="min-w-0 flex-1">
                            <div className="font-sketch-mono text-[11px] font-semibold text-[#242329] truncate">
                              {exp.displayName}
                            </div>
                            <div className="font-sketch-mono text-[9.5px] text-[#6c6a74] truncate tabular-nums">
                              {exp.observationCount}{' '}
                              {exp.observationCount === 1 ? 'glance' : 'glances'} · last surprise{' '}
                              {exp.lastSurprisePct}%
                              {exp.lastLabel ? ` · ${exp.lastLabel}` : ''}
                            </div>
                          </div>
                          <span
                            className={`px-1.5 py-0.5 rounded border font-sketch-mono text-[9px] font-medium capitalize shrink-0 ${statusClass}`}
                          >
                            {exp.status}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                )}
              </section>
            </div>
          )}
        </div>
      </aside>
    </div>
  );
}

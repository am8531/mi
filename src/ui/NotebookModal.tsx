import { useState, type FormEvent } from 'react';
import { Plus, Settings, Trash2, X } from 'lucide-react';
import { worldStore, useWorldStore } from '../store/worldStore';

type NotebookTab = 'memories' | 'diary' | 'sketches';

/**
 * Monochrome paper-and-ink slide-over Notebook Drawer:
 * Inspect Pip's Memories & Learned Rules, read Diary Entries, and save/load Sketches.
 */
export function NotebookModal() {
  const activeDrawer = useWorldStore((s) => s.activeDrawer);
  const memories = useWorldStore((s) => s.memories);
  const diary = useWorldStore((s) => s.diary);
  const sketches = useWorldStore((s) => s.sketches);

  const [tab, setTab] = useState<NotebookTab>('memories');
  const [newRule, setNewRule] = useState('');

  if (activeDrawer !== 'notebook') return null;

  const handleAddRule = (e: FormEvent) => {
    e.preventDefault();
    if (!newRule.trim()) return;
    worldStore.addMemory(newRule.trim(), 'rule');
    setNewRule('');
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
        className="w-[min(420px,94vw)] h-full bg-[#f8f7f3] border-l-[1.5px] border-[#242329] shadow-[-10px_0_32px_rgba(24,24,32,0.14)] flex flex-col"
      >
        {/* Header */}
        <div className="flex items-center justify-between px-4 py-3.5 border-b border-[#242329]/16">
          <div>
            <h2 className="font-sketch-mono text-base font-semibold text-[#242329]">
              notebook
            </h2>
            <p className="font-sketch-mono text-[11px] text-[#6c6a74]">
              memories · diary · saved sketches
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
          className="grid grid-cols-3 gap-1 p-2 border-b border-[#242329]/16 bg-[#f1efe9]"
        >
          {(
            [
              ['memories', 'Memories'],
              ['diary', 'Diary'],
              ['sketches', 'Sketches'],
            ] as [NotebookTab, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              role="tab"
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
                        <span className="font-sketch-mono text-[10px] text-[#6c6a74] block mb-0.5">
                          {mem.kind === 'rule' ? 'learned rule' : 'memory'} ·{' '}
                          {new Date(mem.createdAt).toLocaleDateString()}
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
                      <div className="aspect-square bg-[#f8f7f3] p-2 flex items-center justify-center border-b border-[#242329]/16">
                        <img
                          src={sk.dataUrl}
                          alt={sk.title}
                          className="w-full h-full object-contain"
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
        </div>
      </aside>
    </div>
  );
}

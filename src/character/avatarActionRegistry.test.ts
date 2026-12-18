import test from 'node:test';
import assert from 'node:assert/strict';
import {
  AVATAR_ACTION_REGISTRY,
  DEFAULT_PINNED_AVATAR_SHORTCUTS,
  MAX_PINNED_SHORTCUTS,
  clampShortcutScale,
  migratePinnedShortcutsWithHug,
  reorderPinnedShortcut,
  sanitizeAvatarShortcutList,
  sanitizeShortcutAnchor,
  sanitizeShortcutLayout,
  sanitizeShortcutStyle,
  togglePinShortcut,
} from './avatarActionRegistry';
import { sanitizeMiTuneConfig } from '../config/miTuneConfig';

test('AVATAR_ACTION_REGISTRY exposes all 14 actions and default pins include Call Mi, Hug, Wave, Sit, 1st Person, Look', () => {
  assert.equal(AVATAR_ACTION_REGISTRY.length, 14);
  assert.deepEqual(DEFAULT_PINNED_AVATAR_SHORTCUTS, [
    'call_mi',
    'hug',
    'wave',
    'sit',
    'toggle_pov',
    'look_customize',
  ]);
});

test('migratePinnedShortcutsWithHug appends hug once without removing any pre-existing user pins', () => {
  const legacy = ['call_mi', 'wave', 'sit', 'toggle_pov', 'look_customize'] as const;
  const first = migratePinnedShortcutsWithHug(legacy, false);
  assert.equal(first.migrated, true);
  assert.ok(first.list.includes('hug'));
  for (const id of legacy) {
    assert.ok(first.list.includes(id), `Expected preserved pin: ${id}`);
  }

  // If user subsequently unpins hug and hugShortcutMigrated is true, do NOT force it back
  const unpinned = togglePinShortcut(first.list, 'hug');
  assert.ok(!unpinned.includes('hug'));
  const second = migratePinnedShortcutsWithHug(unpinned, true);
  assert.ok(!second.list.includes('hug'));
});

test('togglePinShortcut enforces 0..8 bounds and reorderPinnedShortcut swaps cleanly', () => {
  let list = [...DEFAULT_PINNED_AVATAR_SHORTCUTS];
  list = togglePinShortcut(list, 'follow_me');
  list = togglePinShortcut(list, 'clap');
  assert.equal(list.length, MAX_PINNED_SHORTCUTS);

  // Adding a 9th pin is ignored cleanly
  const over = togglePinShortcut(list, 'spin');
  assert.equal(over.length, MAX_PINNED_SHORTCUTS);
  assert.ok(!over.includes('spin'));

  // Reordering works in both directions
  const movedUp = reorderPinnedShortcut(list, 'hug', -1);
  assert.equal(movedUp[0], 'hug');
  assert.equal(movedUp[1], 'call_mi');

  const movedDown = reorderPinnedShortcut(movedUp, 'hug', 1);
  assert.equal(movedDown[0], 'call_mi');
  assert.equal(movedDown[1], 'hug');

  // Can unpin all the way down to 0
  let empty = [...DEFAULT_PINNED_AVATAR_SHORTCUTS];
  for (const id of DEFAULT_PINNED_AVATAR_SHORTCUTS) {
    empty = togglePinShortcut(empty, id);
  }
  assert.equal(empty.length, 0);
});

test('sanitizeMiTuneConfig migrates legacy pinnedShortcuts with hug and clamps layout/anchor/style/scale', () => {
  const clean = sanitizeMiTuneConfig({
    avatar: {
      pinnedShortcuts: ['call_mi', 'wave', 'sit'],
      shortcutLayout: 'grid2',
      shortcutAnchor: 'left_edge',
      shortcutStyle: 'compact',
      shortcutScale: 1.5,
    },
  });
  assert.ok(clean.avatar.pinnedShortcuts.includes('hug'));
  assert.ok(clean.avatar.pinnedShortcuts.includes('call_mi'));
  assert.ok(clean.avatar.pinnedShortcuts.includes('wave'));
  assert.ok(clean.avatar.pinnedShortcuts.includes('sit'));
  assert.equal(clean.avatar.hugShortcutMigrated, true);
  assert.equal(clean.avatar.shortcutLayout, 'grid2');
  assert.equal(clean.avatar.shortcutAnchor, 'left_edge');
  assert.equal(clean.avatar.shortcutStyle, 'compact');
  assert.equal(clean.avatar.shortcutScale, 1.2);

  assert.equal(clampShortcutScale(0.5), 0.85);
  assert.equal(sanitizeShortcutLayout('invalid'), 'row');
  assert.equal(sanitizeShortcutAnchor('invalid'), 'bottom_right');
  assert.equal(sanitizeShortcutStyle('invalid'), 'icon_text');
  assert.deepEqual(sanitizeAvatarShortcutList(['hug', 'bogus', 'hug', 'wave']), ['hug', 'wave']);
});

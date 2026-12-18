import test from 'node:test';
import assert from 'node:assert/strict';
import {
  AVATAR_ACTION_REGISTRY,
  DEFAULT_PINNED_AVATAR_SHORTCUTS,
  MAX_PINNED_SHORTCUTS,
  VALID_SHORTCUT_ANCHORS,
  VALID_SHORTCUT_LAYOUTS,
  VALID_SHORTCUT_STYLES,
  clampShortcutOffset,
  clampShortcutOpacity,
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

test('AVATAR_ACTION_REGISTRY exposes all 17 Mi interactions and preserves default pins', () => {
  assert.equal(AVATAR_ACTION_REGISTRY.length, 17);
  assert.deepEqual(DEFAULT_PINNED_AVATAR_SHORTCUTS, [
    'call_mi',
    'hug',
    'wave',
    'sit',
    'toggle_pov',
    'look_customize',
  ]);
  for (const required of ['pet_head', 'draw_here', 'pass_ball', 'compliment'] as const) {
    assert.ok(
      AVATAR_ACTION_REGISTRY.some((a) => a.id === required),
      `missing interaction ${required}`,
    );
  }
  assert.equal(VALID_SHORTCUT_LAYOUTS.length, 4);
  assert.equal(VALID_SHORTCUT_ANCHORS.length, 7);
  assert.equal(VALID_SHORTCUT_STYLES.length, 3);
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

test('togglePinShortcut enforces 0..10 bounds and reorderPinnedShortcut swaps cleanly', () => {
  let list = [...DEFAULT_PINNED_AVATAR_SHORTCUTS];
  list = togglePinShortcut(list, 'follow_me');
  list = togglePinShortcut(list, 'pet_head');
  list = togglePinShortcut(list, 'draw_here');
  list = togglePinShortcut(list, 'pass_ball');
  assert.equal(list.length, MAX_PINNED_SHORTCUTS);
  assert.equal(MAX_PINNED_SHORTCUTS, 10);

  // Adding an 11th pin is ignored cleanly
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

test('sanitizeMiTuneConfig migrates legacy aliases (ask_draw, compact) and clamps layout/anchor/style/scale/opacity/offsets', () => {
  const clean = sanitizeMiTuneConfig({
    avatar: {
      pinnedShortcuts: ['call_mi', 'wave', 'ask_draw'],
      shortcutLayout: 'dock',
      shortcutAnchor: 'bottom_center',
      shortcutStyle: 'compact' as unknown as 'text_pills',
      shortcutScale: 1.5,
      shortcutOpacity: 0.2,
      shortcutOffsetX: 999,
      shortcutOffsetY: -999,
      showInteractionBarWhenAvatarOff: false,
    },
  });
  assert.ok(clean.avatar.pinnedShortcuts.includes('hug'));
  assert.ok(clean.avatar.pinnedShortcuts.includes('draw_here'));
  assert.equal(clean.avatar.hugShortcutMigrated, true);
  assert.equal(clean.avatar.shortcutLayout, 'dock');
  assert.equal(clean.avatar.shortcutAnchor, 'bottom_center');
  assert.equal(clean.avatar.shortcutStyle, 'text_pills');
  assert.equal(clean.avatar.shortcutScale, 1.25);
  assert.equal(clean.avatar.shortcutOpacity, 0.65);
  assert.equal(clean.avatar.shortcutOffsetX, 240);
  assert.equal(clean.avatar.shortcutOffsetY, -240);
  assert.equal(clean.avatar.showInteractionBarWhenAvatarOff, false);

  assert.equal(clampShortcutScale(0.5), 0.8);
  assert.equal(clampShortcutOpacity(1.4), 1.0);
  assert.equal(clampShortcutOffset(42.6), 43);
  assert.equal(sanitizeShortcutLayout('invalid'), 'row');
  assert.equal(sanitizeShortcutAnchor('invalid'), 'bottom_right');
  assert.equal(sanitizeShortcutStyle('invalid'), 'icon_text');
  assert.deepEqual(sanitizeAvatarShortcutList(['hug', 'ask_draw', 'bogus', 'hug', 'wave']), [
    'hug',
    'draw_here',
    'wave',
  ]);
});

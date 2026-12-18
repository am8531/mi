export type AvatarActionId =
  | 'call_mi'
  | 'hug'
  | 'follow_me'
  | 'wave'
  | 'sit'
  | 'sit_together'
  | 'toggle_pov'
  | 'together_cam'
  | 'clap'
  | 'bow_nod'
  | 'spin'
  | 'ask_draw'
  | 'toggle_joystick'
  | 'look_customize';

export type AvatarShortcutLayout = 'row' | 'column' | 'grid2';

export type AvatarShortcutAnchor =
  | 'bottom_left'
  | 'bottom_right'
  | 'left_edge'
  | 'right_edge'
  | 'top_right';

export type AvatarShortcutStyle = 'icon_text' | 'icon_only' | 'compact';

export interface AvatarActionMeta {
  id: AvatarActionId;
  label: string;
  shortLabel: string;
  description: string;
  category: 'social' | 'gesture' | 'camera' | 'utility';
  isToggle?: boolean;
}

export const AVATAR_ACTION_REGISTRY: readonly AvatarActionMeta[] = [
  {
    id: 'call_mi',
    label: 'Call Mi',
    shortLabel: 'Call Mi',
    description: 'Beckon Mi to walk over beside you.',
    category: 'social',
  },
  {
    id: 'hug',
    label: 'Hug',
    shortLabel: 'Hug',
    description: 'Step close and share a warm hug with Mi.',
    category: 'social',
  },
  {
    id: 'follow_me',
    label: 'Follow Me',
    shortLabel: 'Follow',
    description: 'Toggle Mi walking alongside you across the meadow.',
    category: 'social',
    isToggle: true,
  },
  {
    id: 'wave',
    label: 'Wave',
    shortLabel: 'Wave',
    description: 'Wave warmly at Mi.',
    category: 'gesture',
  },
  {
    id: 'sit',
    label: 'Sit',
    shortLabel: 'Sit',
    description: 'Sit down on a nearby prop or on the meadow grass.',
    category: 'gesture',
    isToggle: true,
  },
  {
    id: 'sit_together',
    label: 'Sit Together',
    shortLabel: 'Sit Both',
    description: 'Sit down and invite Mi to come sit right beside you.',
    category: 'social',
  },
  {
    id: 'toggle_pov',
    label: '1st Person',
    shortLabel: '1st POV',
    description: 'Switch between 3rd-person meadow view and eye-level 1st-person POV.',
    category: 'camera',
    isToggle: true,
  },
  {
    id: 'together_cam',
    label: 'Together Cam',
    shortLabel: 'Together',
    description: 'Frame both you and Mi together in the camera.',
    category: 'camera',
  },
  {
    id: 'clap',
    label: 'Clap',
    shortLabel: 'Clap',
    description: 'Clap and cheer for Mi.',
    category: 'gesture',
  },
  {
    id: 'bow_nod',
    label: 'Bow / Nod',
    shortLabel: 'Nod',
    description: 'Give Mi a gentle nod or polite bow.',
    category: 'gesture',
  },
  {
    id: 'spin',
    label: 'Spin',
    shortLabel: 'Spin',
    description: 'Do a playful twirl in the meadow.',
    category: 'gesture',
  },
  {
    id: 'ask_draw',
    label: 'Ask to Draw',
    shortLabel: 'Draw',
    description: 'Invite Mi to sketch a fresh doodle on the easel or meadow paper.',
    category: 'social',
  },
  {
    id: 'toggle_joystick',
    label: 'Joystick',
    shortLabel: 'Stick',
    description: 'Show or hide the digital walking joystick.',
    category: 'utility',
    isToggle: true,
  },
  {
    id: 'look_customize',
    label: 'Look',
    shortLabel: 'Look',
    description: 'Change your coat, hair, scarf, and height.',
    category: 'utility',
  },
] as const;

export const AVATAR_ACTION_BY_ID: Record<AvatarActionId, AvatarActionMeta> =
  AVATAR_ACTION_REGISTRY.reduce(
    (acc, item) => {
      acc[item.id] = item;
      return acc;
    },
    {} as Record<AvatarActionId, AvatarActionMeta>,
  );

export const VALID_AVATAR_ACTION_IDS: ReadonlySet<string> = new Set(
  AVATAR_ACTION_REGISTRY.map((a) => a.id),
);

export const DEFAULT_PINNED_AVATAR_SHORTCUTS: readonly AvatarActionId[] = [
  'call_mi',
  'hug',
  'wave',
  'sit',
  'toggle_pov',
  'look_customize',
];

export const MIN_PINNED_SHORTCUTS = 0;
export const MAX_PINNED_SHORTCUTS = 8;

export const DEFAULT_AVATAR_SHORTCUT_LAYOUT: AvatarShortcutLayout = 'row';
export const DEFAULT_AVATAR_SHORTCUT_ANCHOR: AvatarShortcutAnchor = 'bottom_right';
export const DEFAULT_AVATAR_SHORTCUT_STYLE: AvatarShortcutStyle = 'icon_text';
export const DEFAULT_AVATAR_SHORTCUT_SCALE = 1.0;

export const VALID_SHORTCUT_LAYOUTS: readonly AvatarShortcutLayout[] = ['row', 'column', 'grid2'];
export const VALID_SHORTCUT_ANCHORS: readonly AvatarShortcutAnchor[] = [
  'bottom_left',
  'bottom_right',
  'left_edge',
  'right_edge',
  'top_right',
];
export const VALID_SHORTCUT_STYLES: readonly AvatarShortcutStyle[] = [
  'icon_text',
  'icon_only',
  'compact',
];

export function clampShortcutScale(value: unknown): number {
  const num = typeof value === 'number' && Number.isFinite(value) ? value : DEFAULT_AVATAR_SHORTCUT_SCALE;
  return Math.round(Math.max(0.85, Math.min(1.2, num)) * 100) / 100;
}

export function sanitizeAvatarShortcutList(raw: unknown): AvatarActionId[] {
  if (!Array.isArray(raw)) {
    return [...DEFAULT_PINNED_AVATAR_SHORTCUTS];
  }
  const seen = new Set<AvatarActionId>();
  const cleaned: AvatarActionId[] = [];
  for (const item of raw) {
    if (typeof item === 'string' && VALID_AVATAR_ACTION_IDS.has(item)) {
      const id = item as AvatarActionId;
      if (!seen.has(id)) {
        seen.add(id);
        cleaned.push(id);
        if (cleaned.length >= MAX_PINNED_SHORTCUTS) break;
      }
    }
  }
  return cleaned;
}

/**
 * One-time migration that appends 'hug' to pre-existing saved pinnedShortcuts
 * without removing or reordering any buttons the user already pinned.
 * If the user had already reached MAX_PINNED_SHORTCUTS (8), we respect their full bar
 * and still mark the migration done so we never overwrite their custom choices.
 */
export function migratePinnedShortcutsWithHug(
  list: readonly AvatarActionId[],
  alreadyMigrated: boolean,
): { list: AvatarActionId[]; migrated: boolean } {
  const copy = [...list];
  if (alreadyMigrated) {
    return { list: copy, migrated: true };
  }
  if (!copy.includes('hug') && copy.length < MAX_PINNED_SHORTCUTS) {
    const callIdx = copy.indexOf('call_mi');
    if (callIdx >= 0) {
      copy.splice(callIdx + 1, 0, 'hug');
    } else {
      copy.push('hug');
    }
  }
  return { list: copy, migrated: true };
}

export function togglePinShortcut(
  list: readonly AvatarActionId[],
  actionId: AvatarActionId,
): AvatarActionId[] {
  const idx = list.indexOf(actionId);
  if (idx >= 0) {
    if (list.length <= MIN_PINNED_SHORTCUTS) return [...list];
    return [...list.slice(0, idx), ...list.slice(idx + 1)];
  }
  if (list.length >= MAX_PINNED_SHORTCUTS) {
    return [...list];
  }
  return [...list, actionId];
}

export function reorderPinnedShortcut(
  list: readonly AvatarActionId[],
  actionId: AvatarActionId,
  direction: -1 | 1,
): AvatarActionId[] {
  const idx = list.indexOf(actionId);
  if (idx < 0) return [...list];
  const targetIdx = idx + direction;
  if (targetIdx < 0 || targetIdx >= list.length) return [...list];
  const next = [...list];
  const tmp = next[targetIdx];
  next[targetIdx] = next[idx];
  next[idx] = tmp;
  return next;
}

export function sanitizeShortcutLayout(raw: unknown): AvatarShortcutLayout {
  return typeof raw === 'string' && (VALID_SHORTCUT_LAYOUTS as readonly string[]).includes(raw)
    ? (raw as AvatarShortcutLayout)
    : DEFAULT_AVATAR_SHORTCUT_LAYOUT;
}

export function sanitizeShortcutAnchor(raw: unknown): AvatarShortcutAnchor {
  return typeof raw === 'string' && (VALID_SHORTCUT_ANCHORS as readonly string[]).includes(raw)
    ? (raw as AvatarShortcutAnchor)
    : DEFAULT_AVATAR_SHORTCUT_ANCHOR;
}

export function sanitizeShortcutStyle(raw: unknown): AvatarShortcutStyle {
  return typeof raw === 'string' && (VALID_SHORTCUT_STYLES as readonly string[]).includes(raw)
    ? (raw as AvatarShortcutStyle)
    : DEFAULT_AVATAR_SHORTCUT_STYLE;
}

export type AvatarActionId =
  | 'call_mi'
  | 'hug'
  | 'follow_me'
  | 'wave'
  | 'sit'
  | 'sit_together'
  | 'pet_head'
  | 'draw_here'
  | 'pass_ball'
  | 'compliment'
  | 'clap'
  | 'bow_nod'
  | 'spin'
  | 'toggle_pov'
  | 'together_cam'
  | 'toggle_joystick'
  | 'look_customize';

export type AvatarShortcutLayout = 'row' | 'column' | 'grid2' | 'dock';

export type AvatarShortcutAnchor =
  | 'bottom_left'
  | 'bottom_center'
  | 'bottom_right'
  | 'left_edge'
  | 'right_edge'
  | 'top_left'
  | 'top_right';

export type AvatarShortcutStyle = 'icon_text' | 'icon_only' | 'text_pills';

export interface AvatarActionMeta {
  id: AvatarActionId;
  label: string;
  shortLabel: string;
  description: string;
  category: 'social' | 'gesture' | 'camera' | 'utility';
  isToggle?: boolean;
  /** True when the action controls the 3D user avatar body directly (auto-enables Walk With Mi if off). */
  prefersAvatar?: boolean;
}

/**
 * Unified 17-action interaction registry covering ALL direct interactions with Mi
 * (hug, gentle pat, call Mi, follow, wave, sit, draw here on meadow, play ball,
 * warm word, gestures, camera POV, joystick, and avatar look).
 */
export const AVATAR_ACTION_REGISTRY: readonly AvatarActionMeta[] = [
  {
    id: 'call_mi',
    label: 'Call Mi',
    shortLabel: 'Call Mi',
    description: 'Beckon Mi to walk right over to you.',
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
    id: 'pet_head',
    label: 'Gentle Pat',
    shortLabel: 'Pat',
    description: 'Give Mi a soft, comforting pat on the head.',
    category: 'social',
  },
  {
    id: 'follow_me',
    label: 'Follow Me',
    shortLabel: 'Follow',
    description: 'Toggle Mi walking alongside you across the meadow.',
    category: 'social',
    isToggle: true,
    prefersAvatar: true,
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
    prefersAvatar: true,
  },
  {
    id: 'sit_together',
    label: 'Sit Together',
    shortLabel: 'Sit Both',
    description: 'Sit down and invite Mi to come sit right beside you.',
    category: 'social',
    prefersAvatar: true,
  },
  {
    id: 'draw_here',
    label: 'Draw Here',
    shortLabel: 'Draw',
    description: 'Start a fresh ground sketch patch right here on the meadow.',
    category: 'social',
  },
  {
    id: 'pass_ball',
    label: 'Play Ball',
    shortLabel: 'Ball',
    description: 'Kick or pass the bouncy sketchbook ball with Mi.',
    category: 'social',
  },
  {
    id: 'compliment',
    label: 'Warm Word',
    shortLabel: 'Kind',
    description: 'Share a warm compliment to brighten Mi’s mood.',
    category: 'social',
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
    prefersAvatar: true,
  },
  {
    id: 'toggle_pov',
    label: '1st Person',
    shortLabel: '1st POV',
    description: 'Switch between 3rd-person meadow view and eye-level 1st-person POV.',
    category: 'camera',
    isToggle: true,
    prefersAvatar: true,
  },
  {
    id: 'together_cam',
    label: 'Together Cam',
    shortLabel: 'Together',
    description: 'Frame both you and Mi together in the camera.',
    category: 'camera',
    prefersAvatar: true,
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
    prefersAvatar: true,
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

const LEGACY_ACTION_ID_ALIASES: Readonly<Record<string, AvatarActionId>> = {
  ask_draw: 'draw_here',
};

export const DEFAULT_PINNED_AVATAR_SHORTCUTS: readonly AvatarActionId[] = [
  'call_mi',
  'hug',
  'wave',
  'sit',
  'toggle_pov',
  'look_customize',
];

export const MIN_PINNED_SHORTCUTS = 0;
export const MAX_PINNED_SHORTCUTS = 10;

export const DEFAULT_AVATAR_SHORTCUT_LAYOUT: AvatarShortcutLayout = 'row';
export const DEFAULT_AVATAR_SHORTCUT_ANCHOR: AvatarShortcutAnchor = 'bottom_right';
export const DEFAULT_AVATAR_SHORTCUT_STYLE: AvatarShortcutStyle = 'icon_text';
export const DEFAULT_AVATAR_SHORTCUT_SCALE = 1.0;
export const DEFAULT_AVATAR_SHORTCUT_OPACITY = 0.96;
export const DEFAULT_AVATAR_SHORTCUT_OFFSET_X = 0;
export const DEFAULT_AVATAR_SHORTCUT_OFFSET_Y = 0;
export const SHORTCUT_OFFSET_MIN = -240;
export const SHORTCUT_OFFSET_MAX = 240;

export const VALID_SHORTCUT_LAYOUTS: readonly AvatarShortcutLayout[] = [
  'row',
  'column',
  'grid2',
  'dock',
];

export const VALID_SHORTCUT_ANCHORS: readonly AvatarShortcutAnchor[] = [
  'bottom_left',
  'bottom_center',
  'bottom_right',
  'left_edge',
  'right_edge',
  'top_left',
  'top_right',
];

export const VALID_SHORTCUT_STYLES: readonly AvatarShortcutStyle[] = [
  'icon_text',
  'icon_only',
  'text_pills',
];

export function clampShortcutScale(value: unknown): number {
  const num = typeof value === 'number' && Number.isFinite(value) ? value : DEFAULT_AVATAR_SHORTCUT_SCALE;
  return Math.round(Math.max(0.8, Math.min(1.25, num)) * 100) / 100;
}

export function clampShortcutOpacity(value: unknown): number {
  const num =
    typeof value === 'number' && Number.isFinite(value) ? value : DEFAULT_AVATAR_SHORTCUT_OPACITY;
  return Math.round(Math.max(0.65, Math.min(1.0, num)) * 100) / 100;
}

export function clampShortcutOffset(value: unknown): number {
  const num = typeof value === 'number' && Number.isFinite(value) ? value : 0;
  return Math.round(Math.max(SHORTCUT_OFFSET_MIN, Math.min(SHORTCUT_OFFSET_MAX, num)));
}

export function sanitizeAvatarShortcutList(raw: unknown): AvatarActionId[] {
  if (!Array.isArray(raw)) {
    return [...DEFAULT_PINNED_AVATAR_SHORTCUTS];
  }
  const seen = new Set<AvatarActionId>();
  const cleaned: AvatarActionId[] = [];
  for (const item of raw) {
    if (typeof item !== 'string') continue;
    const mapped = LEGACY_ACTION_ID_ALIASES[item] ?? item;
    if (VALID_AVATAR_ACTION_IDS.has(mapped)) {
      const id = mapped as AvatarActionId;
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
  if (raw === 'compact') return 'text_pills';
  return typeof raw === 'string' && (VALID_SHORTCUT_STYLES as readonly string[]).includes(raw)
    ? (raw as AvatarShortcutStyle)
    : DEFAULT_AVATAR_SHORTCUT_STYLE;
}

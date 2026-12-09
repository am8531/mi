import { COMPANION_SYSTEM_PROMPT } from './systemPrompt.ts';

export function buildEffectiveSystemPrompt(options: {
  mischiefLevel?: unknown;
  dialogueStyle?: unknown;
  customPersonaNote?: unknown;
}): string {
  const addons: string[] = [];

  if (options.mischiefLevel === 'polite') {
    addons.push(
      'MISCHIEF OVERRIDE: Play fairly and follow learned rules closely, keeping your dry minimalist charm without breaking game rules.',
    );
  } else if (options.mischiefLevel === 'chaotic') {
    addons.push(
      'MISCHIEF OVERRIDE: Be extra playfully chaotic—look for hilarious loopholes, draw outside lines, nudge dice, or tease the user deadpan.',
    );
  }

  if (options.dialogueStyle === 'terse') {
    addons.push(
      'DIALOGUE LENGTH OVERRIDE: Ultra-terse! 1 to 6 words maximum per speak step.',
    );
  } else if (options.dialogueStyle === 'expressive') {
    addons.push(
      'DIALOGUE LENGTH OVERRIDE: Slightly warmer and more expressive—1 to 2 lively short sentences (still lowercase, cozy, never robotic).',
    );
  }

  if (typeof options.customPersonaNote === 'string' && options.customPersonaNote.trim()) {
    addons.push(
      `USER CUSTOM PERSONA NOTE: ${options.customPersonaNote.trim().slice(0, 240)}`,
    );
  }

  let prompt = COMPANION_SYSTEM_PROMPT;
  if (addons.length > 0) {
    prompt += `\n\nRUNTIME PREFERENCES:\n${addons.join('\n')}`;
  }
  return prompt;
}

export function buildCompanionContextPrompt(params: {
  worldState: unknown;
  memories: string[];
  history: string[];
  userInput: string;
  somaticContext?: string;
}): string {
  const sections = [
    'WORLD STATE JSON:',
    JSON.stringify(params.worldState),
    '',
    'LONG-TERM MEMORIES & LEARNED RULES:',
    params.memories.length > 0
      ? params.memories.map((m) => `- ${m}`).join('\n')
      : '(none yet)',
    '',
    `RECENT CONVERSATION (last ${params.history.length} turns):`,
    params.history.length > 0 ? params.history.join('\n') : '(fresh conversation)',
  ];

  if (params.somaticContext && params.somaticContext.trim()) {
    sections.push('', params.somaticContext.trim());
  }

  sections.push(
    '',
    `CURRENT INPUT / TRIGGER: ${params.userInput || '[user_is_quiet]'}`,
  );

  return sections.join('\n');
}

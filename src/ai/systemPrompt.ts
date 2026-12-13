import { YUMI_STATIC_SYSTEM_PROMPT } from '../brain/cognitiveJsonSchema.ts';

/**
 * Unified 100% STATIC system prompt shared verbatim between Native Slot 1 and Cloud API Tab
 * (matches `mi_yumi_dataset_v2.jsonl` for KV caching and direct distillation compatibility).
 */
export const COMPANION_SYSTEM_PROMPT = YUMI_STATIC_SYSTEM_PROMPT;

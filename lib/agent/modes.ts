export type AgentModeId =
  | 'agent'
  | 'editor'
  | 'reference'
  | 'motion'
  | 'script'
  | 'sound'
  | 'plan';

export interface AgentModeDef {
  id: AgentModeId;
  handle: `@${AgentModeId}`;
  shortLabel: string;
  label: string;
  summary: string;
  example: string;
}

export const AGENT_MODES: readonly AgentModeDef[] = [
  {
    id: 'agent',
    handle: '@agent',
    shortLabel: 'Agent',
    label: 'Auto — let the AI pick',
    summary: 'Automatically chooses editing, motion graphics, or conversation.',
    example: '@agent Turn these product photos and voiceover into a 45s promo.',
  },
  {
    id: 'editor',
    handle: '@editor',
    shortLabel: 'Editor',
    label: 'Edit my clips — cut, sync voiceover, color, export',
    summary: 'Cuts uploaded clips and photos, syncs audio, grades, and exports MP4.',
    example: '@editor Cut these clips to my voiceover and add subtle captions.',
  },
  {
    id: 'reference',
    handle: '@reference',
    shortLabel: 'Reference',
    label: "Study style — inspect this clip or image, don't build yet",
    summary: 'Analyzes pacing, color, and style for later without rendering anything.',
    example: '@reference Study the pacing and color tone of this clip for my next video.',
  },
  {
    id: 'motion',
    handle: '@motion',
    shortLabel: 'Motion',
    label: '2D motion — animated titles, shapes, charts',
    summary: 'Builds an animated motion-graphics scene from scratch.',
    example: '@motion 15s product launch title sequence with kinetic typography.',
  },
  {
    id: 'script',
    handle: '@script',
    shortLabel: 'Script',
    label: 'Script & timing — write voiceover or check duration',
    summary: 'Writes or refines voiceover scripts and estimates real spoken duration.',
    example: '@script Write a 60s Bengali voiceover script for a coffee brand reel.',
  },
  {
    id: 'sound',
    handle: '@sound',
    shortLabel: 'Sound',
    label: 'Audio & voice — add music, voiceover sync, or mute',
    summary: 'Adjusts voiceover sync, background music ducking, or muting on your edit.',
    example: '@sound Lower the background music and sync cuts tightly to my voice.',
  },
  {
    id: 'plan',
    handle: '@plan',
    shortLabel: 'Plan',
    label: "Plan only — show scene plan, don't build",
    summary: 'Creates a clear scene-by-scene plan card for approval before rendering.',
    example: '@plan Outline a 90s explainer video structure before generating anything.',
  },
] as const;

const MODE_MAP: Readonly<Record<AgentModeId, AgentModeDef>> = {
  agent: AGENT_MODES[0],
  editor: AGENT_MODES[1],
  reference: AGENT_MODES[2],
  motion: AGENT_MODES[3],
  script: AGENT_MODES[4],
  sound: AGENT_MODES[5],
  plan: AGENT_MODES[6],
};

export function isAgentModeId(value: string): value is AgentModeId {
  return value in MODE_MAP;
}

export function getModeDef(id: AgentModeId): AgentModeDef {
  return MODE_MAP[id];
}

export function formatModeTag(id: AgentModeId): string {
  return MODE_MAP[id].handle;
}

export function filterAgentModes(query: string): AgentModeDef[] {
  const q = query.trim().toLowerCase().replace(/^@/, '');
  if (!q) return [...AGENT_MODES];
  return AGENT_MODES.filter(
    (m) =>
      m.id.includes(q) ||
      m.shortLabel.toLowerCase().includes(q) ||
      m.label.toLowerCase().includes(q),
  );
}

/**
 * Extracts a leading `@mode` prefix typed directly in the message text
 * (e.g. `@editor cut these clips` -> `{ mode: 'editor', cleanText: 'cut these clips' }`).
 */
export function parseModePrefix(text: string): {
  mode: AgentModeId | undefined;
  cleanText: string;
} {
  const trimmed = text.trim();
  const match = trimmed.match(/^@([a-z]+)(?:\s+([\s\S]*))?$/i);
  if (!match) {
    return { mode: undefined, cleanText: text };
  }
  const candidate = match[1].toLowerCase();
  if (!isAgentModeId(candidate)) {
    return { mode: undefined, cleanText: text };
  }
  return {
    mode: candidate,
    cleanText: (match[2] ?? '').trim(),
  };
}

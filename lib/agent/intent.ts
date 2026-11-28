import { formatClockDuration } from '@/lib/agent/duration';
import { routeTurn } from '@/lib/agent/media-router';
import type { AgentModeId } from '@/lib/agent/modes';
import {
  buildThinkingConfig,
  isAbortError,
  type GeminiStatusEvent,
} from '@/lib/ai/gemini-client';
import { callGeminiWithPolicy } from '@/lib/ai/gemini-policy';
import { extractJsonFromText } from '@/lib/ai/plan-schema';
import {
  isKitVideoMessage,
  isLegacyVideoMessage,
  isMediaVideoMessage,
  type AwaitingAssetKind,
  type ChatMessage,
  type MediaKind,
  type MediaRole,
  type Plan,
  type ProjectBrief,
} from '@/lib/types';

export const BUILD_INTENT_PATTERNS: readonly string[] = [
  'make a video',
  'build it',
  'build the video',
  'build',
  'go',
  'go ahead',
  'ok',
  'yes',
  'yes, build',
  'start',
  'create it',
  'do it',
  'create video',
  'create the video',
  'build now',
  "let's build",
  'lets build',
  "let's go",
  'lets go',
  'make it',
  'make the video',
  'run it',
  'execute',
  'proceed',
  'confirm',
  'approve',
  'done',
  'perfect',
  'great',
  'sounds good',
  "that's good",
  'thats good',
  'looks good',
  'বানাও',
  'শুরু করো',
  'চালাও',
  'ঠিক আছে',
  'হ্যাঁ',
  'করো',
  'করে দাও',
  'তৈরি করো',
  'শুরু',
  'এগিয়ে যাও',
  'ঠিক',
  'বানিয়ে দাও',
  'হয়ে গেলো',
  'ভালো',
  'ওকে',
];

const BUILD_INTENT_SET = new Set<string>(BUILD_INTENT_PATTERNS);

const BUILD_INTENT_PREFIX_SET = new Set<string>([
  'build',
  'create',
  'make',
  'run',
  'go',
  'yes',
  'ok',
  'okay',
  'sure',
  'fine',
  'start',
  'proceed',
  'করো',
  'বানাও',
  'শুরু',
  'হ্যাঁ',
  'ঠিক',
]);

const SAFE_BUILD_QUALIFIERS = new Set<string>([
  'it',
  'this',
  'that',
  'now',
  'please',
  'pls',
  'ahead',
  'the',
  'a',
  'video',
  'build',
  'go',
  'start',
  'on',
  'yes',
  'ok',
  'okay',
  'sure',
  'করো',
  'দাও',
  'যাও',
  'এটা',
  'ভিডিও',
  'ভিডিওটা',
  'এখন',
  'ঠিক',
  'আছে',
  'হ্যাঁ',
]);

/**
 * Checks whether a user message is a direct build/go-ahead command for an
 * existing active plan. Avoids false positives on questions or edit prompts
 * such as "make it blue".
 */
export function isBuildIntent(
  text: string,
  lastActivePlan: Plan | null
): boolean {
  if (!lastActivePlan) {
    return false;
  }
  if (text.includes('?') || text.includes('？')) {
    return false;
  }
  const normalized = text
    .trim()
    .toLowerCase()
    .replace(/[.!,।!?…\s]+$/g, '')
    .trim();
  if (!normalized) {
    return false;
  }
  if (BUILD_INTENT_SET.has(normalized)) {
    return true;
  }

  const words = normalized
    .split(/\s+/)
    .map((w) => w.replace(/^,+|,+$/g, ''))
    .filter((w) => w.length > 0);
  if (words.length === 0 || words.length > 4) {
    return false;
  }

  const firstWord = words[0];
  if (!BUILD_INTENT_PREFIX_SET.has(firstWord)) {
    return false;
  }

  return words.slice(1).every((word) => SAFE_BUILD_QUALIFIERS.has(word));
}

export function isBengaliText(text: string): boolean {
  return /[\u0980-\u09FF]/.test(text);
}

const PURE_GREETING_RE =
  /^(?:hi|hello|hey|yo|sup|hii+|helo+|good morning|good afternoon|good evening|salam|assalamu\s*alaikum|nomoshkar|হাই|হ্যালো|হ্যালোও*|নমস্কার|সালাম|আসসালামু\s*আলাইকুম|সুপ্রভাত)$/iu;

export function isPureGreeting(text: string): boolean {
  const trimmed = text.trim();
  if (!trimmed || trimmed.includes('?') || trimmed.includes('？')) {
    return false;
  }
  const normalized = trimmed.replace(/[!.,।\s]+$/g, '').trim();
  if (!normalized) {
    return false;
  }
  return PURE_GREETING_RE.test(normalized);
}

export function buildLocalGreetingReply(text: string): string {
  if (isBengaliText(text)) {
    return 'হাই! কী ধরনের ভিডিও বানাতে চান বলুন, অথবা ক্লিপ ও ছবি অ্যাটাচ করুন—আমি এডিট করে দেব।';
  }
  return 'Hi! Tell me what video to make, or attach clips and photos and I will edit them.';
}

export type TurnIntentKind =
  | 'reply'
  | 'hold'
  | 'reference_only'
  | 'ask'
  | 'build_media'
  | 'build_motion'
  | 'edit_existing'
  | 'resume';

export interface TurnIntent {
  intent: TurnIntentKind;
  reason: string;
  reply: string;
  question?: string;
  options?: string[];
  roles: Record<string, MediaRole>;
  awaiting?: AwaitingAssetKind[];
  goal?: string;
}

export interface IntentAttachmentSummary {
  mediaId: string;
  kind: MediaKind;
  name: string;
  duration?: number;
  role?: MediaRole;
  textSnippet?: string;
}

export interface UnderstandTurnParams {
  userText: string;
  mode?: AgentModeId;
  currentAttachments: ReadonlyArray<IntentAttachmentSummary>;
  projectMedia: ReadonlyArray<IntentAttachmentSummary>;
  messages: ReadonlyArray<ChatMessage>;
  projectBrief?: ProjectBrief;
  lastActivePlan: Plan | null;
  useMediaEnabled: boolean;
  apiKey?: string;
  modelName?: string;
  backupModelName?: string;
  signal?: AbortSignal;
  onStatus?: (event: GeminiStatusEvent) => void;
}

export interface UnderstandTurnResult extends TurnIntent {
  usedAi: boolean;
  usage?: {
    requests: number;
    promptTokens: number;
    outputTokens: number;
    thoughtTokens: number;
    modelName?: string;
    usedBackup?: boolean;
  };
}

const VALID_INTENTS = new Set<TurnIntentKind>([
  'reply',
  'hold',
  'reference_only',
  'ask',
  'build_media',
  'build_motion',
  'edit_existing',
  'resume',
]);

const VALID_ROLES = new Set<MediaRole>([
  'reference',
  'footage',
  'voiceover',
  'music',
  'script',
  'photo',
  'logo',
  'unknown',
]);

const VALID_AWAITING = new Set<AwaitingAssetKind>([
  'photos',
  'footage',
  'voiceover',
  'script',
  'music',
]);

const DEFERRAL_OR_REF_HINT_RE =
  /(?:later|next\s+message|after\s+this|wait\b|hold\s+on|don'?t\s+(?:build|make|render|start)|just\s+look|only\s+look|look\s+at\s+this|ref(?:erence)?|inspo|style|এইরকম|এরকম|রেফেরেন্স|রেফারেন্স|পরের\s*মেসেজ|পরে\s*দিব|পরে\s*দিচ্ছি|অপেক্ষা|এখন\s*বানাবে?\s*না|বানাইও\s*না|দেখে\s*রাখ|শুধু\s*দেখ)/iu;

const BRIEF_CONFIRM_RE =
  /^(?:start|go|ok|okay|yes|sure|proceed|build|build\s+it|make\s+it|do\s+it|ready|শুরু\s*করো|শুরু|বানাও|চালাও|ঠিক\s*আছে|ওকে|হ্যাঁ|এবার\s*বানাও)[!.,।\s]*$/iu;

function clampWords(text: string, maxWords: number): string {
  const cleaned = text.trim().replace(/\s+/g, ' ');
  if (!cleaned) return '';
  const words = cleaned.split(' ');
  if (words.length <= maxWords) return cleaned;
  return `${words.slice(0, maxWords).join(' ')}...`;
}

function defaultRoleForAttachment(
  item: IntentAttachmentSummary,
  userText: string
): MediaRole {
  if (item.role && item.role !== 'unknown') {
    return item.role;
  }
  const lowerName = item.name.toLowerCase();
  const lowerText = userText.toLowerCase();
  if (item.kind === 'video') return 'footage';
  if (item.kind === 'image') {
    if (/\blogo\b|\bbrand\s*mark\b|লোগো/i.test(`${lowerName} ${lowerText}`)) {
      return 'logo';
    }
    return 'photo';
  }
  if (item.kind === 'audio') {
    if (
      /\b(?:music|bgm|beat|song|track|soundtrack|instrumental)\b|মিউজিক|গান/i.test(
        lowerName
      ) &&
      !/\b(?:voice|vo|narration|speech|rec|record)\b|ভয়েস/i.test(lowerName)
    ) {
      return 'music';
    }
    if (/\b(?:voice|vo|narration|speech|audio_)\b|ভয়েস|কথা/i.test(lowerText)) {
      return 'voiceover';
    }
    return 'voiceover';
  }
  if (item.kind === 'text' || item.kind === 'pdf') return 'script';
  return 'unknown';
}

function buildDefaultRoles(
  items: ReadonlyArray<IntentAttachmentSummary>,
  userText: string,
  forceRole?: MediaRole
): Record<string, MediaRole> {
  const roles: Record<string, MediaRole> = {};
  for (const item of items) {
    if (forceRole && (item.kind === 'video' || item.kind === 'image')) {
      roles[item.mediaId] = forceRole;
    } else {
      roles[item.mediaId] = defaultRoleForAttachment(item, userText);
    }
  }
  return roles;
}

function detectLatestProjectVideoState(messages: ReadonlyArray<ChatMessage>): {
  hasExistingMediaVideo: boolean;
  hasExistingKitVideo: boolean;
  latestIsMedia: boolean;
} {
  let latestMediaAt = -1;
  let latestKitAt = -1;
  for (const msg of messages) {
    if (isMediaVideoMessage(msg) && msg.createdAt >= latestMediaAt) {
      latestMediaAt = msg.createdAt;
    } else if (
      (isKitVideoMessage(msg) ||
        (isLegacyVideoMessage(msg) && msg.status !== 'superseded')) &&
      msg.createdAt >= latestKitAt
    ) {
      latestKitAt = msg.createdAt;
    }
  }
  return {
    hasExistingMediaVideo: latestMediaAt >= 0,
    hasExistingKitVideo: latestKitAt >= 0,
    latestIsMedia: latestMediaAt >= 0 && latestMediaAt >= latestKitAt,
  };
}

function satisfiesAwaitingKind(
  awaiting: AwaitingAssetKind,
  role: MediaRole,
  kind: MediaKind
): boolean {
  switch (awaiting) {
    case 'photos':
      return role === 'photo' || role === 'logo' || kind === 'image';
    case 'footage':
      return role === 'footage' || kind === 'video';
    case 'voiceover':
      return role === 'voiceover' || kind === 'audio';
    case 'music':
      return role === 'music' || kind === 'audio';
    case 'script':
      return role === 'script' || kind === 'text' || kind === 'pdf';
  }
}

function hasUsableMediaAssets(
  current: ReadonlyArray<IntentAttachmentSummary>,
  projectMedia: ReadonlyArray<IntentAttachmentSummary>,
  roles: Record<string, MediaRole>
): boolean {
  for (const item of [...current, ...projectMedia]) {
    const effectiveRole = roles[item.mediaId] ?? item.role;
    if (effectiveRole === 'reference') continue;
    if (item.kind === 'video' || item.kind === 'image' || item.kind === 'audio') {
      return true;
    }
  }
  return false;
}

const UNDERSTAND_SYSTEM_PROMPT = `You are the intake router for a video editing & motion-graphics app.
Classify the user's message and assign roles to any attached media.
Intents:
- "reply": greeting, general chat, thanks, question not asking to build, or script/timing chat.
- "hold": user wants to wait or send more assets later (e.g. "next message", "পরে দিবো"). Set awaiting & goal.
- "reference_only": user shared a video/image only as style inspiration/reference ("same style", "just look", "রেফেরেন্স") and has NOT asked to build yet or has no footage to edit yet. Mark those mediaId roles as "reference".
- "ask": request is missing critical info to proceed. Provide short question & up to 4 quick options.
- "build_media": user wants to create/assemble a video using uploaded clips, photos, or voiceover.
- "build_motion": user wants animated 2D motion graphics (titles/shapes/charts) without raw footage, or with only a style reference.
- "edit_existing": user wants to modify an existing video in the project.
- "resume": user confirms building an existing pending plan/brief ("start", "go", "শুরু করো").
Rules:
- Match the user's language (English/Bengali/Banglish) in reason, reply, question, options.
- Keep reason <= 20 words, reply <= 45 words, goal <= 25 words.
- Never assign "footage" or "photo" to a reference video/image; assign "reference".`;

const UNDERSTAND_RESPONSE_SCHEMA: Record<string, unknown> = {
  type: 'OBJECT',
  required: ['intent', 'reason', 'reply', 'roles'],
  properties: {
    intent: {
      type: 'STRING',
      enum: [
        'reply',
        'hold',
        'reference_only',
        'ask',
        'build_media',
        'build_motion',
        'edit_existing',
        'resume',
      ],
      nullable: false,
    },
    reason: { type: 'STRING', nullable: false },
    reply: { type: 'STRING', nullable: false },
    question: { type: 'STRING', nullable: true },
    options: {
      type: 'ARRAY',
      nullable: true,
      items: { type: 'STRING' },
    },
    roles: {
      type: 'ARRAY',
      nullable: false,
      items: {
        type: 'OBJECT',
        required: ['mediaId', 'role'],
        properties: {
          mediaId: { type: 'STRING', nullable: false },
          role: {
            type: 'STRING',
            enum: [
              'reference',
              'footage',
              'voiceover',
              'music',
              'script',
              'photo',
              'logo',
              'unknown',
            ],
            nullable: false,
          },
        },
      },
    },
    awaiting: {
      type: 'ARRAY',
      nullable: true,
      items: {
        type: 'STRING',
        enum: ['photos', 'footage', 'voiceover', 'script', 'music'],
      },
    },
    goal: { type: 'STRING', nullable: true },
  },
};

function buildCompactClassifierPrompt(params: UnderstandTurnParams): string {
  const recentLines = params.messages
    .filter((m) => m.type !== 'error' && m.type !== 'run_error')
    .slice(-6)
    .map((m) => {
      if (m.type === 'user_text') {
        return `U: ${m.content.trim().slice(0, 140)}`;
      }
      if (m.type === 'assistant_text') {
        return `A: ${m.content.trim().slice(0, 140)}`;
      }
      if (m.type === 'plan') {
        return `Plan v${m.version} (${m.status}): ${m.plan.title.slice(0, 80)}`;
      }
      if (isMediaVideoMessage(m)) {
        return `MediaVideo v${m.version} (${Math.round(m.durationSec)}s)`;
      }
      if (isKitVideoMessage(m)) {
        return `MotionVideo v${m.version}: ${m.spec.title.slice(0, 60)}`;
      }
      return null;
    })
    .filter((line): line is string => Boolean(line));

  const attLines = params.currentAttachments.map((a) => {
    const dur = a.duration ? ` ${formatClockDuration(a.duration)}` : '';
    const snippet = a.textSnippet
      ? ` text="${a.textSnippet.trim().slice(0, 220)}"`
      : '';
    return `- id=${a.mediaId} kind=${a.kind}${dur} name="${a.name.slice(0, 50)}"${snippet}`;
  });

  const shelfLines = params.projectMedia
    .filter(
      (p) => !params.currentAttachments.some((a) => a.mediaId === p.mediaId)
    )
    .slice(0, 10)
    .map((p) => {
      const dur = p.duration ? ` ${formatClockDuration(p.duration)}` : '';
      return `- id=${p.mediaId} kind=${p.kind}${dur} role=${p.role ?? 'unknown'} name="${p.name.slice(0, 40)}"`;
    });

  const videoState = detectLatestProjectVideoState(params.messages);
  const parts: string[] = [
    `Mode: ${params.mode ?? 'auto'}`,
    `Existing videos: media=${videoState.hasExistingMediaVideo}, motion=${videoState.hasExistingKitVideo}, latestIsMedia=${videoState.latestIsMedia}`,
  ];

  if (params.projectBrief) {
    parts.push(
      `Pending brief: goal="${params.projectBrief.goal.slice(0, 120)}", awaiting=[${params.projectBrief.awaiting.join(',')}], refs=[${params.projectBrief.referenceIds.join(',')}]`
    );
  }
  if (recentLines.length > 0) {
    parts.push(`Recent:\n${recentLines.join('\n')}`);
  }
  if (attLines.length > 0) {
    parts.push(`Current attachments:\n${attLines.join('\n')}`);
  }
  if (shelfLines.length > 0) {
    parts.push(`Project media shelf:\n${shelfLines.join('\n')}`);
  }
  parts.push(`User message: ${params.userText.trim().slice(0, 500) || '(attachments only)'}`);
  return parts.join('\n\n');
}

export async function understandTurn(
  params: UnderstandTurnParams
): Promise<UnderstandTurnResult> {
  const text = params.userText.trim();
  const isBn = isBengaliText(text);
  const hasCurrentAttachments = params.currentAttachments.length > 0;
  const videoState = detectLatestProjectVideoState(params.messages);
  const hasAnyVideo = videoState.hasExistingMediaVideo || videoState.hasExistingKitVideo;
  const hasMediaShelf = params.projectMedia.length > 0;
  const defaultRoles = buildDefaultRoles(params.currentAttachments, text);

  // ───────────────────────────────────────────────────────────────────────────
  // STEP 1: Instant local fast-paths (zero AI calls)
  // ───────────────────────────────────────────────────────────────────────────

  // 1a. Pure greeting with no attachments and no pending brief
  if (!hasCurrentAttachments && !params.projectBrief && isPureGreeting(text) && (!params.mode || params.mode === 'agent')) {
    return {
      intent: 'reply',
      reason: isBn ? 'সাধারণ শুভেচ্ছা।' : 'Greeting.',
      reply: buildLocalGreetingReply(text),
      roles: {},
      usedAi: false,
    };
  }

  // 1b. Explicit @mode overrides
  if (params.mode && params.mode !== 'agent') {
    if (params.mode === 'reference') {
      const refRoles = buildDefaultRoles(
        params.currentAttachments,
        text,
        'reference'
      );
      const hasVisual = params.currentAttachments.some(
        (a) => a.kind === 'video' || a.kind === 'image'
      );
      if (hasVisual) {
        return {
          intent: 'reference_only',
          reason: isBn
            ? '@reference মোডে স্টাইল বিশ্লেষণ করা হচ্ছে।'
            : 'Studying visual style in @reference mode.',
          reply: isBn
            ? 'রেফারেন্সের স্টাইল দেখে নিচ্ছি — এখনই কোনো ভিডিও রেন্ডার করব না।'
            : 'Studying your reference style now without building a video yet.',
          roles: refRoles,
          ...(text ? { goal: clampWords(text, 25) } : {}),
          usedAi: false,
        };
      }
      return {
        intent: 'ask',
        reason: isBn ? 'রেফারেন্স ফাইল প্রয়োজন।' : 'Need a reference clip or image.',
        reply: isBn
          ? 'কোন ভিডিও বা ছবি রেফারেন্স হিসেবে স্টাডি করব, সেটি অ্যাটাচ করুন।'
          : 'Attach a reference clip or image for me to study.',
        question: isBn
          ? 'একটি রেফারেন্স ক্লিপ বা ছবি অ্যাটাচ করবেন?'
          : 'Attach a clip or image as your style reference?',
        roles: refRoles,
        awaiting: ['footage'],
        usedAi: false,
      };
    }

    if (params.mode === 'motion') {
      if (!text && !hasCurrentAttachments) {
        return {
          intent: 'ask',
          reason: isBn ? 'মোশন ভিডিওর বিবরণ প্রয়োজন।' : 'Need motion video idea.',
          reply: isBn
            ? 'কী ধরনের 2D মোশন ভিডিও বানাতে চান বলুন।'
            : 'Tell me what 2D motion graphics video you want to create.',
          question: isBn ? 'ভিডিওর বিষয় কী হবে?' : 'What should the motion video be about?',
          roles: defaultRoles,
          usedAi: false,
        };
      }
      return {
        intent: 'build_motion',
        reason: isBn ? '@motion মোড নির্বাচিত।' : '@motion mode selected.',
        reply: isBn
          ? '2D মোশন গ্রাফিক্স হিসেবে ভিডিও তৈরি করছি।'
          : 'Designing a 2D motion graphics video.',
        roles: defaultRoles,
        ...(text ? { goal: clampWords(text, 25) } : {}),
        usedAi: false,
      };
    }

    if (params.mode === 'plan') {
      return {
        intent: 'build_motion',
        reason: isBn ? '@plan মোড — শুধু প্ল্যান দেখানো হবে।' : '@plan mode — showing scene plan only.',
        reply: isBn
          ? 'আগে সিন প্ল্যান তৈরি করে দেখাচ্ছি; আপনার অনুমোদন পেলে রেন্ডার করব।'
          : 'Drafting a scene-by-scene plan first without building yet.',
        roles: defaultRoles,
        ...(text ? { goal: clampWords(text, 25) } : {}),
        usedAi: false,
      };
    }

    if (params.mode === 'script') {
      return {
        intent: 'reply',
        reason: isBn ? '@script মোড — স্ক্রিপ্ট ও সময় হিসাব।' : '@script mode — script & timing.',
        reply: isBn
          ? 'স্ক্রিপ্ট এবং আনুমানিক সময় প্রস্তুত করছি।'
          : 'Working on your script and timing estimate.',
        roles: defaultRoles,
        usedAi: false,
      };
    }

    if (params.mode === 'editor') {
      const hasMediaForEdit = hasUsableMediaAssets(
        params.currentAttachments,
        params.projectMedia,
        defaultRoles
      );
      if (!hasMediaForEdit && !videoState.hasExistingMediaVideo) {
        return {
          intent: 'ask',
          reason: isBn ? 'এডিট করার জন্য ক্লিপ বা ছবি নেই।' : 'No clips or photos uploaded yet.',
          reply: isBn
            ? '@editor মোডে এডিট করতে আপনার ভিডিও ক্লিপ, ছবি বা ভয়েসওভার অ্যাটাচ করুন।'
            : 'Attach clips, photos, or voiceover for @editor mode to assemble.',
          question: isBn
            ? 'কী কী মিডিয়া দিয়ে ভিডিও বানাবেন?'
            : 'Which assets would you like to upload?',
          options: isBn
            ? ['ছবি ও ভয়েসওভার দেব', 'ভিডিও ক্লিপ দেব', '2D মোশন বানাও']
            : ['Upload photos & voiceover', 'Upload video clips', 'Switch to 2D motion'],
          roles: defaultRoles,
          awaiting: ['footage', 'photos'],
          usedAi: false,
        };
      }
      const shouldEditExisting =
        videoState.hasExistingMediaVideo && !hasCurrentAttachments && Boolean(text);
      return {
        intent: shouldEditExisting ? 'edit_existing' : 'build_media',
        reason: isBn ? '@editor মোডে মিডিয়া এডিট।' : '@editor mode media edit.',
        reply: isBn
          ? 'আপনার আপলোড করা মিডিয়া দিয়ে ভিডিও এডিট করছি।'
          : 'Editing your uploaded media clips and audio.',
        roles: defaultRoles,
        ...(text ? { goal: clampWords(text, 25) } : {}),
        usedAi: false,
      };
    }

    if (params.mode === 'sound') {
      if (hasAnyVideo) {
        return {
          intent: 'edit_existing',
          reason: isBn ? '@sound মোডে অডিও আপডেট।' : '@sound mode audio update.',
          reply: isBn
            ? 'বর্তমান ভিডিওর অডিও ও ভয়েস সিঙ্ক আপডেট করছি।'
            : 'Updating audio levels and voice sync on your video.',
          roles: defaultRoles,
          usedAi: false,
        };
      }
      if (
        params.currentAttachments.some((a) => a.kind === 'audio') ||
        hasUsableMediaAssets(params.currentAttachments, params.projectMedia, defaultRoles)
      ) {
        return {
          intent: 'build_media',
          reason: isBn ? '@sound মোডে অডিও-সিঙ্কড ভিডিও।' : '@sound mode audio-synced build.',
          reply: isBn
            ? 'আপনার অডিও ও মিডিয়ার সাথে সিঙ্ক করে ভিডিও তৈরি করছি।'
            : 'Syncing visuals to your audio track.',
          roles: defaultRoles,
          usedAi: false,
        };
      }
      return {
        intent: 'ask',
        reason: isBn ? 'অডিও বা ভিডিও পাওয়া যায়নি।' : 'No video or audio found.',
        reply: isBn
          ? 'কোন ভয়েসওভার বা মিউজিক যোগ করতে চান? অডিও ফাইল অ্যাটাচ করুন অথবা কী ধরনের মিউজিক চান বলুন।'
          : 'Attach a voiceover/music file or tell me what soundtrack mood to add.',
        roles: defaultRoles,
        awaiting: ['voiceover', 'music'],
        usedAi: false,
      };
    }
  }

  // 1c. Pending Project Brief fast-paths
  if (params.projectBrief) {
    if (BRIEF_CONFIRM_RE.test(text)) {
      const hasUsable =
        hasUsableMediaAssets(params.currentAttachments, params.projectMedia, defaultRoles) ||
        videoState.hasExistingMediaVideo;
      return {
        intent: hasUsable && params.useMediaEnabled ? 'build_media' : 'build_motion',
        reason: isBn ? 'আগের ব্রিফ অনুযায়ী শুরু করছি।' : 'Starting your saved project brief.',
        reply: isBn
          ? 'ঠিক আছে, আপনার দেওয়া লক্ষ্য ও মিডিয়া নিয়ে ভিডিও বানাচ্ছি।'
          : 'Got it — starting the video from your saved brief.',
        roles: defaultRoles,
        goal: params.projectBrief.goal,
        usedAi: false,
      };
    }

    if (
      hasCurrentAttachments &&
      params.projectBrief.awaiting.length > 0 &&
      !DEFERRAL_OR_REF_HINT_RE.test(text)
    ) {
      const remaining = params.projectBrief.awaiting.filter(
        (needed) =>
          !params.currentAttachments.some((att) =>
            satisfiesAwaitingKind(
              needed,
              defaultRoles[att.mediaId] ?? 'unknown',
              att.kind
            )
          )
      );
      if (remaining.length === 0) {
        return {
          intent: params.useMediaEnabled ? 'build_media' : 'build_motion',
          reason: isBn
            ? 'অপেক্ষমাণ সব মিডিয়া পাওয়া গেছে।'
            : 'All awaited assets arrived; starting build.',
          reply: isBn
            ? 'সব ফাইল পেয়েছি! আপনার ব্রিফ অনুযায়ী এখন ভিডিও বানাচ্ছি।'
            : 'Got all your files! Building your video from the saved brief now.',
          roles: defaultRoles,
          awaiting: [],
          goal: params.projectBrief.goal,
          usedAi: false,
        };
      }
      // Some items arrived, some still awaited and user didn't give a new build instruction
      if (text.length === 0 || text.split(/\s+/).length <= 5) {
        return {
          intent: 'hold',
          reason: isBn ? 'বাকি ফাইলগুলোর জন্য অপেক্ষা করছি।' : 'Waiting for remaining awaited assets.',
          reply: isBn
            ? `ফাইল সেভ করেছি। এখন শুধু বাকি আছে: ${remaining.join(', ')}।`
            : `Saved those files. Still waiting on: ${remaining.join(', ')}.`,
          roles: defaultRoles,
          awaiting: remaining,
          goal: params.projectBrief.goal,
          usedAi: false,
        };
      }
    }
  }

  // 1d. Clean text-only fast-path (0 extra AI tokens for normal motion/edit turns)
  if (
    !hasCurrentAttachments &&
    !hasMediaShelf &&
    !params.projectBrief &&
    !DEFERRAL_OR_REF_HINT_RE.test(text)
  ) {
    if (isBuildIntent(text, params.lastActivePlan)) {
      return {
        intent: 'resume',
        reason: isBn ? 'প্ল্যান বিল্ড কনফার্মেশন।' : 'Confirmed existing plan.',
        reply: isBn ? 'প্ল্যান অনুযায়ী ভিডিও তৈরি শুরু করছি।' : 'Building from your plan now.',
        roles: {},
        usedAi: false,
      };
    }

    if (text.endsWith('?') || text.endsWith('？')) {
      return {
        intent: 'reply',
        reason: isBn ? 'প্রশ্নের উত্তর দিচ্ছি।' : 'Answering your question.',
        reply: isBn ? 'একটু দেখে উত্তর দিচ্ছি।' : 'Answering your question.',
        roles: {},
        usedAi: false,
      };
    }

    if (videoState.hasExistingKitVideo && !videoState.latestIsMedia) {
      return {
        intent: 'edit_existing',
        reason: isBn ? 'বর্তমান মোশন ভিডিও এডিট।' : 'Editing existing motion video.',
        reply: isBn ? 'বর্তমান ভিডিওটি আপডেট করছি।' : 'Updating your current video.',
        roles: {},
        usedAi: false,
      };
    }

    if (!videoState.hasExistingMediaVideo) {
      return {
        intent: 'build_motion',
        reason: isBn ? 'টেক্সট থেকে মোশন গ্রাফিক্স।' : 'Creating motion graphics from prompt.',
        reply: isBn ? 'আপনার আইডিয়া নিয়ে কাজ শুরু করছি।' : 'Designing your motion video.',
        roles: {},
        goal: clampWords(text, 25),
        usedAi: false,
      };
    }
  }

  // ───────────────────────────────────────────────────────────────────────────
  // STEP 2: Compact text-only Gemini classifier (<= ~900 input tokens)
  // ───────────────────────────────────────────────────────────────────────────
  if (params.apiKey && params.modelName) {
    try {
      const res = await callGeminiWithPolicy({
        apiKey: params.apiKey,
        modelName: params.modelName,
        backupModelName: params.backupModelName,
        systemInstruction: UNDERSTAND_SYSTEM_PROMPT,
        contents: [
          {
            role: 'user',
            parts: [{ text: buildCompactClassifierPrompt(params) }],
          },
        ],
        responseMimeType: 'application/json',
        responseSchema: UNDERSTAND_RESPONSE_SCHEMA,
        temperature: 0.2,
        maxOutputTokens: 380,
        thinkingConfig: buildThinkingConfig(params.modelName),
        signal: params.signal,
        onStatus: params.onStatus,
      });

      const parsed = extractJsonFromText(res.text) as Record<string, unknown>;
      const rawIntent = parsed.intent;
      const intent: TurnIntentKind =
        typeof rawIntent === 'string' && VALID_INTENTS.has(rawIntent as TurnIntentKind)
          ? (rawIntent as TurnIntentKind)
          : hasCurrentAttachments
            ? 'build_media'
            : 'build_motion';

      const roles: Record<string, MediaRole> = { ...defaultRoles };
      if (Array.isArray(parsed.roles)) {
        for (const entry of parsed.roles) {
          if (!entry || typeof entry !== 'object') continue;
          const row = entry as Record<string, unknown>;
          const mediaId = typeof row.mediaId === 'string' ? row.mediaId.trim() : '';
          const role = typeof row.role === 'string' ? row.role.trim() : '';
          if (mediaId && VALID_ROLES.has(role as MediaRole)) {
            roles[mediaId] = role as MediaRole;
          }
        }
      }

      const awaiting: AwaitingAssetKind[] | undefined = Array.isArray(parsed.awaiting)
        ? parsed.awaiting
            .filter(
              (a): a is AwaitingAssetKind =>
                typeof a === 'string' && VALID_AWAITING.has(a as AwaitingAssetKind)
            )
            .slice(0, 5)
        : undefined;

      const options: string[] | undefined = Array.isArray(parsed.options)
        ? parsed.options
            .filter((o): o is string => typeof o === 'string' && o.trim().length > 0)
            .map((o) => o.trim().slice(0, 60))
            .slice(0, 4)
        : undefined;

      const reason =
        typeof parsed.reason === 'string' && parsed.reason.trim().length > 0
          ? clampWords(parsed.reason, 20)
          : isBn
            ? 'আপনার অনুরোধ বুঝে নিয়েছি।'
            : 'Understood your request.';

      const reply =
        typeof parsed.reply === 'string' && parsed.reply.trim().length > 0
          ? clampWords(parsed.reply, 45)
          : reason;

      const question =
        typeof parsed.question === 'string' && parsed.question.trim().length > 0
          ? parsed.question.trim()
          : undefined;

      const goal =
        typeof parsed.goal === 'string' && parsed.goal.trim().length > 0
          ? clampWords(parsed.goal, 25)
          : undefined;

      return {
        intent,
        reason,
        reply,
        ...(question ? { question } : {}),
        ...(options && options.length > 0 ? { options } : {}),
        roles,
        ...(awaiting && awaiting.length > 0 ? { awaiting } : {}),
        ...(goal ? { goal } : {}),
        usedAi: true,
        usage: {
          requests: 1,
          promptTokens: res.usageMetadata?.promptTokenCount ?? 0,
          outputTokens: res.usageMetadata?.candidatesTokenCount ?? 0,
          thoughtTokens: res.usageMetadata?.thoughtsTokenCount ?? 0,
          modelName: res.answeringModel,
          usedBackup: res.usedBackup,
        },
      };
    } catch (err: unknown) {
      if (isAbortError(err)) {
        throw err;
      }
      // Fall through to deterministic heuristic fallback below
    }
  }

  // ───────────────────────────────────────────────────────────────────────────
  // STEP 3: Fallback to existing media-router.ts heuristics
  // ───────────────────────────────────────────────────────────────────────────
  const routed = await routeTurn({
    userText: text,
    currentAttachments: params.currentAttachments.map((a) => ({
      mediaId: a.mediaId,
      kind: a.kind,
      name: a.name,
    })),
    messages: params.messages,
    useMediaEnabled: params.useMediaEnabled,
    signal: params.signal,
  });

  const fallbackRoles = { ...defaultRoles };
  for (const refId of routed.referenceMediaIds) {
    fallbackRoles[refId] = 'reference';
  }

  let intent: TurnIntentKind;
  if (routed.route === 'reply') {
    intent = 'reply';
  } else if (
    routed.referenceOnly &&
    !routed.useFootage &&
    params.currentAttachments.some((a) => a.kind === 'video' || a.kind === 'image')
  ) {
    intent = 'reference_only';
  } else if (routed.editExisting) {
    intent = 'edit_existing';
  } else if (routed.route === 'media' || routed.route === 'hybrid') {
    intent = 'build_media';
  } else {
    intent = 'build_motion';
  }

  return {
    intent,
    reason: clampWords(routed.reason, 20),
    reply: clampWords(routed.reason, 45),
    roles: fallbackRoles,
    ...(text ? { goal: clampWords(text, 25) } : {}),
    usedAi: false,
  };
}


import { MAX_TIMELINE_SECONDS } from '@/lib/media/edit-types';
import type { ChatMessage, MediaKind, MediaRole, VideoType } from '@/lib/types';

export const MIN_TIMELINE_SECONDS = 3;
export { MAX_TIMELINE_SECONDS };

export interface DurationMediaInput {
  kind: MediaKind;
  role?: MediaRole;
  duration?: number;
  textContent?: string;
}

export interface PlanDurationInput {
  userText: string;
  recentMessages?: ReadonlyArray<ChatMessage>;
  projectType?: VideoType;
  media?: ReadonlyArray<DurationMediaInput>;
  scriptText?: string;
}

export interface PlannedDuration {
  seconds: number;
  basis: string;
  label: string;
  isExplicit: boolean;
}

const BENGALI_DIGITS = '০১২৩৪৫৬৭৮৯';

export function normalizeNumericText(text: string): string {
  return text.replace(/[০-৯]/g, (d) => String(BENGALI_DIGITS.indexOf(d)));
}

function clampDuration(seconds: number): number {
  if (!Number.isFinite(seconds)) return 30;
  return Math.max(
    MIN_TIMELINE_SECONDS,
    Math.min(MAX_TIMELINE_SECONDS, Math.round(seconds * 10) / 10)
  );
}

function roundUpHalfSecond(seconds: number): number {
  return Math.ceil(seconds * 2) / 2;
}

export function formatClockDuration(seconds: number): string {
  const safe = Math.max(0, Math.round(seconds * 10) / 10);
  if (safe < 60) {
    return Number.isInteger(safe) ? `${safe}s` : `${safe.toFixed(1)}s`;
  }
  const rounded = Math.round(safe);
  const mins = Math.floor(rounded / 60);
  const secs = rounded % 60;
  return `${mins}:${String(secs).padStart(2, '0')}`;
}

export function adjustDurationTarget(
  currentSeconds: number,
  direction: 'shorter' | 'longer',
  maxSeconds = MAX_TIMELINE_SECONDS
): number {
  if (direction === 'shorter') {
    const next = Math.round(currentSeconds * 0.7 * 2) / 2;
    return Math.max(4, Math.min(currentSeconds - 1, next));
  }
  const next = Math.round(currentSeconds * 1.35 * 2) / 2;
  return Math.min(maxSeconds, Math.max(currentSeconds + 2, next));
}

/**
 * Extracts an explicit duration request in EN or BN (digits, Bengali digits,
 * fractional expressions like "দেড় মিনিট" or "1.5 minutes", and "2 min 30 sec").
 */
export function extractExplicitDurationSeconds(text: string): number | null {
  const cleaned = normalizeNumericText(text)
    // Ignore relative adjustments like "by 2 seconds" or "আরও ২ সেকেন্ড"
    .replace(
      /\b(?:by|plus|minus|extra|more)\s+\d+(?:\.\d+)?\s*(?:seconds?|secs?|s(?![a-zA-Z])|minutes?|mins?|m(?![a-zA-Z]))/gi,
      ' '
    )
    // Ignore single-scene duration edits like "scene 2 to 3s"
    .replace(
      /(?:scene|সিন)\s*\d+\s*(?:to|at|for|=|:)?\s*\d+(?:\.\d+)?\s*(?:seconds?|secs?|s(?![a-zA-Z])|সেকেন্ড(?:ের)?)/gi,
      ' '
    );

  // 1. Named fractional / Bengali word durations
  const namedPatterns: Array<[RegExp, number]> = [
    [/(?:আড়াই|আড়াই)\s*মিনিট(?:ের)?/u, 150],
    [/(?:দেড়|দেড়|দের)\s*মিনিট(?:ের)?/u, 90],
    [/(?:আধা|অর্ধেক)\s*মিনিট(?:ের)?/u, 30],
    [/এক\s*মিনিট\s*(?:৩০|ত্রিশ)\s*সেকেন্ড(?:ের)?/u, 90],
    [/দুই\s*মিনিট\s*(?:৩০|ত্রিশ)\s*সেকেন্ড(?:ের)?/u, 150],
    [/পাঁচ\s*মিনিট(?:ের)?/u, 300],
    [/চার\s*মিনিট(?:ের)?/u, 240],
    [/তিন\s*মিনিট(?:ের)?/u, 180],
    [/দুই\s*মিনিট(?:ের)?/u, 120],
    [/এক\s*মিনিট(?:ের)?/u, 60],
    [/\btwo\s+and\s+a\s+half\s+minutes?\b/i, 150],
    [/\b(?:one|a)\s+and\s+a\s+half\s+minutes?\b/i, 90],
    [/\bhalf\s+(?:a\s+)?minute\b/i, 30],
  ];
  for (const [re, value] of namedPatterns) {
    if (re.test(cleaned)) {
      return clampDuration(value);
    }
  }

  // 2. Combined minutes + seconds (e.g. "2 min 30 sec", "২ মিনিট ৩০ সেকেন্ড")
  const combinedRe =
    /(\d+(?:\.\d+)?)\s*(?:-|\s)*(?:minutes?|mins?|m(?![a-zA-Z])|মিনিট(?:ের)?)\s*(?:and|ও|আর)?\s*(\d+(?:\.\d+)?)\s*(?:-|\s)*(?:seconds?|secs?|s(?![a-zA-Z])|সেকেন্ড(?:ের)?)/gi;
  let lastExplicit: number | null = null;
  for (const match of cleaned.matchAll(combinedRe)) {
    const mins = Number(match[1]);
    const secs = Number(match[2]);
    if (Number.isFinite(mins) && Number.isFinite(secs) && (mins > 0 || secs > 0)) {
      lastExplicit = clampDuration(mins * 60 + secs);
    }
  }
  if (lastExplicit !== null) {
    return lastExplicit;
  }

  // 3. Minutes only (e.g. "1.5 minutes", "2m", "২ মিনিটের")
  const minRe =
    /(\d+(?:\.\d+)?)\s*(?:-|\s)*(?:minutes?|mins?|m(?![a-zA-Z])|মিনিট(?:ের)?)/gi;
  for (const match of cleaned.matchAll(minRe)) {
    const mins = Number(match[1]);
    if (Number.isFinite(mins) && mins > 0) {
      lastExplicit = clampDuration(mins * 60);
    }
  }
  if (lastExplicit !== null) {
    return lastExplicit;
  }

  // 4. Seconds only (e.g. "45s", "45 seconds", "৪৫ সেকেন্ড")
  const secRe =
    /(\d+(?:\.\d+)?)\s*(?:-|\s)*(?:seconds?|secs?|s(?![a-zA-Z])|সেকেন্ড(?:ের)?)/gi;
  for (const match of cleaned.matchAll(secRe)) {
    const secs = Number(match[1]);
    if (Number.isFinite(secs) && secs > 0) {
      lastExplicit = clampDuration(secs);
    }
  }
  return lastExplicit;
}

function estimateScriptDurationSeconds(scriptText: string): {
  seconds: number;
  wordCount: number;
} | null {
  const trimmed = scriptText.trim();
  if (!trimmed) return null;

  const words = trimmed.split(/\s+/).filter((w) => w.length > 0);
  if (words.length < 4) return null;

  const hasBengali = /[\u0980-\u09FF]/.test(trimmed);
  const wordsPerSec = hasBengali ? 2.4 : 2.6;
  const paragraphBreaks = Math.max(
    0,
    trimmed.split(/\n\s*\n|(?:^|\n)\s*(?:scene|cut|শট|সিন)\s*\d+/gi).length - 1
  );
  const rawSeconds = words.length / wordsPerSec + paragraphBreaks * 0.5 + 0.6;
  return {
    seconds: clampDuration(roundUpHalfSecond(rawSeconds)),
    wordCount: words.length,
  };
}

function detectPlatformDuration(
  userText: string,
  projectType?: VideoType
): { seconds: number; basis: string } {
  const lower = userText.toLowerCase();

  if (
    /\b(?:title\s*(?:card|screen)?|opener)\b|টাইটেল/i.test(lower) ||
    projectType === 'Title'
  ) {
    return { seconds: 5, basis: 'title sequence pacing' };
  }
  if (
    /\blower[- ]?third\b|লোয়ার\s*থার্ড/i.test(lower) ||
    projectType === 'Lower third'
  ) {
    return { seconds: 6, basis: 'lower-third pacing' };
  }
  if (
    /\b(?:ad|promo|commercial|sponsor(?:ed)?)\b|বিজ্ঞাপন|অ্যাড|প্রোমো/i.test(
      lower
    ) ||
    projectType === 'Short ad'
  ) {
    return { seconds: 22, basis: 'short ad format (<=30s)' };
  }
  if (
    /\b(?:reel|reels|short|shorts|story|stories|tiktok|vertical)\b|রিল|শর্টস|টিকটক/i.test(
      lower
    )
  ) {
    return { seconds: 42, basis: 'short-form reel/shorts pacing (<=60s)' };
  }
  if (
    /\b(?:youtube|explainer|tutorial|documentary|walkthrough|deep\s*dive|guide|storytime)\b|ইউটিউব|টিউটোরিয়াল|ডকুমেন্টারি|ব্যাখ্যা/i.test(
      lower
    ) ||
    projectType === 'Explainer'
  ) {
    return { seconds: 75, basis: 'explainer/YouTube narrative pacing' };
  }
  return { seconds: 45, basis: 'story-driven multi-scene pacing' };
}

/**
 * Plans total video duration strictly in priority order:
 * 1. Explicit duration from current prompt or recent history
 * 2. Voiceover audio duration + 0.8s (rounded up to nearest 0.5s)
 * 3. Script word count (words / 2.4 BN, words / 2.6 EN, + 0.5s/scene break)
 * 4. Footage / photo clip sum
 * 5. Platform & project-type hints (never silently defaulting to 30s)
 */
export function planDuration(input: PlanDurationInput): PlannedDuration {
  // 1. Explicit duration (current message first, then recent user messages)
  const explicitCurrent = extractExplicitDurationSeconds(input.userText);
  if (explicitCurrent !== null) {
    return {
      seconds: explicitCurrent,
      basis: 'your requested length',
      label: formatClockDuration(explicitCurrent),
      isExplicit: true,
    };
  }
  if (input.recentMessages && input.recentMessages.length > 0) {
    for (let i = input.recentMessages.length - 1; i >= 0; i--) {
      const msg = input.recentMessages[i];
      if (msg.type === 'user_text') {
        const fromHistory = extractExplicitDurationSeconds(msg.content);
        if (fromHistory !== null) {
          return {
            seconds: fromHistory,
            basis: 'requested length from conversation',
            label: formatClockDuration(fromHistory),
            isExplicit: true,
          };
        }
      }
    }
  }

  const activeMedia = (input.media ?? []).filter(
    (m) => m.role !== 'reference'
  );

  // 2. Voiceover duration + 0.8s rounded up to nearest 0.5s
  const voiceoverAudio = activeMedia.find(
    (m) =>
      m.kind === 'audio' &&
      (m.role === 'voiceover' || (m.role !== 'music' && (m.duration ?? 0) > 0))
  );
  if (voiceoverAudio && voiceoverAudio.duration && voiceoverAudio.duration > 0) {
    const target = clampDuration(roundUpHalfSecond(voiceoverAudio.duration + 0.8));
    return {
      seconds: target,
      basis: `your voiceover (${formatClockDuration(voiceoverAudio.duration)})`,
      label: formatClockDuration(target),
      isExplicit: false,
    };
  }

  // 3. Script word count
  const combinedScript =
    input.scriptText?.trim() ||
    activeMedia
      .filter((m) => m.kind === 'text' && (m.textContent?.trim().length ?? 0) > 0)
      .map((m) => m.textContent?.trim() ?? '')
      .join('\n\n');
  const scriptEstimate = estimateScriptDurationSeconds(combinedScript);
  if (scriptEstimate) {
    return {
      seconds: scriptEstimate.seconds,
      basis: `your script (~${scriptEstimate.wordCount} words)`,
      label: formatClockDuration(scriptEstimate.seconds),
      isExplicit: false,
    };
  }

  // 4. Footage + photo sum
  const videoItems = activeMedia.filter(
    (m) => m.kind === 'video' && (m.duration ?? 0) > 0
  );
  const photoItems = activeMedia.filter(
    (m) => m.kind === 'image' && m.role !== 'logo'
  );
  if (videoItems.length > 0 || photoItems.length > 0) {
    const videoSum = videoItems.reduce((acc, v) => acc + (v.duration ?? 0), 0);
    const photoSum = photoItems.length * 3.5;
    const rawSum = videoSum + photoSum;
    const bounded = clampDuration(rawSum);
    return {
      seconds: bounded,
      basis:
        videoItems.length > 0 && photoItems.length > 0
          ? `uploaded clips and ${photoItems.length} photo${photoItems.length > 1 ? 's' : ''}`
          : videoItems.length > 0
            ? `your uploaded clip${videoItems.length > 1 ? 's' : ''}`
            : `${photoItems.length} uploaded photo${photoItems.length > 1 ? 's' : ''}`,
      label: formatClockDuration(bounded),
      isExplicit: false,
    };
  }

  // 5. Platform / project-type hints
  const platform = detectPlatformDuration(input.userText, input.projectType);
  const bounded = clampDuration(platform.seconds);
  return {
    seconds: bounded,
    basis: platform.basis,
    label: formatClockDuration(bounded),
    isExplicit: false,
  };
}

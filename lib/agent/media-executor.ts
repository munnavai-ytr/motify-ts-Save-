import { formatClockDuration, planDuration } from '@/lib/agent/duration';
import type { RouteTurnResult } from '@/lib/agent/media-router';
import { isAbortError, type GeminiStatusEvent } from '@/lib/ai/gemini-client';
import { extractJsonFromText } from '@/lib/ai/plan-schema';
import {
  getEditSpecCache,
  getMediaAnalysisCache,
  putEditSpecCache,
  putMediaAnalysisCache,
} from '@/lib/db';
import { exportCompositionToMp4 } from '@/lib/export';
import {
  containsBengali,
  ensureFonts,
  getSpecDimensions,
  MIN_SCENE_DUR_SEC,
  normalizeVideoSpec,
  totalFrames,
  VideoFromSpec,
  type VideoSpec,
} from '@/lib/kit';
import {
  analyzeMedia,
  type AnalyzerInputItem,
  type MediaAnalysis,
  type VoiceMapSegment,
} from '@/lib/media/analyzer';
import {
  detectAudioSilences,
  isOutOfMemoryError,
  preprocessVoiceoverAudio,
  renderEditSpec,
  type AudioSilenceSpan,
} from '@/lib/media/compositor';
import { generateEditSpec, type MediaItem } from '@/lib/media/edit-director';
import {
  computeSpecDuration,
  EDIT_SPEC_FPS,
  MAX_AV_TRACKS,
  MAX_TIMELINE_SECONDS,
  normalizeEditSpec,
  type AudioTrack,
  type EditFormat,
  type EditSpec,
  type MGTrack,
  type OverlayTrack,
  type Track,
  type VideoTrack,
} from '@/lib/media/edit-types';
import {
  getLoadState,
  loadFFmpeg,
  onProgress as subscribeFFmpegLoadProgress,
} from '@/lib/media/ffmpeg-loader';
import {
  formatBytes,
  MAX_ATTACHMENTS_PER_MESSAGE,
  MAX_VIDEO_BYTES,
} from '@/lib/media/process';
import type {
  FormatPreference,
  MediaRecord,
  MediaVideoMessage,
  ProjectReferenceStyle,
  RunStepId,
  RunStepProgress,
  RunStepStatus,
  VideoFormat,
} from '@/lib/types';

export const CHAT_ANALYSIS_BUDGET = {
  maxFramesPerVideo: 4,
  referenceMaxFramesPerVideo: 6,
  frameWidth: 512,
  imageMaxSide: 768,
  jpegQuality: 0.7,
  maxTotalMediaParts: 16,
  maxAudioSeconds: 300,
  maxAudioBytes: 5 * 1024 * 1024,
} as const;

const MAX_HYBRID_MG_SEGMENTS = 2;
const MAX_HYBRID_MG_DURATION_SEC = 5;
const LOW_MEMORY_GB_THRESHOLD = 4;
const LOW_MEMORY_SINGLE_VIDEO_WARN_BYTES = 100 * 1024 * 1024;
const LOW_MEMORY_TOTAL_WARN_BYTES = 250 * 1024 * 1024;
const LONG_RENDER_DRAFT_THRESHOLD_SEC = 90;

export interface MediaUsageDelta {
  requestsMade: number;
  promptTokens: number;
  outputTokens: number;
  thoughtTokens: number;
  modelName: string;
  usedBackup?: boolean;
}

export interface RunMediaTurnParams {
  userPrompt: string;
  mediaRecords: MediaRecord[];
  newAttachmentCount?: number;
  format: FormatPreference;
  language: 'en' | 'bn' | 'auto';
  apiKey: string;
  modelName: string;
  backupModelName?: string;
  route: RouteTurnResult;
  existingMediaVideo?: MediaVideoMessage | null;
  referenceStyle?: ProjectReferenceStyle;
  targetSecondsOverride?: number;
  highQuality?: boolean;
  signal?: AbortSignal;
  onStep?: (
    stepId: RunStepId,
    status: RunStepStatus,
    detail?: string,
    label?: string
  ) => void;
  onStepProgress?: (
    stepId: RunStepId,
    progress: RunStepProgress | undefined
  ) => void;
  onPhase?: (phase: 'gemini' | 'ffmpeg' | 'local') => void;
  onSubNote?: (stepId: RunStepId | null, note: string) => void;
  onUsage?: (delta: MediaUsageDelta) => void;
  onStatus?: (event: GeminiStatusEvent) => void;
}

export interface MediaTurnResult {
  editSpec: EditSpec;
  analysis: MediaAnalysis | null;
  mp4Blob: Blob;
  thumbBlob?: Blob;
  durationSec: number;
  durationBasis: string;
  voiceSynced: boolean;
  voiceCutsCount: number;
  qualityProfile: 'draft' | 'high';
  format: VideoFormat;
  brief: string;
  usedMediaIds: string[];
  warnings: string[];
  calls: number;
  tokens: {
    prompt: number;
    output: number;
    thinking: number;
  };
  modelName: string;
  usedBackupModel: boolean;
  elapsedMs: number;
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw new DOMException('Aborted', 'AbortError');
  }
}

function hashCacheString(input: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  for (let i = 0; i < input.length; i++) {
    const code = input.charCodeAt(i);
    h1 ^= code;
    h1 = Math.imul(h1, 0x01000193) >>> 0;
    h2 ^= code + ((i & 0xff) << 8);
    h2 = Math.imul(h2, 0x85ebca6b) >>> 0;
  }
  return `${h1.toString(16).padStart(8, '0')}${h2.toString(16).padStart(8, '0')}`;
}

function resolveEditFormat(
  preference: FormatPreference,
  mediaRecords: ReadonlyArray<MediaRecord>,
  referenceIds: ReadonlyArray<string>,
  existingFormat?: VideoFormat
): EditFormat {
  if (preference !== 'auto') {
    return preference;
  }
  const refSet = new Set(referenceIds);
  const firstVisual =
    mediaRecords.find(
      (r) => !refSet.has(r.id) && (r.kind === 'video' || r.kind === 'image')
    ) ?? mediaRecords.find((r) => r.kind === 'video' || r.kind === 'image');

  if (
    firstVisual &&
    typeof firstVisual.width === 'number' &&
    typeof firstVisual.height === 'number' &&
    firstVisual.width > 0 &&
    firstVisual.height > 0
  ) {
    const ratio = firstVisual.width / firstVisual.height;
    if (ratio >= 1.15) return '16:9';
    if (ratio <= 0.85) return '9:16';
    return '1:1';
  }

  if (existingFormat) {
    return existingFormat;
  }
  return '9:16';
}

function snapVoiceMapToSilences(
  segments: VoiceMapSegment[] | undefined,
  silences: ReadonlyArray<AudioSilenceSpan>,
  totalDuration: number
): VoiceMapSegment[] {
  if (!segments || segments.length === 0) {
    if (silences.length === 0 && totalDuration <= 0) return [];
    const cuts: VoiceMapSegment[] = [];
    let cursor = 0;
    const validEnd = totalDuration > 0 ? totalDuration : silences[silences.length - 1]?.end ?? 0;
    for (const sil of silences) {
      if (sil.midpoint - cursor >= 2.0) {
        cuts.push({
          start: Math.round(cursor * 100) / 100,
          end: Math.round(sil.midpoint * 100) / 100,
          text: '',
          topic: 'scene cut',
        });
        cursor = sil.midpoint;
      }
    }
    while (validEnd - cursor > 8) {
      const next = Math.min(validEnd, cursor + 5);
      cuts.push({
        start: Math.round(cursor * 100) / 100,
        end: Math.round(next * 100) / 100,
        text: '',
        topic: 'scene cut',
      });
      cursor = next;
    }
    if (validEnd - cursor >= 0.5) {
      cuts.push({
        start: Math.round(cursor * 100) / 100,
        end: Math.round(validEnd * 100) / 100,
        text: '',
        topic: 'closing',
      });
    }
    return cuts;
  }

  const snapped = segments.map((s) => ({ ...s }));
  for (let i = 0; i < snapped.length - 1; i++) {
    const boundary = snapped[i].end;
    let bestSilence: AudioSilenceSpan | null = null;
    let bestDiff = 0.6;
    for (const sil of silences) {
      const diff = Math.abs(sil.midpoint - boundary);
      if (diff <= bestDiff) {
        bestDiff = diff;
        bestSilence = sil;
      }
    }
    if (bestSilence) {
      const snappedTime = Math.round(bestSilence.midpoint * 100) / 100;
      if (snappedTime > snapped[i].start + 0.6 && snappedTime < snapped[i + 1].end - 0.6) {
        snapped[i].end = snappedTime;
        snapped[i + 1].start = snappedTime;
      }
    }
  }
  return snapped;
}

export async function analyzeReferenceMediaOnly(params: {
  records: MediaRecord[];
  apiKey: string;
  modelName: string;
  backupModelName?: string;
  signal?: AbortSignal;
  onStatus?: (event: GeminiStatusEvent) => void;
  onUsage?: (delta: MediaUsageDelta) => void;
}): Promise<{
  analysis: MediaAnalysis;
  referenceStyle: ProjectReferenceStyle;
  summaryLine: string;
}> {
  const signature = `ref_${params.records
    .map((r) => `${r.id}:${r.kind}:${r.size}:${r.duration ?? 0}`)
    .sort()
    .join('|')}`;
  const cacheKey = `analysis_${hashCacheString(signature)}`;
  const cached = await getMediaAnalysisCache(cacheKey).catch(() => null);
  let analysis: MediaAnalysis;
  if (cached) {
    analysis = cached;
  } else {
    const items = toAnalyzerInputItems(params.records);
    analysis = await analyzeMedia(
      items,
      params.apiKey,
      params.modelName,
      params.signal,
      {
        backupModelName: params.backupModelName,
        maxFramesPerVideo: CHAT_ANALYSIS_BUDGET.referenceMaxFramesPerVideo,
        frameWidth: CHAT_ANALYSIS_BUDGET.frameWidth,
        imageMaxSide: CHAT_ANALYSIS_BUDGET.imageMaxSide,
        jpegQuality: CHAT_ANALYSIS_BUDGET.jpegQuality,
        maxTotalMediaParts: 8,
        onStatus: params.onStatus,
      }
    );
    params.onUsage?.({
      requestsMade: 1,
      promptTokens: analysis.usageMetadata?.promptTokenCount ?? 0,
      outputTokens: analysis.usageMetadata?.candidatesTokenCount ?? 0,
      thoughtTokens: analysis.usageMetadata?.thoughtsTokenCount ?? 0,
      modelName: analysis.modelName || params.modelName,
    });
    await putMediaAnalysisCache(cacheKey, analysis).catch(() => undefined);
  }

  const firstItem = analysis.items[0];
  const referenceStyle: ProjectReferenceStyle = {
    ...(firstItem?.pacing !== undefined ? { pacing: firstItem.pacing } : {}),
    ...(firstItem?.colorGrade ? { colorGrade: firstItem.colorGrade } : {}),
    ...(firstItem?.transitionStyle
      ? { transitionStyle: firstItem.transitionStyle }
      : {}),
    ...(firstItem?.textStyle ? { textStyle: firstItem.textStyle } : {}),
    overallMood: analysis.overallMood,
    suggestedMusicStyle: analysis.suggestedMusicStyle,
  };
  const gradeLabel = firstItem?.colorGrade ?? analysis.overallMood;
  const paceLabel =
    firstItem?.pacing !== undefined
      ? firstItem.pacing > 1.3
        ? 'fast cuts'
        : firstItem.pacing < 0.6
          ? 'relaxed pacing'
          : 'medium pacing'
      : 'balanced pacing';
  const summaryLine = `${gradeLabel} look, ${paceLabel}${firstItem?.transitionStyle ? `, ${firstItem.transitionStyle} transitions` : ''}`;

  return { analysis, referenceStyle, summaryLine };
}

function toAnalyzerInputItems(
  mediaRecords: ReadonlyArray<MediaRecord>,
  preprocessedAudioMap?: Map<string, { blob: Blob; duration: number }>
): AnalyzerInputItem[] {
  return mediaRecords.map((rec) => {
    if (rec.kind === 'video') {
      return {
        mediaId: rec.id,
        kind: 'video',
        name: rec.name,
        blob: rec.blob,
        ...(rec.frames && rec.frames.length > 0 ? { frames: rec.frames } : {}),
        ...(typeof rec.duration === 'number' ? { duration: rec.duration } : {}),
      };
    }
    if (rec.kind === 'image') {
      return {
        mediaId: rec.id,
        kind: 'image',
        name: rec.name,
        blob: rec.aiBlob ?? rec.blob,
      };
    }
    if (rec.kind === 'audio') {
      const preprocessed = preprocessedAudioMap?.get(rec.id);
      const effectiveDur = preprocessed?.duration || rec.duration;
      return {
        mediaId: rec.id,
        kind: 'audio',
        name: rec.name,
        blob: preprocessed?.blob ?? rec.blob,
        ...(typeof effectiveDur === 'number' && effectiveDur > 0
          ? { duration: effectiveDur }
          : {}),
      };
    }
    const textBody =
      rec.textContent && rec.textContent.trim().length > 0
        ? rec.textContent
        : `[${rec.kind.toUpperCase()} attachment: ${rec.name}, ${formatBytes(rec.size)}]`;
    return {
      mediaId: rec.id,
      kind: 'file',
      name: rec.name,
      blob: new Blob([textBody], { type: 'text/plain' }),
    };
  });
}

function toDirectorMediaItems(
  mediaRecords: ReadonlyArray<MediaRecord>
): MediaItem[] {
  return mediaRecords.map((rec) => ({
    id: rec.id,
    mediaId: rec.id,
    kind: rec.kind,
    ...(rec.role ? { role: rec.role } : {}),
    name: rec.name,
    size: rec.size,
    ...(typeof rec.duration === 'number' ? { duration: rec.duration } : {}),
    ...(typeof rec.width === 'number' ? { width: rec.width } : {}),
    ...(typeof rec.height === 'number' ? { height: rec.height } : {}),
  }));
}

function clampHybridKitSpec(
  rawSpec: VideoSpec,
  format: EditFormat,
  maxDurationSec: number
): VideoSpec {
  const clampedTarget = Math.min(
    MAX_HYBRID_MG_DURATION_SEC,
    Math.max(MIN_SCENE_DUR_SEC, maxDurationSec)
  );
  const baseScenes = rawSpec.scenes.slice(0, 2);
  const currentTotal = baseScenes.reduce((sum, s) => sum + s.dur, 0);

  let scenes = baseScenes;
  if (scenes.length > 1 && clampedTarget < MIN_SCENE_DUR_SEC * 2) {
    scenes = [
      {
        ...scenes[0],
        dur: Math.round(clampedTarget * 10) / 10,
      },
    ];
  } else if (currentTotal > clampedTarget && currentTotal > 0) {
    const ratio = clampedTarget / currentTotal;
    scenes = scenes.map((sc) => ({
      ...sc,
      dur: Math.max(
        MIN_SCENE_DUR_SEC,
        Math.round(sc.dur * ratio * 10) / 10
      ),
    }));
  }

  return {
    ...rawSpec,
    format,
    fps: EDIT_SPEC_FPS,
    audio: { sfx: 'off', mute: true },
    scenes,
  };
}

async function renderHybridMGTrack(
  mgTrack: MGTrack,
  index: number,
  format: EditFormat,
  signal: AbortSignal | undefined,
  onProgressPct: (pct: number) => void
): Promise<{ blob: Blob; durationSec: number }> {
  if (typeof document === 'undefined') {
    throw new Error('Hybrid motion graphic rendering requires a browser.');
  }

  const parsedRaw = extractJsonFromText(mgTrack.specJson);
  const normalized = normalizeVideoSpec(parsedRaw);
  if (!normalized.ok) {
    throw new Error(
      `Invalid hybrid motion-graphic spec: ${normalized.errors.join('; ')}`
    );
  }

  const kitSpec = clampHybridKitSpec(
    normalized.spec,
    format,
    mgTrack.duration
  );
  const hasBengali = containsBengali(JSON.stringify(kitSpec.scenes));
  await ensureFonts({ timeoutMs: 4500, hasBengali });
  throwIfAborted(signal);

  const dims = getSpecDimensions(kitSpec);
  const frames = totalFrames(kitSpec);
  const durationSec = Math.max(
    MIN_SCENE_DUR_SEC,
    Math.round((frames / EDIT_SPEC_FPS) * 100) / 100
  );

  const exported = await exportCompositionToMp4({
    compositionId: `hybrid-mg-${index + 1}`,
    component: VideoFromSpec,
    inputProps: { spec: kitSpec, disableAudio: true },
    spec: kitSpec,
    durationInFrames: frames,
    fps: EDIT_SPEC_FPS,
    width: dims.width,
    height: dims.height,
    mode: 'compatibility',
    muted: true,
    signal,
    onProgress: (p) => {
      onProgressPct(p.progressPercent);
    },
  });

  return { blob: exported.blob, durationSec };
}

async function extractThumbnailFromVideoBlob(
  videoBlob: Blob
): Promise<Blob | undefined> {
  if (typeof document === 'undefined' || typeof URL === 'undefined') {
    return undefined;
  }
  const url = URL.createObjectURL(videoBlob);
  const video = document.createElement('video');
  video.preload = 'metadata';
  video.muted = true;
  video.playsInline = true;
  video.src = url;

  try {
    await new Promise<void>((resolve, reject) => {
      const timer = window.setTimeout(() => {
        cleanup();
        reject(new Error('Thumbnail load timeout'));
      }, 6000);
      const onReady = () => {
        cleanup();
        resolve();
      };
      const onError = () => {
        cleanup();
        reject(new Error('Thumbnail load error'));
      };
      const cleanup = () => {
        window.clearTimeout(timer);
        video.removeEventListener('loadeddata', onReady);
        video.removeEventListener('error', onError);
      };
      video.addEventListener('loadeddata', onReady, { once: true });
      video.addEventListener('error', onError, { once: true });
    });

    const dur =
      Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 0;
    const seekTime = dur > 0 ? Math.min(0.8, dur * 0.25) : 0;

    if (seekTime > 0) {
      await new Promise<void>((resolve) => {
        const timer = window.setTimeout(resolve, 2500);
        const onSeeked = () => {
          window.clearTimeout(timer);
          resolve();
        };
        video.addEventListener('seeked', onSeeked, { once: true });
        try {
          video.currentTime = seekTime;
        } catch {
          window.clearTimeout(timer);
          resolve();
        }
      });
    }

    const srcW = video.videoWidth || 720;
    const srcH = video.videoHeight || 1280;
    const maxSide = 480;
    const scale = Math.min(1, maxSide / Math.max(srcW, srcH));
    const width = Math.max(1, Math.round(srcW * scale));
    const height = Math.max(1, Math.round(srcH * scale));

    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return undefined;
    ctx.drawImage(video, 0, 0, width, height);

    const blob = await new Promise<Blob | null>((resolve) => {
      canvas.toBlob((b) => resolve(b), 'image/jpeg', 0.8);
    });
    return blob && blob.size > 0 ? blob : undefined;
  } catch {
    return undefined;
  } finally {
    video.removeAttribute('src');
    video.load();
    URL.revokeObjectURL(url);
  }
}

export async function runMediaTurn(
  params: RunMediaTurnParams
): Promise<MediaTurnResult> {
  const startedAt = performance.now();
  const warnings: string[] = [];
  const totalTokens = { prompt: 0, output: 0, thinking: 0 };
  let totalCalls = 0;
  let lastAnsweringModel = params.modelName;
  let usedBackupModel = false;

  // Deduplicate records while preserving order
  const uniqueRecords: MediaRecord[] = [];
  const seenIds = new Set<string>();
  for (const rec of params.mediaRecords) {
    if (!seenIds.has(rec.id)) {
      seenIds.add(rec.id);
      uniqueRecords.push(rec);
    }
  }

  // Hard caps before starting
  if (
    params.newAttachmentCount !== undefined &&
    params.newAttachmentCount > MAX_ATTACHMENTS_PER_MESSAGE
  ) {
    throw new Error(
      `You attached ${params.newAttachmentCount} files in one message; please attach at most ${MAX_ATTACHMENTS_PER_MESSAGE} items per edit.`
    );
  }

  let totalMediaBytes = 0;
  let maxSingleVideoBytes = 0;
  for (const rec of uniqueRecords) {
    totalMediaBytes += rec.size;
    if (rec.kind === 'video') {
      if (rec.size > MAX_VIDEO_BYTES) {
        throw new Error(
          `Video "${rec.name}" (${formatBytes(rec.size)}) exceeds the ${formatBytes(MAX_VIDEO_BYTES)} limit. Please trim or compress it first.`
        );
      }
      if (rec.size > maxSingleVideoBytes) {
        maxSingleVideoBytes = rec.size;
      }
    }
  }

  if (uniqueRecords.length === 0) {
    throw new Error(
      'No media files were found for this edit. Attach a video, photo, or audio clip first.'
    );
  }

  // Memory guard for low-memory browsers (<= 4 GB)
  const deviceMemoryGb =
    typeof navigator !== 'undefined'
      ? (navigator as { deviceMemory?: number }).deviceMemory
      : undefined;
  if (
    typeof deviceMemoryGb === 'number' &&
    deviceMemoryGb <= LOW_MEMORY_GB_THRESHOLD &&
    (maxSingleVideoBytes > LOW_MEMORY_SINGLE_VIDEO_WARN_BYTES ||
      totalMediaBytes > LOW_MEMORY_TOTAL_WARN_BYTES)
  ) {
    const memWarn = `This device reports ${deviceMemoryGb} GB RAM and your media totals ${formatBytes(totalMediaBytes)}; long or multi-clip renders may hit browser memory limits.`;
    warnings.push(memWarn);
    params.onSubNote?.(null, memWarn);
  }

  // Reference exclusion set (includes explicit router IDs AND MediaRecord.role === 'reference')
  const referenceSet = new Set<string>(params.route.referenceMediaIds);
  for (const rec of uniqueRecords) {
    if (rec.role === 'reference') {
      referenceSet.add(rec.id);
    }
  }
  const combinedReferenceIds = Array.from(referenceSet);

  // Voiceover audio preprocessing (mono 16 kHz MP3 @ 40 kbps) + silence detection
  const voiceoverCandidate = uniqueRecords.find(
    (rec) =>
      rec.kind === 'audio' &&
      !referenceSet.has(rec.id) &&
      (rec.role === 'voiceover' || rec.role !== 'music')
  );
  const preprocessedAudioMap = new Map<string, { blob: Blob; duration: number }>();
  let voiceSilences: AudioSilenceSpan[] = [];

  if (voiceoverCandidate) {
    params.onPhase?.('ffmpeg');
    params.onStep?.('analyze', 'running', undefined, 'Listening to your voice');
    try {
      const preprocessed = await preprocessVoiceoverAudio(
        voiceoverCandidate.blob,
        { signal: params.signal }
      );
      const effectiveDur =
        preprocessed.duration > 0
          ? preprocessed.duration
          : voiceoverCandidate.duration ?? 0;
      preprocessedAudioMap.set(voiceoverCandidate.id, {
        blob: preprocessed.blob,
        duration: effectiveDur,
      });
      if (effectiveDur > 0 && !voiceoverCandidate.duration) {
        voiceoverCandidate.duration = effectiveDur;
      }
      voiceSilences = await detectAudioSilences(preprocessed.blob, {
        noiseDb: -30,
        minSilenceSec: 0.35,
        signal: params.signal,
      });
    } catch (voErr: unknown) {
      if (isAbortError(voErr) || params.signal?.aborted) {
        throw voErr;
      }
      warnings.push(
        `Voiceover preprocessing skipped (${voErr instanceof Error ? voErr.message : String(voErr)}); using original audio.`
      );
    }
  }

  const analysisSignature = `${uniqueRecords
    .map(
      (r) =>
        `${r.id}:${r.kind}:${r.role ?? ''}:${r.size}:${r.duration ?? 0}:${r.width ?? 0}x${r.height ?? 0}`
    )
    .sort()
    .join('|')}|budget:${JSON.stringify(CHAT_ANALYSIS_BUDGET)}`;
  const analysisCacheKey = `analysis_${hashCacheString(analysisSignature)}`;

  // (a) Vision & Audio Analysis (reusing existing message analysis or IndexedDB 24h cache)
  let analysis: MediaAnalysis | null = null;
  const canReuseExistingAnalysis =
    params.route.editExisting &&
    Boolean(params.existingMediaVideo?.analysis) &&
    (params.newAttachmentCount ?? 0) === 0;

  if (canReuseExistingAnalysis) {
    analysis = params.existingMediaVideo?.analysis ?? null;
  } else {
    params.onStep?.(
      'analyze',
      'running',
      undefined,
      voiceoverCandidate ? 'Listening to your voice' : undefined
    );
    try {
      const cachedAnalysis = await getMediaAnalysisCache(analysisCacheKey).catch(
        () => null
      );
      if (cachedAnalysis) {
        analysis = cachedAnalysis;
        params.onSubNote?.('analyze', 'Reused cached media analysis');
        params.onStep?.('analyze', 'done');
      } else {
        params.onPhase?.('gemini');
        const hasRefVideo = uniqueRecords.some(
          (r) => r.kind === 'video' && referenceSet.has(r.id)
        );
        const analyzerItems = toAnalyzerInputItems(
          uniqueRecords,
          preprocessedAudioMap
        );
        analysis = await analyzeMedia(
          analyzerItems,
          params.apiKey,
          params.modelName,
          params.signal,
          {
            backupModelName: params.backupModelName,
            maxFramesPerVideo: hasRefVideo
              ? CHAT_ANALYSIS_BUDGET.referenceMaxFramesPerVideo
              : CHAT_ANALYSIS_BUDGET.maxFramesPerVideo,
            frameWidth: CHAT_ANALYSIS_BUDGET.frameWidth,
            imageMaxSide: CHAT_ANALYSIS_BUDGET.imageMaxSide,
            jpegQuality: CHAT_ANALYSIS_BUDGET.jpegQuality,
            maxTotalMediaParts: CHAT_ANALYSIS_BUDGET.maxTotalMediaParts,
            maxAudioSeconds: CHAT_ANALYSIS_BUDGET.maxAudioSeconds,
            maxAudioBytes: CHAT_ANALYSIS_BUDGET.maxAudioBytes,
            onStatus: (ev) => {
              if (ev.type === 'attempt') {
                lastAnsweringModel = ev.model;
                if (ev.isBackup) usedBackupModel = true;
              } else if (ev.type === 'fallback') {
                lastAnsweringModel = ev.toModel;
                usedBackupModel = true;
              }
              params.onStatus?.(ev);
            },
          }
        );
        totalCalls += 1;
        lastAnsweringModel = analysis.modelName || lastAnsweringModel;
        const pTok = analysis.usageMetadata?.promptTokenCount ?? 0;
        const oTok = analysis.usageMetadata?.candidatesTokenCount ?? 0;
        const tTok = analysis.usageMetadata?.thoughtsTokenCount ?? 0;
        totalTokens.prompt += pTok;
        totalTokens.output += oTok;
        totalTokens.thinking += tTok;

        params.onUsage?.({
          requestsMade: 1,
          promptTokens: pTok,
          outputTokens: oTok,
          thoughtTokens: tTok,
          modelName: lastAnsweringModel,
          usedBackup: usedBackupModel,
        });

        for (const w of analysis.warnings) {
          warnings.push(w);
          params.onSubNote?.('analyze', w);
        }

        await putMediaAnalysisCache(analysisCacheKey, analysis).catch(
          () => undefined
        );
        params.onStep?.('analyze', 'done');
      }
    } catch (err: unknown) {
      if (isAbortError(err) || params.signal?.aborted) {
        throw err;
      }
      params.onStep?.('analyze', 'failed');
      throw err;
    }
  }

  throwIfAborted(params.signal);

  // Extract script text & snapped voiceMap if voiceover exists
  const scriptText = uniqueRecords
    .filter((r) => (r.kind === 'text' || r.role === 'script') && r.textContent)
    .map((r) => r.textContent?.trim() ?? '')
    .filter(Boolean)
    .join('\n\n');

  const voiceoverAnalysisItem = (analysis?.items ?? []).find(
    (item) =>
      item.audioRole === 'voiceover' ||
      (voiceoverCandidate && item.mediaId === voiceoverCandidate.id)
  );
  const voiceoverId = voiceoverCandidate?.id ?? voiceoverAnalysisItem?.mediaId;
  const voiceoverRec = voiceoverId
    ? uniqueRecords.find((r) => r.id === voiceoverId)
    : undefined;
  const voiceoverDurationSec =
    preprocessedAudioMap.get(voiceoverId ?? '')?.duration ??
    voiceoverRec?.duration;

  const snappedVoiceMap =
    voiceoverId || voiceoverAnalysisItem?.voiceMap
      ? snapVoiceMapToSilences(
          voiceoverAnalysisItem?.voiceMap,
          voiceSilences,
          voiceoverDurationSec ?? 0
        )
      : undefined;

  // Compute target duration using priority rules
  const durationPlan = planDuration({
    userText: params.userPrompt,
    media: uniqueRecords.map((r) => ({
      kind: r.kind,
      role:
        r.id === voiceoverId
          ? 'voiceover'
          : referenceSet.has(r.id)
            ? 'reference'
            : r.role,
      duration:
        r.id === voiceoverId
          ? voiceoverDurationSec ?? r.duration
          : r.duration,
      textContent: r.textContent,
    })),
    scriptText: scriptText || undefined,
  });

  const targetSeconds =
    params.targetSecondsOverride !== undefined
      ? params.targetSecondsOverride
      : params.route.editExisting &&
          params.existingMediaVideo?.editSpec &&
          !durationPlan.isExplicit &&
          !voiceoverId
        ? Math.min(
            MAX_TIMELINE_SECONDS,
            params.existingMediaVideo.editSpec.totalSeconds
          )
        : durationPlan.seconds;
  const durationBasis =
    params.targetSecondsOverride !== undefined
      ? `adjusted to ${formatClockDuration(params.targetSecondsOverride)}`
      : durationPlan.basis;

  // (b) Plan the EditSpec via AI Edit Director (reusing 24h IndexedDB cache on retry)
  params.onStep?.('plan_edit', 'running');
  params.onPhase?.('gemini');
  const resolvedFormat = resolveEditFormat(
    params.format,
    uniqueRecords,
    combinedReferenceIds,
    params.existingMediaVideo?.format
  );

  const editSpecSignature = [
    analysisCacheKey,
    params.userPrompt.trim().toLowerCase(),
    resolvedFormat,
    String(targetSeconds),
    params.route.route,
    String(params.route.referenceOnly),
    combinedReferenceIds.slice().sort().join(','),
    params.existingMediaVideo?.id ?? '',
    scriptText.slice(0, 200),
    JSON.stringify(params.referenceStyle ?? {}),
  ].join('||');
  const editSpecCacheKey = `editspec_${hashCacheString(editSpecSignature)}`;

  let directorResult: Awaited<ReturnType<typeof generateEditSpec>>;
  try {
    const cachedSpec = await getEditSpecCache(editSpecCacheKey).catch(
      () => null
    );
    if (cachedSpec) {
      const hasVo = Boolean(voiceoverId || (snappedVoiceMap && snappedVoiceMap.length > 0));
      directorResult = {
        spec: cachedSpec.spec,
        brief: cachedSpec.brief,
        warnings: cachedSpec.warnings,
        voiceSynced: hasVo,
        voiceCutsCount: hasVo
          ? cachedSpec.spec.tracks.filter((t) => t.kind === 'video').length
          : 0,
        calls: 0,
        tokens: { prompt: 0, output: 0, thinking: 0 },
        ms: 0,
        modelName: cachedSpec.modelName,
        usedBackupModel: cachedSpec.usedBackupModel,
      };
      if (cachedSpec.modelName) {
        lastAnsweringModel = cachedSpec.modelName;
      }
      if (cachedSpec.usedBackupModel) {
        usedBackupModel = true;
      }
      for (const w of cachedSpec.warnings) {
        warnings.push(w);
      }
      params.onSubNote?.('plan_edit', 'Reused saved timeline spec');
      params.onStep?.('plan_edit', 'done');
    } else {
      directorResult = await generateEditSpec(
        {
          userRequest: params.userPrompt,
          mediaItems: toDirectorMediaItems(uniqueRecords),
          analysis,
          format: resolvedFormat,
          targetSeconds,
          durationBasis,
          language: params.language,
          referenceOnly: params.route.referenceOnly,
          referenceMediaIds: combinedReferenceIds,
          referenceStyle: params.referenceStyle,
          voiceMap: snappedVoiceMap,
          voiceoverMediaId: voiceoverId,
          voiceoverDurationSec,
          scriptText: scriptText || undefined,
          existingEditSpec: params.route.editExisting
            ? params.existingMediaVideo?.editSpec
            : undefined,
          allowHybridMG: params.route.route === 'hybrid',
          backupModelName: params.backupModelName,
          onGeminiStatus: (ev) => {
            if (ev.type === 'attempt') {
              lastAnsweringModel = ev.model;
              if (ev.isBackup) usedBackupModel = true;
            } else if (ev.type === 'fallback') {
              lastAnsweringModel = ev.toModel;
              usedBackupModel = true;
            }
            params.onStatus?.(ev);
          },
        },
        params.apiKey,
        params.modelName,
        params.signal,
        (status) => {
          if (status === 'Repairing the spec') {
            params.onSubNote?.('plan_edit', 'Repairing edit timeline spec...');
          }
        }
      );

      totalCalls += directorResult.calls;
      totalTokens.prompt += directorResult.tokens.prompt;
      totalTokens.output += directorResult.tokens.output;
      totalTokens.thinking += directorResult.tokens.thinking;
      if (directorResult.modelName) {
        lastAnsweringModel = directorResult.modelName;
      }
      if (directorResult.usedBackupModel) {
        usedBackupModel = true;
      }

      params.onUsage?.({
        requestsMade: directorResult.calls,
        promptTokens: directorResult.tokens.prompt,
        outputTokens: directorResult.tokens.output,
        thoughtTokens: directorResult.tokens.thinking,
        modelName: lastAnsweringModel,
        usedBackup: usedBackupModel,
      });

      for (const w of directorResult.warnings) {
        warnings.push(w);
      }

      await putEditSpecCache(editSpecCacheKey, {
        spec: directorResult.spec,
        brief: directorResult.brief,
        warnings: directorResult.warnings,
        modelName: directorResult.modelName,
        usedBackupModel: directorResult.usedBackupModel,
      }).catch(() => undefined);

      params.onStep?.('plan_edit', 'done');
    }
  } catch (err: unknown) {
    if (isAbortError(err) || params.signal?.aborted) {
      throw err;
    }
    params.onStep?.('plan_edit', 'failed');
    throw err;
  }

  throwIfAborted(params.signal);

  // (c) Validate EditSpec, hard-strip any reference tracks, & build media blob map
  params.onPhase?.('local');
  params.onStep?.('check_edit', 'running');
  let plannedSpec = directorResult.spec;

  // Hard-enforce reference exclusion: drop any track referencing role === 'reference'
  let droppedRefTrack = false;
  const filteredTracks: Track[] = [];
  for (const track of plannedSpec.tracks) {
    if (track.kind !== 'mg' && referenceSet.has(track.mediaId)) {
      droppedRefTrack = true;
      continue;
    }
    filteredTracks.push(track);
  }
  if (droppedRefTrack) {
    const refWarn = 'Removed reference media from timeline so only its style is applied.';
    warnings.push(refWarn);
    params.onSubNote?.('check_edit', refWarn);
    // Recompute chronological startAt on video tracks
    let cursor = 0;
    const reSequenced = filteredTracks.map((track) => {
      if (track.kind === 'video') {
        const next = { ...track, startAt: Math.round(cursor * 100) / 100 };
        cursor += Math.max(0.05, (track.outPoint - track.inPoint) / (track.speed ?? 1));
        return next;
      }
      return track;
    });
    plannedSpec = {
      ...plannedSpec,
      tracks: reSequenced,
      totalSeconds:
        cursor > 0
          ? Math.min(MAX_TIMELINE_SECONDS, Math.round(cursor * 10) / 10)
          : plannedSpec.totalSeconds,
    };
  }

  const mediaBlobs = new Map<string, Blob>();
  for (const rec of uniqueRecords) {
    if (!referenceSet.has(rec.id)) {
      mediaBlobs.set(rec.id, rec.blob);
    }
  }

  const usedMediaIdsSet = new Set<string>();
  for (const track of plannedSpec.tracks) {
    if (track.kind === 'mg') continue;
    if (!mediaBlobs.has(track.mediaId)) {
      params.onStep?.('check_edit', 'failed');
      throw new Error(
        `Edit timeline references missing or excluded media "${track.mediaId}".`
      );
    }
    usedMediaIdsSet.add(track.mediaId);
  }
  params.onStep?.('check_edit', 'done');

  throwIfAborted(params.signal);

  // (d) Render Hybrid MG segments (if any) into MP4 blobs & swap into VideoTracks
  const mgTracks = plannedSpec.tracks.filter(
    (t): t is MGTrack => t.kind === 'mg'
  );
  let executableSpec: EditSpec = plannedSpec;

  if (mgTracks.length > 0) {
    params.onStep?.('design', 'running');
    const keptMgTracks = mgTracks.slice(0, MAX_HYBRID_MG_SEGMENTS);
    if (mgTracks.length > MAX_HYBRID_MG_SEGMENTS) {
      const capWarn = `Capped motion-graphic title segments to ${MAX_HYBRID_MG_SEGMENTS}.`;
      warnings.push(capWarn);
      params.onSubNote?.('design', capWarn);
    }

    const renderedMgTracks: VideoTrack[] = [];
    for (let i = 0; i < keptMgTracks.length; i++) {
      throwIfAborted(params.signal);
      const mg = keptMgTracks[i];
      try {
        const rendered = await renderHybridMGTrack(
          mg,
          i,
          plannedSpec.format,
          params.signal,
          (pct) => {
            params.onStepProgress?.('design', {
              label: `Motion graphic ${i + 1}/${keptMgTracks.length}`,
              percent: pct,
            });
          }
        );
        const mgMediaId = `__mg_${i + 1}`;
        mediaBlobs.set(mgMediaId, rendered.blob);
        renderedMgTracks.push({
          kind: 'video',
          mediaId: mgMediaId,
          startAt: mg.startAt,
          inPoint: 0,
          outPoint: rendered.durationSec,
          volume: 0,
          fit: 'cover',
        });
      } catch (mgErr: unknown) {
        if (isAbortError(mgErr) || params.signal?.aborted) {
          throw mgErr;
        }
        const reason =
          mgErr instanceof Error ? mgErr.message : String(mgErr);
        const skipWarn = `Skipped motion-graphic segment ${i + 1} (${reason}); continuing with footage.`;
        warnings.push(skipWarn);
        params.onSubNote?.('design', skipWarn);
      }
    }

    const nonMgVideoTracks = plannedSpec.tracks.filter(
      (t): t is VideoTrack => t.kind === 'video'
    );
    const audioTracks = plannedSpec.tracks.filter(
      (t): t is AudioTrack => t.kind === 'audio'
    );
    const overlayTracks = plannedSpec.tracks.filter(
      (t): t is OverlayTrack => t.kind === 'overlay'
    );

    const combinedVideoTracks = [...nonMgVideoTracks, ...renderedMgTracks].sort(
      (a, b) => a.startAt - b.startAt
    );

    if (combinedVideoTracks.length === 0 && audioTracks.length === 0) {
      params.onStep?.('design', 'failed');
      throw new Error(
        'Motion-graphic title segment could not be rendered and no footage tracks remained.'
      );
    }

    const trimmedVideo = combinedVideoTracks.slice(
      0,
      Math.max(1, MAX_AV_TRACKS - audioTracks.length)
    );
    const nextTracks: Track[] = [
      ...trimmedVideo,
      ...audioTracks.slice(0, MAX_AV_TRACKS - trimmedVideo.length),
      ...overlayTracks,
    ];

    const reNormalized = normalizeEditSpec({
      ...plannedSpec,
      tracks: nextTracks,
    });
    if (!reNormalized.ok) {
      params.onStep?.('design', 'failed');
      throw new Error(
        `Failed to merge motion-graphic segments into timeline: ${reNormalized.errors.join('; ')}`
      );
    }
    executableSpec = reNormalized.spec;
    params.onStep?.('design', 'done');
  }

  throwIfAborted(params.signal);

  const realSpecSeconds = computeSpecDuration(executableSpec);
  const useDraftProfile =
    realSpecSeconds > LONG_RENDER_DRAFT_THRESHOLD_SEC && !params.highQuality;
  const qualityProfile: 'draft' | 'high' = useDraftProfile ? 'draft' : 'high';
  const draftMaxWidth = executableSpec.format === '9:16' ? 406 : 720;

  if (useDraftProfile) {
    const tabWarn = 'Keep this tab open while rendering.';
    warnings.push(tabWarn);
    params.onSubNote?.('render', tabWarn);
  }

  // (e) Load FFmpeg (with in-place progress) & render final MP4
  params.onPhase?.('ffmpeg');
  params.onStep?.('render', 'running', undefined, 'Rendering on your device');
  let unsubscribeFFmpeg: (() => void) | null = null;

  try {
    if (getLoadState() !== 'ready') {
      unsubscribeFFmpeg = subscribeFFmpegLoadProgress((p) => {
        params.onStepProgress?.('render', {
          label: 'Loading FFmpeg',
          percent: p.percent,
          detail: `${p.loadedMB.toFixed(1)} / ${p.totalMB.toFixed(1)} MB`,
        });
      });
      await loadFFmpeg();
    }

    throwIfAborted(params.signal);

    const mp4Blob = await renderEditSpec(
      executableSpec,
      mediaBlobs,
      (p) => {
        params.onStepProgress?.('render', {
          label: p.stage,
          percent: p.percent,
          ...(p.etaSeconds !== undefined ? { etaSeconds: p.etaSeconds } : {}),
        });
      },
      {
        fps: EDIT_SPEC_FPS,
        ...(useDraftProfile
          ? { maxWidth: draftMaxWidth, preset: 'ultrafast' as const, crf: 28 }
          : { preset: 'ultrafast' as const, crf: 23 }),
        signal: params.signal,
        onWarning: (w) => {
          warnings.push(w);
          params.onSubNote?.('render', w);
        },
      }
    );

    throwIfAborted(params.signal);

    const thumbBlob = await extractThumbnailFromVideoBlob(mp4Blob);
    params.onStepProgress?.('render', undefined);
    params.onStep?.('render', 'done');

    const finalDurationSec = Math.round(computeSpecDuration(executableSpec) * 10) / 10;

    return {
      editSpec: plannedSpec,
      analysis,
      mp4Blob,
      thumbBlob,
      durationSec: finalDurationSec,
      durationBasis,
      voiceSynced: directorResult.voiceSynced,
      voiceCutsCount: directorResult.voiceCutsCount,
      qualityProfile,
      format: executableSpec.format,
      brief: directorResult.brief,
      usedMediaIds: Array.from(usedMediaIdsSet),
      warnings,
      calls: totalCalls,
      tokens: totalTokens,
      modelName: lastAnsweringModel,
      usedBackupModel,
      elapsedMs: Math.round(performance.now() - startedAt),
    };
  } catch (err: unknown) {
    if (isAbortError(err) || params.signal?.aborted) {
      throw err;
    }
    params.onStepProgress?.('render', undefined);
    params.onStep?.('render', 'failed');
    if (isOutOfMemoryError(err)) {
      throw new Error(
        'The browser ran out of memory while editing. Try fewer or shorter clips.'
      );
    }
    throw err;
  } finally {
    unsubscribeFFmpeg?.();
  }
}

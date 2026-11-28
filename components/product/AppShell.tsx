'use client';

import React, {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from 'react';
import { WifiOff } from 'lucide-react';
import { useOnlineStatus } from '@/hooks/use-online';
import { useVisualViewportHeight } from '@/hooks/use-visual-viewport';
import { buildMultimodalTurnParts } from '@/lib/agent/context';
import {
  adjustDurationTarget,
  formatClockDuration,
  planDuration,
} from '@/lib/agent/duration';
import {
  buildLocalGreetingReply,
  isBengaliText,
  isBuildIntent,
  isPureGreeting,
  understandTurn,
  type IntentAttachmentSummary,
  type TurnIntent,
} from '@/lib/agent/intent';
import {
  analyzeReferenceMediaOnly,
  runMediaTurn,
  type MediaUsageDelta,
} from '@/lib/agent/media-executor';
import { routeTurn, type RouteTurnResult } from '@/lib/agent/media-router';
import { parseModePrefix, type AgentModeId } from '@/lib/agent/modes';
import {
  appendRunSubNote,
  appendStepSubNote,
  createAgentRun,
  createMediaAgentRun,
  loadProjectRuns,
  normalizeInterruptedRuns,
  persistRun,
  withRunFinalState,
  withRunPhase,
  withStepProgress,
  withStepStatus,
} from '@/lib/agent/runs';
import {
  buildSingleScene,
  isEndOfBuildRetryEligible,
  RETRYING_ON_BACKUP_MODEL_NOTE,
} from '@/lib/ai/animator';
import { runDirectorTurn } from '@/lib/ai/director';
import { buildThinkingConfig, isAbortError } from '@/lib/ai/gemini-client';
import {
  GeminiRequestError,
  type GeminiErrorKind,
} from '@/lib/ai/gemini-errors';
import { callGeminiWithPolicy } from '@/lib/ai/gemini-policy';
import { applyOpsToPlan } from '@/lib/ai/plan-edit';
import { getTotalDuration, validatePlanTotalDuration } from '@/lib/ai/plan-schema';
import { compileComponent, type CompiledComponentType } from '@/lib/compile';
import {
  addMessage,
  cleanupEmptyProjects,
  countProjectMessages,
  createDbId,
  createProject,
  deleteMessage,
  deleteProject,
  deriveTitleFromMessage,
  getMediaRecordsByIds,
  listMessages,
  listProjectMedia,
  markAssistantOptionAnswered,
  listProjectsWithMessageCounts,
  putMediaRecord,
  putMediaRecords,
  saveMediaVideoVersion,
  saveNewVideoBuildTurn,
  savePlanTurn,
  updateKitVideoSpecInPlace,
  updateMediaRoles,
  updateMessage,
  updateProject,
  updateProjectBrief,
} from '@/lib/db';
import { listGeminiModels, type GeminiModel } from '@/lib/gemini';
import {
  createKitHistory,
  type KitHistoryController,
} from '@/lib/kit/history';
import { applyOps } from '@/lib/kit/ops';
import { isOutOfMemoryError } from '@/lib/media/compositor';
import { terminateFFmpeg } from '@/lib/media/ffmpeg-loader';
import {
  clearStoredBackupModel,
  clearStoredModel,
  clearStoredProjectFormat,
  getStoredActiveProjectId,
  getStoredApiKey,
  getStoredAutoBackupModels,
  getStoredAutoBuild,
  getStoredBackupModel,
  getStoredCachedModels,
  getStoredDefaultFormat,
  getStoredModel,
  getStoredProjectFormat,
  getStoredUseMedia,
  setStoredActiveProjectId,
  setStoredCachedModels,
  setStoredProjectFormat,
} from '@/lib/storage';
import type {
  AgentDebugInfo,
  AgentRun,
  AssistantTextMessage,
  AttachmentRef,
  AwaitingAssetKind,
  ChatMessage,
  ErrorMessage,
  FormatPreference,
  KitVideoMessage,
  LegacyVideoMessage,
  MediaRecord,
  MediaVideoMessage,
  PlanMessage,
  Project,
  ProjectBrief,
  ProjectReferenceStyle,
  QueuedMessageDraft,
  RunErrorMessage,
  RunStepId,
  SessionUsage,
  UserTextMessage,
  VideoMessage,
  VideoSceneRecord,
  VideoStatus,
} from '@/lib/types';
import {
  isKitVideoMessage,
  isLegacyVideoMessage,
  isMediaVideoMessage,
} from '@/lib/types';
import {
  buildSceneTheme,
  computeSceneSpecHash,
  getDimensionsForFormat,
  secondsToFrames,
  VIDEO_FPS,
} from '@/lib/video/dimensions';
import { ErrorBoundary } from '@/components/ErrorBoundary';
import { Button } from '@/components/ui/Button';
import { ToastProvider, useToast } from '@/components/ui/Toast';
import { ChatPanel, type PausedBusyRetryState } from './ChatPanel';
import { Onboarding } from './Onboarding';
import { ProjectsDrawer } from './ProjectsDrawer';
import {
  SceneRuntimeProbe,
  type SceneRuntimeProbeHandle,
} from './SceneRuntimeProbe';
import { SettingsSheet } from './SettingsSheet';
import { StagePanel } from './StagePanel';
import { TopBar } from './TopBar';

function subscribeHydration(): () => void {
  return () => {};
}

const EMPTY_SESSION_USAGE: SessionUsage = {
  requestsMade: 0,
  promptTokens: 0,
  outputTokens: 0,
  thoughtTokens: 0,
};

const AUTO_RESUME_DELAYS_MS = [30_000, 60_000, 90_000] as const;

function isBusyPauseErrorKind(kind: GeminiErrorKind | undefined): boolean {
  return (
    kind === 'overloaded' ||
    kind === 'timeout' ||
    kind === 'timeout_budget' ||
    kind === 'quota_minute'
  );
}

interface PendingBusyRetryTask {
  mode: 'director' | 'media';
  project: Project;
  conversationMessages: ChatMessage[];
  userPrompt: string;
  mediaRecords: MediaRecord[];
  userMessageId: string;
  agentMode?: AgentModeId;
  route?: RouteTurnResult;
  existingIntroMsg?: AssistantTextMessage | null;
  nextAutoAttempt: number;
  retryAt: number;
  isBengali: boolean;
}

function toIntentSummaries(
  records: ReadonlyArray<MediaRecord>
): IntentAttachmentSummary[] {
  return records.map((r) => ({
    mediaId: r.id,
    kind: r.kind,
    name: r.name,
    ...(typeof r.duration === 'number' ? { duration: r.duration } : {}),
    ...(r.role ? { role: r.role } : {}),
    ...(r.textContent ? { textSnippet: r.textContent.slice(0, 220) } : {}),
  }));
}

function filterOutRenderedArtifacts(
  records: ReadonlyArray<MediaRecord>,
  conversationMessages: ReadonlyArray<ChatMessage>
): MediaRecord[] {
  const renderedIds = new Set<string>();
  for (const m of conversationMessages) {
    if (isMediaVideoMessage(m)) {
      renderedIds.add(m.mediaBlobKey);
      if (m.thumbnailMediaKey) {
        renderedIds.add(m.thumbnailMediaKey);
      }
    }
  }
  return records.filter((rec) => !renderedIds.has(rec.id));
}

function formatReferenceStyleNote(style?: ProjectReferenceStyle): string {
  if (!style) return '';
  const parts: string[] = [];
  if (style.overallMood) parts.push(`mood: ${style.overallMood}`);
  if (style.colorGrade) parts.push(`color: ${style.colorGrade}`);
  if (style.pacing !== undefined) parts.push(`pacing: ${style.pacing} cuts/sec`);
  if (style.transitionStyle) parts.push(`transitions: ${style.transitionStyle}`);
  if (style.textStyle) parts.push(`text style: ${style.textStyle}`);
  return parts.join(', ');
}

function buildMediaRouteFromIntent(params: {
  intentResult: TurnIntent;
  allProjectMedia: ReadonlyArray<MediaRecord>;
  currentAttachments: ReadonlyArray<MediaRecord>;
  messages: ReadonlyArray<ChatMessage>;
  projectBrief?: ProjectBrief;
  userText: string;
  agentMode?: AgentModeId;
}): RouteTurnResult {
  const refSet = new Set<string>(params.projectBrief?.referenceIds ?? []);
  for (const rec of params.allProjectMedia) {
    if (rec.role === 'reference') {
      refSet.add(rec.id);
    }
  }
  for (const [id, role] of Object.entries(params.intentResult.roles)) {
    if (role === 'reference') {
      refSet.add(id);
    } else if (role !== 'unknown') {
      refSet.delete(id);
    }
  }

  const hasHybridCue =
    /\b(?:intro|outro|title\s*(?:card|screen)?|titles?|lower[- ]?third|cta|call to action|motion graphics?|branding|opener|end screen)\b|ইন্ট্রো|আউট্রো|টাইটেল|মোশন গ্রাফিক্স/i.test(
      params.userText
    );

  const latestMediaVideo =
    [...params.messages]
      .reverse()
      .find((m): m is MediaVideoMessage => isMediaVideoMessage(m)) ?? null;

  const isEditExisting =
    Boolean(latestMediaVideo) &&
    (params.intentResult.intent === 'edit_existing' ||
      params.agentMode === 'sound' ||
      (params.currentAttachments.length === 0 &&
        params.intentResult.intent !== 'build_media'));

  return {
    route: hasHybridCue ? 'hybrid' : 'media',
    reason: params.intentResult.reason,
    useFootage: true,
    referenceOnly: refSet.size > 0,
    editExisting: isEditExisting,
    ...(isEditExisting && latestMediaVideo
      ? { targetMediaVideoId: latestMediaVideo.id }
      : {}),
    referenceMediaIds: Array.from(refSet),
    usedAiClassifier: false,
  };
}

function buildMediaResultSummary(params: {
  durationSec: number;
  basis: string;
  voiceSynced: boolean;
  voiceCutsCount: number;
  qualityProfile: 'draft' | 'high';
  isBn: boolean;
}): string {
  const durLabel = formatClockDuration(params.durationSec);
  if (params.isBn) {
    const base = `${params.basis} অনুযায়ী ${durLabel} দৈর্ঘ্যের ভিডিও তৈরি করেছি।`;
    const voicePart =
      params.voiceSynced && params.voiceCutsCount > 0
        ? ` আপনার ভয়েসের সাথে ${params.voiceCutsCount}টি কাট সিঙ্ক করা হয়েছে।`
        : '';
    const draftPart =
      params.qualityProfile === 'draft'
        ? ' দ্রুত প্রিভিউর জন্য এটি ড্রাফট কোয়ালিটিতে রেন্ডার হয়েছে — চাইলে "High quality" বাটনে চাপ দিন।'
        : '';
    return `${base}${voicePart}${draftPart}`;
  }
  const base = `Made a ${durLabel} video based on ${params.basis}.`;
  const voicePart =
    params.voiceSynced && params.voiceCutsCount > 0
      ? ` Synced ${params.voiceCutsCount} cuts to your voice.`
      : '';
  const draftPart =
    params.qualityProfile === 'draft'
      ? ' Rendered in fast draft quality — tap High quality on the video card when ready.'
      : '';
  return `${base}${voicePart}${draftPart}`;
}

function compileVideosFromMessages(
  msgs: ChatMessage[]
): Record<string, Record<string, CompiledComponentType>> {
  const compiledMap: Record<string, Record<string, CompiledComponentType>> = {};
  for (const msg of msgs) {
    if (!isLegacyVideoMessage(msg) || msg.status === 'superseded') continue;
    const perScene: Record<string, CompiledComponentType> = {};
    for (const scene of msg.scenes) {
      if ((scene.status === 'ok' || scene.status === 'outdated') && scene.code) {
        const res = compileComponent(scene.code);
        if (res.ok) {
          perScene[scene.sceneId] = res.component;
        }
      }
    }
    compiledMap[msg.id] = perScene;
  }
  return compiledMap;
}

async function normalizeInterruptedBuilds(
  msgs: ChatMessage[]
): Promise<ChatMessage[]> {
  let changed = false;
  const normalized: ChatMessage[] = [];

  for (const msg of msgs) {
    if (isLegacyVideoMessage(msg) && msg.status === 'building') {
      changed = true;
      const updatedScenes: VideoSceneRecord[] = msg.scenes.map((scene) => {
        if (
          scene.status === 'pending' ||
          scene.status === 'writing' ||
          scene.status === 'checking' ||
          scene.status === 'repairing'
        ) {
          return {
            ...scene,
            status: 'pending',
            statusNote: 'Interrupted',
            error: undefined,
          };
        }
        return scene;
      });
      const fixedMsg: VideoMessage = {
        ...msg,
        status: 'paused',
        pauseReason: 'stopped',
        scenes: updatedScenes,
        finishedAt: msg.finishedAt ?? Date.now(),
      };
      await updateMessage(fixedMsg);
      normalized.push(fixedMsg);
    } else {
      normalized.push(msg);
    }
  }

  return changed ? normalized : msgs;
}

function WorkspaceShell() {
  const isOnline = useOnlineStatus();
  const vvHeight = useVisualViewportHeight();
  const { showToast } = useToast();

  const hydrated = useSyncExternalStore(
    subscribeHydration,
    () => true,
    () => false
  );

  const [apiKey, setApiKey] = useState<string>(() =>
    typeof window !== 'undefined' ? getStoredApiKey() : ''
  );
  const [selectedModel, setSelectedModel] = useState<string>(() =>
    typeof window !== 'undefined' ? getStoredModel() : ''
  );
  const [backupModel, setBackupModel] = useState<string>(() =>
    typeof window !== 'undefined' ? getStoredBackupModel() : ''
  );
  const [autoBuild, setAutoBuild] = useState<boolean>(() =>
    typeof window !== 'undefined' ? getStoredAutoBuild() : true
  );
  const [useMedia, setUseMedia] = useState<boolean>(() =>
    typeof window !== 'undefined' ? getStoredUseMedia() : true
  );
  const [autoBackupModels, setAutoBackupModels] = useState<boolean>(() =>
    typeof window !== 'undefined' ? getStoredAutoBackupModels() : true
  );
  const [defaultFormat, setDefaultFormat] = useState<FormatPreference>(() =>
    typeof window !== 'undefined' ? getStoredDefaultFormat() : 'auto'
  );
  const [draftFormatOverride, setDraftFormatOverride] =
    useState<FormatPreference | null>(null);
  const [activeProjectFormatPref, setActiveProjectFormatPref] =
    useState<FormatPreference | null>(null);
  const [models, setModels] = useState<GeminiModel[]>(() =>
    typeof window !== 'undefined' ? getStoredCachedModels() : []
  );
  const [pausedBusyRetry, setPausedBusyRetry] =
    useState<PausedBusyRetryState | null>(null);
  const [busyRetryTicket, setBusyRetryTicket] = useState(0);

  const [projects, setProjects] = useState<Project[]>([]);
  const [messageCountByProjectId, setMessageCountByProjectId] = useState<
    Record<string, number>
  >({});
  const [loadingProjects, setLoadingProjects] = useState(true);
  const [activeProjectId, setActiveProjectId] = useState<string | null>(null);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [runsById, setRunsById] = useState<Record<string, AgentRun>>({});
  const [activeRun, setActiveRun] = useState<AgentRun | null>(null);
  const [queuedDrafts, setQueuedDrafts] = useState<QueuedMessageDraft[]>([]);
  const [cachedMediaById, setCachedMediaById] = useState<
    Record<string, MediaRecord>
  >({});
  const [loadingMessages, setLoadingMessages] = useState(false);
  const [thinkingStartedAt, setThinkingStartedAt] = useState<number | null>(null);
  const [compiledByVideoId, setCompiledByVideoId] = useState<
    Record<string, Record<string, CompiledComponentType>>
  >({});
  const [buildingVideoMessageId, setBuildingVideoMessageId] = useState<
    string | null
  >(null);
  const [activeVideoStatusDetail, setActiveVideoStatusDetail] = useState<
    string | null
  >(null);
  const [activeVideoWaitStartedAt, setActiveVideoWaitStartedAt] = useState<
    number | null
  >(null);

  const [sessionUsage, setSessionUsage] =
    useState<SessionUsage>(EMPTY_SESSION_USAGE);

  const [projectsOpen, setProjectsOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [focusComposerSignal, setFocusComposerSignal] = useState(0);

  const abortControllerRef = useRef<AbortController | null>(null);
  const videoAbortControllerRef = useRef<AbortController | null>(null);
  const probeRef = useRef<SceneRuntimeProbeHandle | null>(null);
  const activeProjectIdRef = useRef<string | null>(activeProjectId);
  const queuedDraftsRef = useRef<QueuedMessageDraft[]>([]);
  const handledRuntimeErrorsRef = useRef<Set<string>>(new Set());
  const kitHistoryRef = useRef<Map<string, KitHistoryController>>(new Map());
  const pendingBusyRetryRef = useRef<PendingBusyRetryTask | null>(null);
  const triggerBusyRetryNowRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    activeProjectIdRef.current = activeProjectId;
  }, [activeProjectId]);

  useEffect(() => {
    queuedDraftsRef.current = queuedDrafts;
  }, [queuedDrafts]);

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
      videoAbortControllerRef.current?.abort();
      pendingBusyRetryRef.current = null;
    };
  }, []);

  const effectiveApiKey = hydrated ? apiKey || getStoredApiKey() : '';
  const effectiveModel = hydrated ? selectedModel || getStoredModel() : '';
  const effectiveBackupModel = hydrated
    ? backupModel || getStoredBackupModel()
    : '';

  useEffect(() => {
    if (!hydrated || !effectiveApiKey) return;
    let cancelled = false;
    const cached = getStoredCachedModels();
    if (cached.length > 0) {
      queueMicrotask(() => {
        if (!cancelled) {
          setModels((prev) => (prev.length > 0 ? prev : cached));
        }
      });
      return () => {
        cancelled = true;
      };
    }

    const controller = new AbortController();
    void listGeminiModels(effectiveApiKey, { signal: controller.signal })
      .then((res) => {
        if (cancelled || controller.signal.aborted) return;
        const capable = res.models.filter((m) =>
          m.supportedGenerationMethods.includes('generateContent')
        );
        if (capable.length > 0) {
          setStoredCachedModels(capable);
          setModels(capable);
        }
      })
      .catch(() => {
        // Silent background warmup; settings refresh reports interactive errors
      });

    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [effectiveApiKey, hydrated]);

  const clearBusyRetryState = useCallback(() => {
    pendingBusyRetryRef.current = null;
    setPausedBusyRetry(null);
  }, []);

  const scheduleBusyRetry = useCallback(
    (task: Omit<PendingBusyRetryTask, 'retryAt'>) => {
      const delayMs =
        AUTO_RESUME_DELAYS_MS[
          Math.min(
            AUTO_RESUME_DELAYS_MS.length - 1,
            Math.max(0, task.nextAutoAttempt - 1)
          )
        ];
      const retryAt = Date.now() + delayMs;
      pendingBusyRetryRef.current = {
        ...task,
        retryAt,
      };
      setPausedBusyRetry({
        attemptNumber: task.nextAutoAttempt,
        maxAttempts: AUTO_RESUME_DELAYS_MS.length,
        secondsRemaining: Math.ceil(delayMs / 1000),
        isBengali: task.isBengali,
      });
      setBusyRetryTicket((n) => n + 1);
    },
    []
  );

  const handleRetryBusyNow = useCallback(() => {
    triggerBusyRetryNowRef.current?.();
  }, []);

  const handleCancelBusyRetry = useCallback(() => {
    clearBusyRetryState();
    setQueuedDrafts((prev) =>
      prev.map((d) =>
        d.status === 'queued' ? { ...d, status: 'paused_failed' } : d
      )
    );
  }, [clearBusyRetryState]);

  useEffect(() => {
    if (busyRetryTicket === 0 || !pendingBusyRetryRef.current) {
      return;
    }

    const intervalId = window.setInterval(() => {
      const task = pendingBusyRetryRef.current;
      if (!task) {
        window.clearInterval(intervalId);
        setPausedBusyRetry(null);
        return;
      }
      const remainingMs = task.retryAt - Date.now();
      if (remainingMs <= 0) {
        window.clearInterval(intervalId);
        triggerBusyRetryNowRef.current?.();
        return;
      }
      const nextSeconds = Math.max(1, Math.ceil(remainingMs / 1000));
      setPausedBusyRetry((prev) => {
        if (!prev || prev.secondsRemaining === nextSeconds) {
          return prev;
        }
        return {
          ...prev,
          secondsRemaining: nextSeconds,
        };
      });
    }, 500);

    return () => {
      window.clearInterval(intervalId);
    };
  }, [busyRetryTicket]);

  const abortInFlight = useCallback(() => {
    clearBusyRetryState();
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
    if (videoAbortControllerRef.current) {
      videoAbortControllerRef.current.abort();
      videoAbortControllerRef.current = null;
    }
    terminateFFmpeg();
    setThinkingStartedAt(null);
    setActiveRun((prev) => {
      if (prev) {
        const paused = withRunFinalState(prev, {
          status: 'paused',
          statusNote: 'Stopped',
        });
        void persistRun(paused);
        setRunsById((map) => ({ ...map, [paused.id]: paused }));
      }
      return null;
    });
    setQueuedDrafts((prev) =>
      prev.map((d) =>
        d.status === 'queued' ? { ...d, status: 'paused_failed' } : d
      )
    );
    setBuildingVideoMessageId(null);
    setActiveVideoStatusDetail(null);
    setActiveVideoWaitStartedAt(null);
  }, [clearBusyRetryState]);

  const refreshProjectsList = useCallback(async () => {
    const rows = await listProjectsWithMessageCounts();
    const counts: Record<string, number> = {};
    const list: Project[] = [];
    for (const row of rows) {
      list.push(row.project);
      counts[row.project.id] = row.messageCount;
    }
    setProjects(list);
    setMessageCountByProjectId(counts);
  }, []);

  const loadWorkspaceProjects = useCallback(async () => {
    abortInFlight();
    const nonEmpty = await cleanupEmptyProjects();
    const counts: Record<string, number> = {};
    for (const project of nonEmpty) {
      counts[project.id] = 1;
    }
    setProjects(nonEmpty);
    setMessageCountByProjectId(counts);

    const savedId = getStoredActiveProjectId();
    const match = nonEmpty.find((p) => p.id === savedId) ?? nonEmpty[0] ?? null;
    const nextId = match?.id ?? null;
    setActiveProjectId(nextId);
    setStoredActiveProjectId(nextId);
    setDraftFormatOverride(null);
    setActiveProjectFormatPref(
      nextId
        ? getStoredProjectFormat(nextId) ??
            match?.format ??
            getStoredDefaultFormat()
        : null
    );
    setLoadingProjects(false);

    if (nextId) {
      setLoadingMessages(true);
      await normalizeInterruptedRuns(nextId);
      const [rawMsgs, projectRuns] = await Promise.all([
        listMessages(nextId),
        loadProjectRuns(nextId),
      ]);
      const msgs = await normalizeInterruptedBuilds(rawMsgs);
      const runMap: Record<string, AgentRun> = {};
      for (const r of projectRuns) {
        runMap[r.id] = r;
      }
      setRunsById(runMap);
      setMessages(msgs);
      setQueuedDrafts([]);
      setMessageCountByProjectId((prev) => ({
        ...prev,
        [nextId]: msgs.length,
      }));
      setCompiledByVideoId(compileVideosFromMessages(msgs));
      setLoadingMessages(false);
    } else {
      setMessages([]);
      setRunsById({});
      setQueuedDrafts([]);
      setCachedMediaById({});
      setCompiledByVideoId({});
    }
  }, [abortInFlight]);

  useEffect(() => {
    if (!effectiveApiKey) return;
    let active = true;
    cleanupEmptyProjects()
      .then(async (nonEmpty) => {
        if (!active) return;
        const rows = await listProjectsWithMessageCounts();
        if (!active) return;
        const counts: Record<string, number> = {};
        for (const row of rows) {
          counts[row.project.id] = row.messageCount;
        }
        setProjects(nonEmpty);
        setMessageCountByProjectId(counts);
        const savedId = getStoredActiveProjectId();
        const match =
          nonEmpty.find((p) => p.id === savedId) ?? nonEmpty[0] ?? null;
        const nextId = match?.id ?? null;
        setActiveProjectId(nextId);
        setStoredActiveProjectId(nextId);
        setDraftFormatOverride(null);
        setActiveProjectFormatPref(
          nextId
            ? getStoredProjectFormat(nextId) ??
                match?.format ??
                getStoredDefaultFormat()
            : null
        );
        setLoadingProjects(false);

        if (nextId) {
          setLoadingMessages(true);
          await normalizeInterruptedRuns(nextId);
          const [rawMsgs, projectRuns] = await Promise.all([
            listMessages(nextId),
            loadProjectRuns(nextId),
          ]);
          const msgs = await normalizeInterruptedBuilds(rawMsgs);
          if (!active) return;
          const runMap: Record<string, AgentRun> = {};
          for (const r of projectRuns) {
            runMap[r.id] = r;
          }
          setRunsById(runMap);
          setMessages(msgs);
          setCompiledByVideoId(compileVideosFromMessages(msgs));
          setLoadingMessages(false);
        } else {
          setMessages([]);
          setRunsById({});
          setCompiledByVideoId({});
        }
      })
      .catch(() => {
        if (active) {
          setLoadingProjects(false);
          setLoadingMessages(false);
        }
      });

    return () => {
      active = false;
    };
  }, [effectiveApiKey]);

  const activeProject =
    projects.find((p) => p.id === activeProjectId) ?? null;

  const composerFormat: FormatPreference = activeProject
    ? activeProjectFormatPref ?? activeProject.format ?? defaultFormat
    : draftFormatOverride ?? defaultFormat;

  const drawerProjects = useMemo(
    () => projects.filter((p) => (messageCountByProjectId[p.id] ?? 0) > 0),
    [projects, messageCountByProjectId]
  );

  const handleSelectProject = async (id: string) => {
    const leavingId = activeProjectId;
    if (id !== leavingId) {
      abortInFlight();
      setQueuedDrafts([]);
      if (leavingId) {
        const leavingCount = await countProjectMessages(leavingId);
        if (leavingCount === 0) {
          await deleteProject(leavingId);
          setProjects((prev) => prev.filter((p) => p.id !== leavingId));
          setMessageCountByProjectId((prev) => {
            const next = { ...prev };
            delete next[leavingId];
            return next;
          });
        }
      }
    }
    const selectedProject = projects.find((p) => p.id === id) ?? null;
    setActiveProjectId(id);
    setStoredActiveProjectId(id);
    setDraftFormatOverride(null);
    setActiveProjectFormatPref(
      getStoredProjectFormat(id) ?? selectedProject?.format ?? defaultFormat
    );
    setLoadingMessages(true);
    try {
      await normalizeInterruptedRuns(id);
      const [rawMsgs, projectRuns] = await Promise.all([
        listMessages(id),
        loadProjectRuns(id),
      ]);
      const msgs = await normalizeInterruptedBuilds(rawMsgs);
      const runMap: Record<string, AgentRun> = {};
      for (const r of projectRuns) {
        runMap[r.id] = r;
      }
      setRunsById(runMap);
      setMessages(msgs);
      setMessageCountByProjectId((prev) => ({
        ...prev,
        [id]: msgs.length,
      }));
      setCompiledByVideoId(compileVideosFromMessages(msgs));
    } finally {
      setLoadingMessages(false);
    }
  };

  const handleNewProject = () => {
    setProjectsOpen(false);
    setDraftFormatOverride(null);
    setActiveProjectFormatPref(null);
    if (messages.length === 0) {
      setFocusComposerSignal((n) => n + 1);
      return;
    }

    abortInFlight();
    setQueuedDrafts([]);
    activeProjectIdRef.current = null;
    setActiveProjectId(null);
    setStoredActiveProjectId(null);
    setMessages([]);
    setRunsById({});
    setCompiledByVideoId({});
    setFocusComposerSignal((n) => n + 1);
  };

  const handleRenameProject = async (id: string, title: string) => {
    const updated = await updateProject(id, { title });
    setProjects((prev) =>
      prev
        .map((p) => (p.id === id ? updated : p))
        .sort((a, b) => b.updatedAt - a.updatedAt)
    );
  };

  const handleComposerFormatChange = useCallback(
    async (nextFormat: FormatPreference) => {
      if (!activeProject) {
        setDraftFormatOverride(nextFormat);
        return;
      }
      setStoredProjectFormat(activeProject.id, nextFormat);
      setActiveProjectFormatPref(nextFormat);
      if (nextFormat !== 'auto' && activeProject.format !== nextFormat) {
        const updated = await updateProject(activeProject.id, {
          format: nextFormat,
        });
        setProjects((prev) =>
          prev.map((p) => (p.id === updated.id ? updated : p))
        );
      }
    },
    [activeProject]
  );

  const handleDeleteProject = async (id: string) => {
    if (activeProjectId === id) {
      abortInFlight();
    }
    await deleteProject(id);
    clearStoredProjectFormat(id);
    const remaining = projects.filter((p) => p.id !== id);
    setProjects(remaining);
    setMessageCountByProjectId((prev) => {
      const next = { ...prev };
      delete next[id];
      return next;
    });

    if (activeProjectId === id) {
      const next =
        remaining.find((p) => (messageCountByProjectId[p.id] ?? 0) > 0) ??
        remaining[0] ??
        null;
      setActiveProjectId(next?.id ?? null);
      setStoredActiveProjectId(next?.id ?? null);
      setDraftFormatOverride(null);
      setActiveProjectFormatPref(
        next
          ? getStoredProjectFormat(next.id) ?? next.format ?? defaultFormat
          : null
      );
      if (next) {
        const rawMsgs = await listMessages(next.id);
        const msgs = await normalizeInterruptedBuilds(rawMsgs);
        setMessages(msgs);
        setCompiledByVideoId(compileVideosFromMessages(msgs));
      } else {
        setMessages([]);
        setCompiledByVideoId({});
      }
    }
    showToast('Project deleted', 'info');
  };

  const executeDirectorTurnRef = useRef<
    ((
      targetProject: Project,
      conversationMessages: ChatMessage[],
      userPrompt: string,
      mediaRecords: MediaRecord[],
      userMessageId: string,
      options?: {
        autoBusyAttempt?: number;
        agentMode?: AgentModeId;
        planOnly?: boolean;
        targetSecondsOverride?: number;
      }
    ) => Promise<void>) | null
  >(null);

  const executeMediaTurnRef = useRef<
    ((
      targetProject: Project,
      conversationMessages: ChatMessage[],
      userPrompt: string,
      newMediaRecords: MediaRecord[],
      userMessageId: string,
      route: RouteTurnResult,
      options?: {
        autoBusyAttempt?: number;
        existingIntroMsg?: AssistantTextMessage | null;
        agentMode?: AgentModeId;
        targetSecondsOverride?: number;
        highQuality?: boolean;
      }
    ) => Promise<void>) | null
  >(null);

  useEffect(() => {
    triggerBusyRetryNowRef.current = () => {
      const task = pendingBusyRetryRef.current;
      if (!task) return;
      clearBusyRetryState();
      if (task.mode === 'media' && task.route && executeMediaTurnRef.current) {
        void executeMediaTurnRef.current(
          task.project,
          task.conversationMessages,
          task.userPrompt,
          task.mediaRecords,
          task.userMessageId,
          task.route,
          {
            autoBusyAttempt: task.nextAutoAttempt,
            existingIntroMsg: task.existingIntroMsg ?? null,
            agentMode: task.agentMode,
          }
        );
        return;
      }
      if (executeDirectorTurnRef.current) {
        void executeDirectorTurnRef.current(
          task.project,
          task.conversationMessages,
          task.userPrompt,
          task.mediaRecords,
          task.userMessageId,
          {
            autoBusyAttempt: task.nextAutoAttempt,
            agentMode: task.agentMode,
            planOnly: task.agentMode === 'plan',
          }
        );
      }
    };
  }, [clearBusyRetryState]);

  const startVideoBuildRef = useRef<
    ((
      targetProject: Project,
      planMsg: PlanMessage,
      currentMessages: ChatMessage[],
      minCreatedAt?: number
    ) => Promise<void>) | null
  >(null);

  const dispatchUserTurnImmediate = useCallback(
    async (
      rawContent: string,
      attachments: Array<Omit<MediaRecord, 'projectId'>>,
      explicitMode?: AgentModeId
    ): Promise<boolean> => {
      if (!effectiveApiKey) {
        return false;
      }

      if (!effectiveModel) {
        setSettingsOpen(true);
        showToast('Select a Gemini model in Settings first.', 'info');
        return false;
      }

      const prefixParsed = parseModePrefix(rawContent);
      const resolvedMode = explicitMode ?? prefixParsed.mode;
      const content = explicitMode ? rawContent : prefixParsed.cleanText;

      let targetProject = activeProject;
      const existingMessages = messages;
      const titleSource =
        content.trim() || attachments[0]?.name || 'Media project';

      if (!targetProject) {
        const chosenFormatPref = draftFormatOverride ?? defaultFormat;
        targetProject = await createProject({
          format: chosenFormatPref === 'auto' ? '16:9' : chosenFormatPref,
          type: 'Explainer',
          title: deriveTitleFromMessage(titleSource),
        });
        setStoredProjectFormat(targetProject.id, chosenFormatPref);
        setActiveProjectFormatPref(chosenFormatPref);
        setDraftFormatOverride(null);
        activeProjectIdRef.current = targetProject.id;
        setActiveProjectId(targetProject.id);
        setStoredActiveProjectId(targetProject.id);
        setProjects((prev) => [targetProject!, ...prev]);
      } else if (
        (targetProject.title === 'Untitled video' ||
          targetProject.title === 'New project' ||
          targetProject.title === 'New chat') &&
        !existingMessages.some((m) => m.type === 'user_text')
      ) {
        targetProject = await updateProject(targetProject.id, {
          title: deriveTitleFromMessage(titleSource),
        });
      }

      const fullMediaRecords: MediaRecord[] = attachments.map((att) => ({
        ...att,
        projectId: targetProject!.id,
      }));

      if (fullMediaRecords.length > 0) {
        await putMediaRecords(fullMediaRecords);
        setCachedMediaById((prev) => {
          const next = { ...prev };
          for (const rec of fullMediaRecords) {
            next[rec.id] = rec;
          }
          return next;
        });
      }

      const attachmentRefs: AttachmentRef[] = fullMediaRecords.map((rec) => ({
        mediaId: rec.id,
        kind: rec.kind,
        name: rec.name,
        mime: rec.mime,
        size: rec.size,
        ...(rec.width !== undefined ? { width: rec.width } : {}),
        ...(rec.height !== undefined ? { height: rec.height } : {}),
        ...(rec.duration !== undefined ? { duration: rec.duration } : {}),
      }));

      const userMsg = await addMessage({
        projectId: targetProject.id,
        type: 'user_text',
        content,
        ...(resolvedMode ? { mode: resolvedMode } : {}),
        ...(attachmentRefs.length > 0 ? { attachments: attachmentRefs } : {}),
      });

      const updatedHistory: ChatMessage[] = [...existingMessages, userMsg];
      setMessages(updatedHistory);
      await refreshProjectsList();

      // Instant local greeting (zero runs/AI calls) when no brief or attachments exist
      if (
        fullMediaRecords.length === 0 &&
        !targetProject.brief &&
        (!resolvedMode || resolvedMode === 'agent') &&
        isPureGreeting(content)
      ) {
        const greetingReply = await addMessage({
          projectId: targetProject.id,
          type: 'assistant_text',
          content: buildLocalGreetingReply(content),
          createdAt: Math.max(Date.now(), userMsg.createdAt + 1),
        });
        if (activeProjectIdRef.current === targetProject.id) {
          setMessages([...updatedHistory, greetingReply]);
        }
        await refreshProjectsList();
        return true;
      }

      const latestActivePlanMsg =
        [...existingMessages]
          .reverse()
          .find(
            (m): m is PlanMessage =>
              m.type === 'plan' && m.status !== 'superseded'
          ) ?? null;

      const latestMediaVideoMsg =
        [...existingMessages]
          .reverse()
          .find((m): m is MediaVideoMessage => isMediaVideoMessage(m)) ?? null;

      const planIsFresherThanMedia =
        latestActivePlanMsg !== null &&
        (!latestMediaVideoMsg ||
          latestActivePlanMsg.createdAt >= latestMediaVideoMsg.createdAt);

      if (
        fullMediaRecords.length === 0 &&
        !targetProject.brief &&
        (!resolvedMode || resolvedMode === 'agent') &&
        !content.includes('?') &&
        planIsFresherThanMedia &&
        isBuildIntent(
          content,
          latestActivePlanMsg ? latestActivePlanMsg.plan : null
        ) &&
        latestActivePlanMsg
      ) {
        const lastUserMessageBeforeThis = [...existingMessages]
          .reverse()
          .find((m): m is UserTextMessage => m.type === 'user_text');
        const useBengali =
          isBengaliText(content) ||
          (lastUserMessageBeforeThis
            ? isBengaliText(lastUserMessageBeforeThis.content)
            : false);
        const startMessageText = useBengali
          ? 'ভিডিও বানানো শুরু করছি…'
          : 'Starting the build…';

        const assistantStartMsg = await addMessage({
          projectId: targetProject.id,
          type: 'assistant_text',
          content: startMessageText,
          createdAt: Math.max(Date.now(), userMsg.createdAt + 1),
        });
        const historyWithStart: ChatMessage[] = [
          ...updatedHistory,
          assistantStartMsg,
        ];
        if (activeProjectIdRef.current === targetProject.id) {
          setMessages(historyWithStart);
        }
        await refreshProjectsList();

        if (startVideoBuildRef.current) {
          void startVideoBuildRef.current(
            targetProject,
            latestActivePlanMsg,
            historyWithStart,
            assistantStartMsg.createdAt + 1
          );
        }
        return true;
      }

      const targetProjectCaptured = targetProject;
      void (async () => {
        const intakeController = new AbortController();
        abortControllerRef.current = intakeController;
        setThinkingStartedAt(Date.now());

        let intakeRun = withRunPhase(
          withStepStatus(
            createAgentRun({
              projectId: targetProjectCaptured.id,
              userMessageId: userMsg.id,
              userPrompt: content,
              hasAttachments: fullMediaRecords.length > 0,
              modelName: effectiveModel,
              requestedModelName: effectiveModel,
            }),
            'understand',
            'running'
          ),
          'local'
        );
        setActiveRun(intakeRun);

        const updateIntakeRun = (mutator: (prev: AgentRun) => AgentRun) => {
          intakeRun = mutator(intakeRun);
          if (
            !intakeController.signal.aborted &&
            activeProjectIdRef.current === targetProjectCaptured.id
          ) {
            setActiveRun(intakeRun);
          }
        };

        const syncProjectsState = (updatedProj: Project) => {
          setProjects((prev) =>
            prev.map((p) => (p.id === updatedProj.id ? updatedProj : p))
          );
        };

        try {
          const rawProjectMedia = await listProjectMedia(targetProjectCaptured.id);
          const allInputMedia = filterOutRenderedArtifacts(
            rawProjectMedia,
            existingMessages
          );
          const mergedById = new Map<string, MediaRecord>();
          for (const rec of [...allInputMedia, ...fullMediaRecords]) {
            mergedById.set(rec.id, rec);
          }
          const combinedProjectMedia = Array.from(mergedById.values());

          const intentResult = await understandTurn({
            userText: content,
            mode: resolvedMode,
            currentAttachments: toIntentSummaries(fullMediaRecords),
            projectMedia: toIntentSummaries(combinedProjectMedia),
            messages: existingMessages,
            projectBrief: targetProjectCaptured.brief,
            lastActivePlan: latestActivePlanMsg?.plan ?? null,
            useMediaEnabled: useMedia,
            apiKey: effectiveApiKey,
            modelName: effectiveModel,
            backupModelName: effectiveBackupModel || undefined,
            signal: intakeController.signal,
            onStatus: (ev) => {
              if (ev.type === 'attempt') {
                updateIntakeRun((r) =>
                  withRunPhase(
                    {
                      ...r,
                      modelName: ev.model,
                      usedBackupModel: r.usedBackupModel || ev.isBackup,
                    },
                    'gemini'
                  )
                );
              } else if (ev.type === 'waiting') {
                updateIntakeRun((r) =>
                  appendRunSubNote(r, 'Waiting for Google model...')
                );
              }
            },
          });

          if (intakeController.signal.aborted) return;

          if (intentResult.usage) {
            updateIntakeRun((r) => ({
              ...r,
              modelName: intentResult.usage?.modelName ?? r.modelName,
              usedBackupModel:
                r.usedBackupModel || Boolean(intentResult.usage?.usedBackup),
              usage: {
                requests: r.usage.requests + (intentResult.usage?.requests ?? 0),
                promptTokens:
                  r.usage.promptTokens + (intentResult.usage?.promptTokens ?? 0),
                outputTokens:
                  r.usage.outputTokens + (intentResult.usage?.outputTokens ?? 0),
                thoughtTokens:
                  r.usage.thoughtTokens + (intentResult.usage?.thoughtTokens ?? 0),
              },
            }));
            setSessionUsage((prev) => ({
              requestsMade: prev.requestsMade + (intentResult.usage?.requests ?? 0),
              promptTokens: prev.promptTokens + (intentResult.usage?.promptTokens ?? 0),
              outputTokens: prev.outputTokens + (intentResult.usage?.outputTokens ?? 0),
              thoughtTokens:
                (prev.thoughtTokens ?? 0) + (intentResult.usage?.thoughtTokens ?? 0),
            }));
          }

          // Persist inferred roles onto MediaRecords & cachedMediaById
          if (Object.keys(intentResult.roles).length > 0) {
            await updateMediaRoles(intentResult.roles);
            for (const rec of combinedProjectMedia) {
              const assigned = intentResult.roles[rec.id];
              if (assigned) {
                rec.role = assigned;
              }
            }
            setCachedMediaById((prev) => {
              const next = { ...prev };
              for (const [id, role] of Object.entries(intentResult.roles)) {
                if (next[id]) {
                  next[id] = { ...next[id], role };
                }
              }
              return next;
            });
          }

          const isBn = isBengaliText(content);
          const newlyAnnotatedRefs: AttachmentRef[] = attachmentRefs.map((ref) => {
            const role = intentResult.roles[ref.mediaId];
            return role ? { ...ref, role } : ref;
          });
          if (newlyAnnotatedRefs.length > 0 && userMsg.type === 'user_text') {
            const updatedUserMsg: UserTextMessage = {
              ...userMsg,
              attachments: newlyAnnotatedRefs,
            };
            await updateMessage(updatedUserMsg);
            if (activeProjectIdRef.current === targetProjectCaptured.id) {
              setMessages((prev) =>
                prev.map((m) => (m.id === updatedUserMsg.id ? updatedUserMsg : m))
              );
            }
          }

          const newReferenceIds = Object.entries(intentResult.roles)
            .filter(([, role]) => role === 'reference')
            .map(([id]) => id);
          const mergedRefIds = Array.from(
            new Set([
              ...(targetProjectCaptured.brief?.referenceIds ?? []),
              ...newReferenceIds,
            ])
          );

          // ── REFERENCE ONLY ─────────────────────────────────────────────
          if (intentResult.intent === 'reference_only') {
            const visualRefs = combinedProjectMedia.filter(
              (r) =>
                (r.kind === 'video' || r.kind === 'image') &&
                (mergedRefIds.includes(r.id) || r.role === 'reference')
            );
            const targetRefRecords =
              visualRefs.length > 0
                ? visualRefs
                : fullMediaRecords.filter(
                    (r) => r.kind === 'video' || r.kind === 'image'
                  );

            updateIntakeRun((r) =>
              withRunPhase(
                withStepStatus(
                  withStepStatus(r, 'understand', 'done'),
                  'analyze',
                  'running',
                  undefined,
                  'Studying your reference style'
                ),
                'gemini'
              )
            );

            let refSummaryLine = isBn
              ? 'রেফারেন্স স্টাইল নোট করা হয়েছে।'
              : 'Noted the visual reference style.';
            let nextRefStyle: ProjectReferenceStyle | undefined =
              targetProjectCaptured.brief?.referenceStyle;

            if (targetRefRecords.length > 0) {
              const refResult = await analyzeReferenceMediaOnly({
                records: targetRefRecords,
                apiKey: effectiveApiKey,
                modelName: effectiveModel,
                backupModelName: effectiveBackupModel || undefined,
                signal: intakeController.signal,
                onUsage: (delta) => {
                  updateIntakeRun((r) => ({
                    ...r,
                    usage: {
                      requests: r.usage.requests + delta.requestsMade,
                      promptTokens: r.usage.promptTokens + delta.promptTokens,
                      outputTokens: r.usage.outputTokens + delta.outputTokens,
                      thoughtTokens: r.usage.thoughtTokens + delta.thoughtTokens,
                    },
                  }));
                  setSessionUsage((prev) => ({
                    requestsMade: prev.requestsMade + delta.requestsMade,
                    promptTokens: prev.promptTokens + delta.promptTokens,
                    outputTokens: prev.outputTokens + delta.outputTokens,
                    thoughtTokens: (prev.thoughtTokens ?? 0) + delta.thoughtTokens,
                  }));
                },
              });
              nextRefStyle = refResult.referenceStyle;
              refSummaryLine = refResult.summaryLine;
            }

            if (intakeController.signal.aborted) return;

            const updatedProj = await updateProjectBrief(
              targetProjectCaptured.id,
              {
                goal:
                  intentResult.goal ??
                  targetProjectCaptured.brief?.goal ??
                  content,
                awaiting: targetProjectCaptured.brief?.awaiting ?? [],
                referenceIds:
                  mergedRefIds.length > 0
                    ? mergedRefIds
                    : targetRefRecords.map((r) => r.id),
                ...(nextRefStyle ? { referenceStyle: nextRefStyle } : {}),
                updatedAt: Date.now(),
              }
            );
            syncProjectsState(updatedProj);

            const doneRun = withRunFinalState(
              withStepStatus(
                withStepStatus(intakeRun, 'analyze', 'done'),
                'save',
                'done'
              ),
              { status: 'done' }
            );
            await persistRun(doneRun);
            setRunsById((prev) => ({ ...prev, [doneRun.id]: doneRun }));

            const replyText = isBn
              ? `রেফারেন্স স্টাইল স্টাডি করেছি: ${refSummaryLine}।\nএখনও কোনো ভিডিও বানাইনি—এবার আপনার ক্লিপ বা ছবি পাঠান অথবা কী বানাতে চান বলুন।`
              : `Studied your reference style: ${refSummaryLine}.\nNo video built yet — send your clips/photos or tell me what to create next.`;

            const assistantMsg = await addMessage({
              projectId: targetProjectCaptured.id,
              type: 'assistant_text',
              content: replyText,
              runId: doneRun.id,
              createdAt: Math.max(Date.now(), userMsg.createdAt + 1),
            });
            if (activeProjectIdRef.current === targetProjectCaptured.id) {
              setMessages((prev) => [...prev, assistantMsg]);
            }
            await refreshProjectsList();
            return;
          }

          // ── HOLD (DEFERRED ASSETS) ─────────────────────────────────────
          if (intentResult.intent === 'hold') {
            let nextRefStyle = targetProjectCaptured.brief?.referenceStyle;
            if (newReferenceIds.length > 0 && !nextRefStyle) {
              const refRecs = combinedProjectMedia.filter((r) =>
                newReferenceIds.includes(r.id)
              );
              if (refRecs.length > 0) {
                updateIntakeRun((r) =>
                  withRunPhase(
                    withStepStatus(
                      withStepStatus(r, 'understand', 'done'),
                      'analyze',
                      'running',
                      undefined,
                      'Studying your reference style'
                    ),
                    'gemini'
                  )
                );
                const refResult = await analyzeReferenceMediaOnly({
                  records: refRecs,
                  apiKey: effectiveApiKey,
                  modelName: effectiveModel,
                  backupModelName: effectiveBackupModel || undefined,
                  signal: intakeController.signal,
                  onUsage: (delta) => {
                    updateIntakeRun((r) => ({
                      ...r,
                      usage: {
                        requests: r.usage.requests + delta.requestsMade,
                        promptTokens: r.usage.promptTokens + delta.promptTokens,
                        outputTokens: r.usage.outputTokens + delta.outputTokens,
                        thoughtTokens: r.usage.thoughtTokens + delta.thoughtTokens,
                      },
                    }));
                    setSessionUsage((prev) => ({
                      requestsMade: prev.requestsMade + delta.requestsMade,
                      promptTokens: prev.promptTokens + delta.promptTokens,
                      outputTokens: prev.outputTokens + delta.outputTokens,
                      thoughtTokens: (prev.thoughtTokens ?? 0) + delta.thoughtTokens,
                    }));
                  },
                });
                nextRefStyle = refResult.referenceStyle;
              }
            }

            if (intakeController.signal.aborted) return;

            const savedAwaiting: AwaitingAssetKind[] =
              intentResult.awaiting ??
              targetProjectCaptured.brief?.awaiting ??
              [];

            const updatedProj = await updateProjectBrief(
              targetProjectCaptured.id,
              {
                goal:
                  intentResult.goal ??
                  targetProjectCaptured.brief?.goal ??
                  content,
                awaiting: savedAwaiting,
                referenceIds: mergedRefIds,
                ...(nextRefStyle ? { referenceStyle: nextRefStyle } : {}),
                buildWhenReady: true,
                updatedAt: Date.now(),
              }
            );
            syncProjectsState(updatedProj);

            const doneRun = withRunFinalState(
              withStepStatus(intakeRun, 'understand', 'done'),
              { status: 'done' }
            );
            await persistRun(doneRun);
            setRunsById((prev) => ({ ...prev, [doneRun.id]: doneRun }));

            const assistantMsg = await addMessage({
              projectId: targetProjectCaptured.id,
              type: 'assistant_text',
              content: intentResult.reply,
              runId: doneRun.id,
              createdAt: Math.max(Date.now(), userMsg.createdAt + 1),
            });
            if (activeProjectIdRef.current === targetProjectCaptured.id) {
              setMessages((prev) => [...prev, assistantMsg]);
            }
            await refreshProjectsList();
            return;
          }

          // ── ASK (CLARIFY WITH OPTIONS) ─────────────────────────────────
          if (intentResult.intent === 'ask') {
            if (intentResult.goal || (intentResult.awaiting && intentResult.awaiting.length > 0) || mergedRefIds.length > 0) {
              const updatedProj = await updateProjectBrief(
                targetProjectCaptured.id,
                {
                  goal:
                    intentResult.goal ??
                    targetProjectCaptured.brief?.goal ??
                    content,
                  awaiting:
                    intentResult.awaiting ??
                    targetProjectCaptured.brief?.awaiting ??
                    [],
                  referenceIds: mergedRefIds,
                  ...(targetProjectCaptured.brief?.referenceStyle
                    ? { referenceStyle: targetProjectCaptured.brief.referenceStyle }
                    : {}),
                  updatedAt: Date.now(),
                }
              );
              syncProjectsState(updatedProj);
            }

            const doneRun = withRunFinalState(
              withStepStatus(intakeRun, 'understand', 'done'),
              { status: 'waiting_user' }
            );
            await persistRun(doneRun);
            setRunsById((prev) => ({ ...prev, [doneRun.id]: doneRun }));

            const assistantMsg = await addMessage({
              projectId: targetProjectCaptured.id,
              type: 'assistant_text',
              content: intentResult.question ?? intentResult.reply,
              ...(intentResult.options && intentResult.options.length > 0
                ? { options: intentResult.options.slice(0, 4) }
                : {}),
              runId: doneRun.id,
              createdAt: Math.max(Date.now(), userMsg.createdAt + 1),
            });
            if (activeProjectIdRef.current === targetProjectCaptured.id) {
              setMessages((prev) => [...prev, assistantMsg]);
            }
            await refreshProjectsList();
            return;
          }

          // ── @script MODE (TEXT + TIMING ONLY, ZERO RENDER) ─────────────
          if (resolvedMode === 'script') {
            updateIntakeRun((r) =>
              withRunPhase(
                withStepStatus(
                  withStepStatus(r, 'understand', 'done'),
                  'design',
                  'running',
                  undefined,
                  'Writing script & checking timing'
                ),
                'gemini'
              )
            );
            const scriptFromMedia = combinedProjectMedia
              .filter((m) => m.kind === 'text' && m.textContent)
              .map((m) => m.textContent?.trim() ?? '')
              .join('\n\n');
            const scriptRes = await callGeminiWithPolicy({
              apiKey: effectiveApiKey,
              modelName: effectiveModel,
              backupModelName: effectiveBackupModel || undefined,
              systemInstruction:
                'You are a concise video scriptwriter and pacing coach. Write or polish the voiceover script in the user\'s language (English/Bengali/Banglish) and state estimated spoken duration (~2.4 words/sec Bengali, ~2.6 words/sec English, +0.5s per scene break). Keep it practical and ready to record. Do not output JSON.',
              contents: [
                {
                  role: 'user',
                  parts: [
                    {
                      text: [
                        `Request: ${content || '(Estimate duration of attached script)'}`,
                        scriptFromMedia ? `Attached script:\n${scriptFromMedia.slice(0, 3000)}` : '',
                      ]
                        .filter(Boolean)
                        .join('\n\n'),
                    },
                  ],
                },
              ],
              temperature: 0.4,
              maxOutputTokens: 800,
              thinkingConfig: buildThinkingConfig(effectiveModel),
              signal: intakeController.signal,
            });
            if (intakeController.signal.aborted) return;

            const pTok = scriptRes.usageMetadata?.promptTokenCount ?? 0;
            const oTok = scriptRes.usageMetadata?.candidatesTokenCount ?? 0;
            const tTok = scriptRes.usageMetadata?.thoughtsTokenCount ?? 0;
            setSessionUsage((prev) => ({
              requestsMade: prev.requestsMade + 1,
              promptTokens: prev.promptTokens + pTok,
              outputTokens: prev.outputTokens + oTok,
              thoughtTokens: (prev.thoughtTokens ?? 0) + tTok,
            }));

            const doneRun = withRunFinalState(
              withStepStatus(
                {
                  ...intakeRun,
                  modelName: scriptRes.answeringModel,
                  usedBackupModel: scriptRes.usedBackup,
                  usage: {
                    requests: intakeRun.usage.requests + 1,
                    promptTokens: intakeRun.usage.promptTokens + pTok,
                    outputTokens: intakeRun.usage.outputTokens + oTok,
                    thoughtTokens: intakeRun.usage.thoughtTokens + tTok,
                  },
                },
                'design',
                'done'
              ),
              { status: 'done' }
            );
            await persistRun(doneRun);
            setRunsById((prev) => ({ ...prev, [doneRun.id]: doneRun }));

            const assistantMsg = await addMessage({
              projectId: targetProjectCaptured.id,
              type: 'assistant_text',
              content: scriptRes.text.trim(),
              runId: doneRun.id,
              createdAt: Math.max(Date.now(), userMsg.createdAt + 1),
            });
            if (activeProjectIdRef.current === targetProjectCaptured.id) {
              setMessages((prev) => [...prev, assistantMsg]);
            }
            await refreshProjectsList();
            return;
          }

          // ── RESUME EXISTING PLAN / BRIEF ───────────────────────────────
          if (intentResult.intent === 'resume') {
            if (planIsFresherThanMedia && latestActivePlanMsg && startVideoBuildRef.current) {
              setActiveRun(null);
              setThinkingStartedAt(null);
              abortControllerRef.current = null;
              await startVideoBuildRef.current(
                targetProjectCaptured,
                latestActivePlanMsg,
                updatedHistory
              );
              return;
            }
          }

          // ── REPLY (GENERAL CHAT / QUESTION) ────────────────────────────
          if (intentResult.intent === 'reply') {
            const hasProjectContext =
              existingMessages.some(
                (m) =>
                  m.type === 'plan' ||
                  m.type === 'video' ||
                  isMediaVideoMessage(m)
              ) || fullMediaRecords.length > 0;

            if (!hasProjectContext || isPureGreeting(content)) {
              const doneRun = withRunFinalState(
                withStepStatus(intakeRun, 'understand', 'done'),
                { status: 'done' }
              );
              await persistRun(doneRun);
              setRunsById((prev) => ({ ...prev, [doneRun.id]: doneRun }));

              const assistantMsg = await addMessage({
                projectId: targetProjectCaptured.id,
                type: 'assistant_text',
                content: intentResult.reply,
                runId: doneRun.id,
                createdAt: Math.max(Date.now(), userMsg.createdAt + 1),
              });
              if (activeProjectIdRef.current === targetProjectCaptured.id) {
                setMessages((prev) => [...prev, assistantMsg]);
              }
              await refreshProjectsList();
              return;
            }
          }

          // Release intake run cleanly before handing off to executeMediaTurn / executeDirectorTurn
          if (abortControllerRef.current === intakeController) {
            abortControllerRef.current = null;
            setActiveRun(null);
            setThinkingStartedAt(null);
          }

          // Clear `awaiting` when transitioning into a build
          if (targetProjectCaptured.brief?.awaiting.length) {
            const clearedProj = await updateProjectBrief(
              targetProjectCaptured.id,
              {
                ...targetProjectCaptured.brief,
                awaiting: [],
                referenceIds: mergedRefIds,
                updatedAt: Date.now(),
              }
            );
            syncProjectsState(clearedProj);
          }

          const hasUsableMedia = combinedProjectMedia.some(
            (r) =>
              !mergedRefIds.includes(r.id) &&
              r.role !== 'reference' &&
              (r.kind === 'video' || r.kind === 'image' || r.kind === 'audio')
          );

          const shouldUseMediaEngine =
            useMedia &&
            resolvedMode !== 'motion' &&
            resolvedMode !== 'plan' &&
            (intentResult.intent === 'build_media' ||
              resolvedMode === 'editor' ||
              resolvedMode === 'sound' ||
              (intentResult.intent === 'edit_existing' &&
                Boolean(latestMediaVideoMsg) &&
                (!latestActivePlanMsg ||
                  latestMediaVideoMsg!.createdAt >=
                    latestActivePlanMsg.createdAt)) ||
              (intentResult.intent === 'resume' && hasUsableMedia));

          if (shouldUseMediaEngine && executeMediaTurnRef.current) {
            const route = buildMediaRouteFromIntent({
              intentResult,
              allProjectMedia: combinedProjectMedia,
              currentAttachments: fullMediaRecords,
              messages: existingMessages,
              projectBrief: targetProjectCaptured.brief,
              userText: content,
              agentMode: resolvedMode,
            });
            await executeMediaTurnRef.current(
              targetProjectCaptured,
              updatedHistory,
              content || targetProjectCaptured.brief?.goal || 'Edit my media',
              fullMediaRecords,
              userMsg.id,
              route,
              { agentMode: resolvedMode }
            );
            return;
          }

          // Motion graphics / Director Q&A / @plan
          if (executeDirectorTurnRef.current) {
            const refStyleNote = formatReferenceStyleNote(
              targetProjectCaptured.brief?.referenceStyle
            );
            const directorPrompt =
              refStyleNote &&
              (intentResult.intent === 'build_motion' ||
                intentResult.intent === 'resume')
                ? `${content || targetProjectCaptured.brief?.goal || 'Create motion graphics video'}\n\n[Apply studied reference style: ${refStyleNote}]`
                : content || targetProjectCaptured.brief?.goal || '';
            await executeDirectorTurnRef.current(
              targetProjectCaptured,
              existingMessages,
              directorPrompt,
              fullMediaRecords,
              userMsg.id,
              {
                agentMode: resolvedMode,
                planOnly: resolvedMode === 'plan',
              }
            );
          }
        } catch (err: unknown) {
          if (isAbortError(err) || intakeController.signal.aborted) {
            return;
          }
          const msgText = err instanceof Error ? err.message : String(err);
          const failedRun = withRunFinalState(
            withStepStatus(intakeRun, 'understand', 'failed'),
            {
              status: 'failed',
              error: {
                summary: 'Could not process request.',
                userAction: 'Please try again.',
                details: msgText,
                retryable: true,
                retryPrompt: content,
              },
            }
          );
          await persistRun(failedRun);
          setRunsById((prev) => ({ ...prev, [failedRun.id]: failedRun }));
          const errorMsg = await addMessage({
            projectId: targetProjectCaptured.id,
            type: 'error',
            runId: failedRun.id,
            summary: 'Could not process request.',
            userAction: 'Please try again.',
            details: msgText,
            retryable: true,
            retryPrompt: content,
          });
          if (activeProjectIdRef.current === targetProjectCaptured.id) {
            setMessages((prev) => [...prev, errorMsg]);
          }
        } finally {
          if (abortControllerRef.current === intakeController) {
            abortControllerRef.current = null;
            setActiveRun(null);
            setThinkingStartedAt(null);
          }
        }
      })();

      return true;
    },
    [
      activeProject,
      defaultFormat,
      draftFormatOverride,
      effectiveApiKey,
      effectiveBackupModel,
      effectiveModel,
      messages,
      refreshProjectsList,
      showToast,
      useMedia,
    ]
  );

  const executeDirectorTurn = useCallback(
    async (
      targetProject: Project,
      conversationMessages: ChatMessage[],
      userPrompt: string,
      mediaRecords: MediaRecord[] = [],
      userMessageId: string = createDbId(),
      options?: {
        autoBusyAttempt?: number;
        agentMode?: AgentModeId;
        planOnly?: boolean;
        targetSecondsOverride?: number;
      }
    ) => {
      const controller = new AbortController();
      abortControllerRef.current = controller;
      setThinkingStartedAt(Date.now());

      let currentRun = withRunPhase(
        createAgentRun({
          projectId: targetProject.id,
          userMessageId,
          userPrompt,
          hasAttachments: mediaRecords.length > 0,
          modelName: effectiveModel,
          requestedModelName: effectiveModel,
        }),
        'local'
      );
      currentRun = withStepStatus(currentRun, 'understand', 'running');

      const updateLiveRun = (mutator: (prev: AgentRun) => AgentRun) => {
        currentRun = mutator(currentRun);
        if (
          !controller.signal.aborted &&
          activeProjectIdRef.current === targetProject.id
        ) {
          setActiveRun(currentRun);
        }
      };

      setActiveRun(currentRun);

      const latestActivePlanMsg = [...conversationMessages]
        .reverse()
        .find(
          (m): m is PlanMessage =>
            m.type === 'plan' && m.status !== 'superseded'
        );

      const latestKitVideoMsg =
        [...conversationMessages]
          .reverse()
          .find((m): m is KitVideoMessage => isKitVideoMessage(m)) ?? null;

      const latestLegacyVideoMsg =
        [...conversationMessages]
          .reverse()
          .find(
            (m): m is LegacyVideoMessage =>
              isLegacyVideoMessage(m) && m.status !== 'superseded'
          ) ?? null;

      let turnSucceeded = false;
      let pausedForBusy = false;

      try {
        updateLiveRun((r) => withStepStatus(r, 'understand', 'done'));

        let currentTurnParts: Awaited<
          ReturnType<typeof buildMultimodalTurnParts>
        >['parts'] = [];
        let attachmentSummaryLines: string[] = [];

        if (mediaRecords.length > 0) {
          updateLiveRun((r) => withStepStatus(r, 'attachments', 'running'));
          const built = await buildMultimodalTurnParts({
            mediaRecords,
            onStepNote: (label, subNote) => {
              updateLiveRun((r) => {
                let next = withStepStatus(
                  r,
                  'attachments',
                  'running',
                  undefined,
                  label
                );
                if (subNote) {
                  next = appendStepSubNote(next, 'attachments', subNote);
                }
                return next;
              });
            },
          });
          currentTurnParts = built.parts;
          attachmentSummaryLines = built.summaryLines;
          updateLiveRun((r) => ({
            ...withStepStatus(r, 'attachments', 'done'),
            ...(built.skippedNotes.length > 0
              ? { skippedAttachments: built.skippedNotes }
              : {}),
          }));
        }

        if (controller.signal.aborted) {
          return;
        }

        const resolvedTurnFormat =
          getStoredProjectFormat(targetProject.id) ??
          targetProject.format ??
          defaultFormat;

        const result = await runDirectorTurn({
          apiKey: effectiveApiKey,
          modelName: effectiveModel,
          backupModelName: effectiveBackupModel || undefined,
          projectId: targetProject.id,
          format: resolvedTurnFormat,
          projectType: targetProject.type ?? 'Short ad',
          recentMessages: conversationMessages,
          currentPlan: latestActivePlanMsg ? latestActivePlanMsg.plan : null,
          currentSpec: latestKitVideoMsg ? latestKitVideoMsg.spec : null,
          hasExistingVideo: Boolean(latestKitVideoMsg || latestLegacyVideoMsg),
          userPrompt,
          currentTurnParts,
          currentAttachmentSummaryLines: attachmentSummaryLines,
          signal: controller.signal,
          onPhase: (phase, detail) => {
            if (controller.signal.aborted) return;
            if (phase === 'design') {
              updateLiveRun((r) =>
                withRunPhase(
                  withStepStatus(
                    r,
                    'design',
                    'running',
                    undefined,
                    'Designing the video'
                  ),
                  'gemini'
                )
              );
            } else if (phase === 'check') {
              updateLiveRun((r) => {
                const afterDesign = withStepStatus(r, 'design', 'done');
                return withRunPhase(
                  withStepStatus(afterDesign, 'check', 'running'),
                  'local'
                );
              });
            } else if (phase === 'repair') {
              updateLiveRun((r) =>
                withRunPhase(
                  withStepStatus(
                    r,
                    'check',
                    'running',
                    undefined,
                    detail || 'Fixing issues'
                  ),
                  'gemini'
                )
              );
            }
          },
          onStatus: (ev) => {
            if (!ev || controller.signal.aborted) return;
            if (ev.type === 'attempt') {
              updateLiveRun((r) => ({
                ...r,
                modelName: ev.model,
                usedBackupModel: r.usedBackupModel || ev.isBackup,
              }));
            } else if (ev.type === 'waiting') {
              const reasonLabel =
                ev.reasonKind === 'quota_minute'
                  ? 'Rate limit reached — waiting to retry'
                  : ev.reasonKind === 'overloaded'
                    ? 'Google was busy — waiting to retry'
                    : 'Request timed out — retrying';
              updateLiveRun((r) => appendRunSubNote(r, reasonLabel));
            } else if (ev.type === 'fallback') {
              updateLiveRun((r) => {
                const withNote = appendRunSubNote(
                  r,
                  'Google was busy, switched to the backup model'
                );
                return {
                  ...withNote,
                  modelName: ev.toModel,
                  usedBackupModel: true,
                };
              });
            }
          },
          onUsage: (delta) => {
            if (!controller.signal.aborted) {
              updateLiveRun((r) => ({
                ...r,
                modelName: delta.modelName,
                usage: {
                  requests: r.usage.requests + delta.requestsMade,
                  promptTokens: r.usage.promptTokens + delta.promptTokens,
                  outputTokens: r.usage.outputTokens + delta.outputTokens,
                  thoughtTokens: r.usage.thoughtTokens + delta.thoughtTokens,
                },
              }));
            }
            setSessionUsage((prev) => ({
              requestsMade: prev.requestsMade + delta.requestsMade,
              promptTokens: prev.promptTokens + delta.promptTokens,
              outputTokens: prev.outputTokens + delta.outputTokens,
              thoughtTokens: (prev.thoughtTokens ?? 0) + delta.thoughtTokens,
            }));
          },
        });

        if (controller.signal.aborted) {
          return;
        }

        if (result.ok) {
          const resolvedAction =
            result.output.kind === 'plan'
              ? 'create'
              : result.output.kind === 'edit'
                ? 'edit'
                : 'reply';

          updateLiveRun((r) => {
            let next = withStepStatus(r, 'check', 'done');
            next = withStepStatus(next, 'save', 'running');
            return {
              ...next,
              action: resolvedAction,
              modelName: result.debugInfo.modelName,
              usedBackupModel: result.debugInfo.usedBackupModel,
              artifacts: {
                ...next.artifacts,
                ...(result.output.kind === 'plan'
                  ? {
                      brief: `${result.output.plan.title} — ${result.output.plan.style.mood}`,
                      assumptions: result.output.assumptions,
                    }
                  : result.output.kind === 'edit'
                    ? {
                        parsedOps: result.output.ops,
                        assumptions: result.output.assumptions,
                      }
                    : {}),
              },
            };
          });

          const agentDebugInfo: AgentDebugInfo = {
            runId: currentRun.id,
            action: resolvedAction,
            modelName: result.debugInfo.modelName,
            requestedModelName: result.debugInfo.requestedModelName,
            usedBackupModel: result.debugInfo.usedBackupModel,
            requests: currentRun.usage.requests || 1,
            tokens: {
              prompt: currentRun.usage.promptTokens,
              output: currentRun.usage.outputTokens,
              thinking: currentRun.usage.thoughtTokens,
            },
            elapsedMs: Date.now() - currentRun.createdAt,
            timestamp: result.debugInfo.timestamp,
            rawRouterOutput: result.debugInfo.rawModelOutput,
          };

          if (result.output.kind === 'reply') {
            const finalizedRun = withRunFinalState(
              withStepStatus(currentRun, 'save', 'done'),
              { status: 'done' }
            );
            currentRun = finalizedRun;
            await persistRun(finalizedRun);
            setRunsById((prev) => ({
              ...prev,
              [finalizedRun.id]: finalizedRun,
            }));

            const assistantMsg = await addMessage({
              projectId: targetProject.id,
              type: 'assistant_text',
              content: result.output.text,
              runId: finalizedRun.id,
              debugInfo: agentDebugInfo,
            });
            if (activeProjectIdRef.current === targetProject.id) {
              setMessages((prev) => [...prev, assistantMsg]);
            }
          } else if (result.output.kind === 'edit') {
            const finalizedRun = withRunFinalState(
              withStepStatus(currentRun, 'save', 'done'),
              { status: 'done' }
            );
            currentRun = finalizedRun;
            await persistRun(finalizedRun);
            setRunsById((prev) => ({
              ...prev,
              [finalizedRun.id]: finalizedRun,
            }));

            let appliedUndoState: AssistantTextMessage['undoEdit'] | undefined;
            let updatedMessageOverride: ChatMessage | null = null;
            let updatedLegacyVideoOverride: LegacyVideoMessage | null = null;
            let replyContent = result.output.message;

            if (latestKitVideoMsg) {
              const applied = applyOps(latestKitVideoMsg.spec, result.output.ops);
              if (applied.errors.length === 0) {
                let history = kitHistoryRef.current.get(latestKitVideoMsg.id);
                if (!history) {
                  history = createKitHistory(
                    latestKitVideoMsg.spec,
                    'Before edit'
                  );
                  kitHistoryRef.current.set(latestKitVideoMsg.id, history);
                }
                history.commit(applied.spec, result.output.message);

                const savedKit = await updateKitVideoSpecInPlace({
                  messageId: latestKitVideoMsg.id,
                  spec: applied.spec,
                });
                updatedMessageOverride = savedKit ?? {
                  ...latestKitVideoMsg,
                  spec: applied.spec,
                };

                if (applied.spec.format !== (targetProject.format ?? '16:9')) {
                  const updatedProj = await updateProject(targetProject.id, {
                    format: applied.spec.format,
                  });
                  setStoredProjectFormat(targetProject.id, applied.spec.format);
                  if (activeProjectIdRef.current === targetProject.id) {
                    setActiveProjectFormatPref(applied.spec.format);
                  }
                  setProjects((prev) =>
                    prev.map((p) =>
                      p.id === targetProject.id ? updatedProj : p
                    )
                  );
                }

                appliedUndoState = {
                  targetKind: 'kit',
                  targetMessageId: latestKitVideoMsg.id,
                  previousSpec: latestKitVideoMsg.spec,
                  previousFormat: targetProject.format,
                };
              } else {
                replyContent = `${result.output.message}\n\nNote: ${applied.errors[0]}`;
              }
            } else if (latestActivePlanMsg) {
              const planEdit = applyOpsToPlan(
                latestActivePlanMsg.plan,
                result.output.ops
              );
              if (planEdit.appliedCount > 0) {
                const nextPlanFormat =
                  planEdit.nextFormat ?? latestActivePlanMsg.format;
                const updatedPlanMsg: PlanMessage = {
                  ...latestActivePlanMsg,
                  plan: planEdit.plan,
                  format: nextPlanFormat,
                };
                await updateMessage(updatedPlanMsg);
                updatedMessageOverride = updatedPlanMsg;

                if (
                  planEdit.nextFormat &&
                  planEdit.nextFormat !== (targetProject.format ?? '16:9')
                ) {
                  const updatedProj = await updateProject(targetProject.id, {
                    format: planEdit.nextFormat,
                  });
                  setStoredProjectFormat(targetProject.id, planEdit.nextFormat);
                  if (activeProjectIdRef.current === targetProject.id) {
                    setActiveProjectFormatPref(planEdit.nextFormat);
                  }
                  setProjects((prev) =>
                    prev.map((p) =>
                      p.id === targetProject.id ? updatedProj : p
                    )
                  );
                  if (latestLegacyVideoMsg) {
                    const dims = getDimensionsForFormat(planEdit.nextFormat);
                    const updatedLegacy: LegacyVideoMessage = {
                      ...latestLegacyVideoMsg,
                      format: planEdit.nextFormat,
                      width: dims.width,
                      height: dims.height,
                    };
                    await updateMessage(updatedLegacy);
                    updatedLegacyVideoOverride = updatedLegacy;
                  }
                }

                appliedUndoState = {
                  targetKind: 'plan',
                  targetMessageId: latestActivePlanMsg.id,
                  previousPlan: latestActivePlanMsg.plan,
                  previousFormat: targetProject.format,
                };
              }
            }

            const assistantMsg = await addMessage({
              projectId: targetProject.id,
              type: 'assistant_text',
              content: replyContent,
              runId: finalizedRun.id,
              assumptions: result.output.assumptions,
              debugInfo: agentDebugInfo,
              ...(appliedUndoState ? { undoEdit: appliedUndoState } : {}),
            });

            if (activeProjectIdRef.current === targetProject.id) {
              setMessages((prev) => {
                const mapped = prev.map((m) => {
                  if (updatedMessageOverride && m.id === updatedMessageOverride.id) {
                    return updatedMessageOverride;
                  }
                  if (
                    updatedLegacyVideoOverride &&
                    m.id === updatedLegacyVideoOverride.id
                  ) {
                    return updatedLegacyVideoOverride;
                  }
                  return m;
                });
                return [...mapped, assistantMsg];
              });
            }
          } else {
            const finalizedRun = withRunFinalState(
              withStepStatus(currentRun, 'save', 'done'),
              { status: 'done' }
            );
            currentRun = finalizedRun;
            await persistRun(finalizedRun);
            setRunsById((prev) => ({
              ...prev,
              [finalizedRun.id]: finalizedRun,
            }));

            const nextFormat =
              result.updatedFormat ?? targetProject.format ?? '16:9';
            const nextProjectRecord =
              result.updatedProject ??
              (result.updatedFormat
                ? { ...targetProject, format: result.updatedFormat }
                : targetProject);

            if (result.updatedFormat) {
              setStoredProjectFormat(targetProject.id, result.updatedFormat);
              if (activeProjectIdRef.current === targetProject.id) {
                setActiveProjectFormatPref(result.updatedFormat);
              }
            }

            if (result.updatedFormat || result.updatedProject) {
              setProjects((prev) =>
                prev.map((p) =>
                  p.id === targetProject.id ? nextProjectRecord : p
                )
              );
            }

            if (result.updatedSpec && latestKitVideoMsg) {
              await updateKitVideoSpecInPlace({
                messageId: latestKitVideoMsg.id,
                spec: result.updatedSpec,
              });
            }

            const { createdPlanMessage, allMessages } = await savePlanTurn({
              projectId: targetProject.id,
              format: nextFormat,
              projectType: targetProject.type ?? 'Short ad',
              message: result.output.message,
              assumptions: result.output.assumptions,
              plan: result.output.plan,
              runId: finalizedRun.id,
              debugInfo: result.debugInfo,
            });
            let messagesAfterPlan = allMessages;
            if (activeProjectIdRef.current === targetProject.id) {
              setMessages(messagesAfterPlan);
            }

            const planTotalSec = getTotalDuration(result.output.plan.scenes);
            const planDurationInfo = planDuration({
              userText: userPrompt,
              recentMessages: conversationMessages,
              projectType: targetProject.type,
            });
            const shouldAutoBuild = autoBuild && !options?.planOnly;

            if (shouldAutoBuild && startVideoBuildRef.current) {
              const startText = isBengaliText(userPrompt)
                ? `${formatClockDuration(planTotalSec)} দৈর্ঘ্যের ভিডিও তৈরি করছি (${planDurationInfo.basis})…`
                : `Building a ${formatClockDuration(planTotalSec)} video (${planDurationInfo.basis})…`;
              const buildStartMsg = await addMessage({
                projectId: targetProject.id,
                type: 'assistant_text',
                content: startText,
                lengthAdjust: {
                  targetSeconds: planTotalSec,
                  basis: planDurationInfo.basis,
                  isMedia: false,
                  prompt: userPrompt,
                  mode: options?.agentMode,
                },
                createdAt: Math.max(
                  Date.now(),
                  createdPlanMessage.createdAt + 1
                ),
              });
              messagesAfterPlan = [...messagesAfterPlan, buildStartMsg];
              if (activeProjectIdRef.current === targetProject.id) {
                setMessages(messagesAfterPlan);
              }
              void startVideoBuildRef.current(
                nextProjectRecord,
                createdPlanMessage,
                messagesAfterPlan,
                buildStartMsg.createdAt + 1
              );
            }
          }
          turnSucceeded = true;
        } else {
          const currentAutoAttempt = options?.autoBusyAttempt ?? 0;
          if (
            isBusyPauseErrorKind(result.errorKind) &&
            currentAutoAttempt < AUTO_RESUME_DELAYS_MS.length
          ) {
            pausedForBusy = true;
            scheduleBusyRetry({
              mode: 'director',
              project: targetProject,
              conversationMessages,
              userPrompt,
              mediaRecords,
              userMessageId,
              agentMode: options?.agentMode,
              nextAutoAttempt: currentAutoAttempt + 1,
              isBengali: isBengaliText(userPrompt),
            });
          } else {
            const failedRun = withRunFinalState(
              withStepStatus(currentRun, 'check', 'failed'),
              {
                status: 'failed',
                error: {
                  summary: result.summary,
                  userAction: result.userAction,
                  errorKind: result.errorKind,
                  details: result.details,
                  retryable: result.retryable,
                  retryPrompt: userPrompt,
                  retryAttachments: mediaRecords.map((m) => ({
                    mediaId: m.id,
                    kind: m.kind,
                    name: m.name,
                    mime: m.mime,
                    size: m.size,
                    width: m.width,
                    height: m.height,
                    duration: m.duration,
                  })),
                },
              }
            );
            await persistRun(failedRun);
            setRunsById((prev) => ({ ...prev, [failedRun.id]: failedRun }));

            const errorMsg = await addMessage({
              projectId: targetProject.id,
              type: 'error',
              runId: failedRun.id,
              summary: result.summary,
              userAction: result.userAction,
              errorKind: result.errorKind,
              needsBackupModel:
                result.errorKind === 'model_not_found' && !effectiveBackupModel,
              details: result.details,
              retryable: result.retryable,
              retryPrompt: userPrompt,
              retryAttachments: failedRun.error?.retryAttachments,
              debugInfo: result.debugInfo,
            });
            if (activeProjectIdRef.current === targetProject.id) {
              setMessages((prev) => [...prev, errorMsg]);
            }
          }
        }

        await refreshProjectsList();
      } catch (err: unknown) {
        if (isAbortError(err) || controller.signal.aborted) {
          return;
        }
        const messageText = err instanceof Error ? err.message : String(err);
        const failedRun = withRunFinalState(
          withStepStatus(currentRun, 'design', 'failed'),
          {
            status: 'failed',
            error: {
              summary: 'Could not reach Gemini.',
              userAction: 'Check your internet connection and retry.',
              details: messageText,
              retryable: true,
              retryPrompt: userPrompt,
            },
          }
        );
        await persistRun(failedRun);
        setRunsById((prev) => ({ ...prev, [failedRun.id]: failedRun }));

        const errorMsg = await addMessage({
          projectId: targetProject.id,
          type: 'error',
          runId: failedRun.id,
          summary: 'Could not reach Gemini.',
          userAction: 'Check your internet connection and retry.',
          details: messageText,
          retryable: true,
          retryPrompt: userPrompt,
          retryAttachments: mediaRecords.map((m) => ({
            mediaId: m.id,
            kind: m.kind,
            name: m.name,
            mime: m.mime,
            size: m.size,
            width: m.width,
            height: m.height,
            duration: m.duration,
          })),
        });
        if (activeProjectIdRef.current === targetProject.id) {
          setMessages((prev) => [...prev, errorMsg]);
        }
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
          setThinkingStartedAt(null);
          setActiveRun(null);

          if (turnSucceeded) {
            const pendingQueue = queuedDraftsRef.current;
            const nextQueued = pendingQueue.find((d) => d.status === 'queued');
            if (nextQueued) {
              setQueuedDrafts((prev) =>
                prev.filter((d) => d.id !== nextQueued.id)
              );
              window.setTimeout(() => {
                void dispatchUserTurnImmediate(
                  nextQueued.text,
                  nextQueued.attachments,
                  nextQueued.mode
                );
              }, 0);
            }
          } else if (!pausedForBusy) {
            setQueuedDrafts((prev) =>
              prev.map((d) =>
                d.status === 'queued' ? { ...d, status: 'paused_failed' } : d
              )
            );
          }
        }
      }
    },
    [
      autoBuild,
      defaultFormat,
      dispatchUserTurnImmediate,
      effectiveApiKey,
      effectiveBackupModel,
      effectiveModel,
      refreshProjectsList,
      scheduleBusyRetry,
    ]
  );

  useEffect(() => {
    executeDirectorTurnRef.current = executeDirectorTurn;
  }, [executeDirectorTurn]);

  const executeMediaTurn = useCallback(
    async (
      targetProject: Project,
      conversationMessages: ChatMessage[],
      userPrompt: string,
      newMediaRecords: MediaRecord[],
      userMessageId: string,
      route: RouteTurnResult,
      options?: {
        autoBusyAttempt?: number;
        existingIntroMsg?: AssistantTextMessage | null;
        agentMode?: AgentModeId;
        targetSecondsOverride?: number;
        highQuality?: boolean;
      }
    ) => {
      const controller = new AbortController();
      abortControllerRef.current = controller;
      setThinkingStartedAt(Date.now());

      const existingMediaVideo = route.targetMediaVideoId
        ? conversationMessages.find(
            (m): m is MediaVideoMessage =>
              isMediaVideoMessage(m) && m.id === route.targetMediaVideoId
          ) ?? null
        : [...conversationMessages]
            .reverse()
            .find((m): m is MediaVideoMessage => isMediaVideoMessage(m)) ?? null;

      const skipAnalyze =
        route.editExisting &&
        newMediaRecords.length === 0 &&
        Boolean(existingMediaVideo?.analysis);

      let currentRun = createMediaAgentRun({
        projectId: targetProject.id,
        userMessageId,
        userPrompt,
        action: route.route === 'hybrid' ? 'hybrid' : 'media',
        skipAnalyze,
        includeHybrid: route.route === 'hybrid',
        modelName: effectiveModel,
        requestedModelName: effectiveModel,
      });

      if (route.usage) {
        currentRun = {
          ...currentRun,
          modelName: route.usage.modelName ?? currentRun.modelName,
          usedBackupModel: Boolean(route.usage.usedBackup),
          usage: {
            requests: currentRun.usage.requests + route.usage.requests,
            promptTokens:
              currentRun.usage.promptTokens + route.usage.promptTokens,
            outputTokens:
              currentRun.usage.outputTokens + route.usage.outputTokens,
            thoughtTokens:
              currentRun.usage.thoughtTokens + route.usage.thoughtTokens,
          },
        };
        setSessionUsage((prev) => ({
          requestsMade: prev.requestsMade + (route.usage?.requests ?? 0),
          promptTokens: prev.promptTokens + (route.usage?.promptTokens ?? 0),
          outputTokens: prev.outputTokens + (route.usage?.outputTokens ?? 0),
          thoughtTokens:
            (prev.thoughtTokens ?? 0) + (route.usage?.thoughtTokens ?? 0),
        }));
      }

      currentRun = withStepStatus(currentRun, 'understand', 'done');
      currentRun = appendStepSubNote(currentRun, 'understand', route.reason);

      const updateLiveRun = (mutator: (prev: AgentRun) => AgentRun) => {
        currentRun = mutator(currentRun);
        if (
          !controller.signal.aborted &&
          activeProjectIdRef.current === targetProject.id
        ) {
          setActiveRun(currentRun);
        }
      };

      setActiveRun(currentRun);

      // Post short intro message so user immediately sees what engine is running
      const useBengali = isBengaliText(userPrompt);
      const hasAudioInNew = newMediaRecords.some((m) => m.kind === 'audio');
      const introContent = useBengali
        ? route.route === 'hybrid'
          ? 'আপনার ভিডিও ও মোশন গ্রাফিক্স মিলিয়ে এডিট করছি…'
          : route.editExisting
            ? 'আপনার আগের এডিটটি আপডেট করছি…'
            : 'আপনার মিডিয়া দিয়ে ভিডিও এডিট শুরু করছি…'
        : route.route === 'hybrid'
          ? 'Combining your footage with motion graphics. Editing now…'
          : route.editExisting
            ? 'Updating your media edit…'
            : hasAudioInNew
              ? 'Using your clips & audio. Editing now…'
              : 'Using your uploaded media. Editing now…';

      let introMsg: AssistantTextMessage | null = options?.existingIntroMsg ?? null;
      let turnSucceeded = false;
      let pausedForBusy = false;

      try {
        if (!introMsg) {
          introMsg = (await addMessage({
            projectId: targetProject.id,
            type: 'assistant_text',
            content: introContent,
            createdAt: Date.now(),
          })) as AssistantTextMessage;

          if (activeProjectIdRef.current === targetProject.id) {
            setMessages((prev) => [...prev, introMsg!]);
          }
        }

        // Gather user media records (filter out prior rendered MP4 outputs/thumbnails)
        const renderedArtifactIds = new Set<string>();
        for (const m of conversationMessages) {
          if (isMediaVideoMessage(m)) {
            renderedArtifactIds.add(m.mediaBlobKey);
            if (m.thumbnailMediaKey) {
              renderedArtifactIds.add(m.thumbnailMediaKey);
            }
          }
        }

        let combinedRecords: MediaRecord[] = [...newMediaRecords];
        if (route.editExisting || combinedRecords.length === 0) {
          const allProjectMedia = await listProjectMedia(targetProject.id);
          const priorInputs = allProjectMedia.filter(
            (rec) => !renderedArtifactIds.has(rec.id)
          );
          const seen = new Set<string>();
          const merged: MediaRecord[] = [];
          for (const rec of [...priorInputs, ...newMediaRecords]) {
            if (!seen.has(rec.id)) {
              seen.add(rec.id);
              merged.push(rec);
            }
          }
          combinedRecords = merged;
        }

        throwIfAborted: if (controller.signal.aborted) {
          break throwIfAborted;
        }

        const resolvedTurnFormat =
          getStoredProjectFormat(targetProject.id) ??
          targetProject.format ??
          defaultFormat;

        const mediaResult = await runMediaTurn({
          userPrompt,
          mediaRecords: combinedRecords,
          newAttachmentCount: newMediaRecords.length,
          format: resolvedTurnFormat,
          language: useBengali ? 'bn' : 'en',
          apiKey: effectiveApiKey,
          modelName: effectiveModel,
          backupModelName: effectiveBackupModel || undefined,
          route,
          existingMediaVideo,
          referenceStyle: targetProject.brief?.referenceStyle,
          targetSecondsOverride: options?.targetSecondsOverride,
          highQuality: options?.highQuality,
          signal: controller.signal,
          onStep: (stepId: RunStepId, status, detail, label) => {
            updateLiveRun((r) =>
              withStepStatus(r, stepId, status, detail, label)
            );
          },
          onStepProgress: (stepId, progress) => {
            updateLiveRun((r) => withStepProgress(r, stepId, progress));
          },
          onPhase: (phase) => {
            updateLiveRun((r) => withRunPhase(r, phase));
          },
          onSubNote: (stepId, note) => {
            updateLiveRun((r) =>
              stepId ? appendStepSubNote(r, stepId, note) : appendRunSubNote(r, note)
            );
          },
          onUsage: (delta: MediaUsageDelta) => {
            if (!controller.signal.aborted) {
              updateLiveRun((r) => ({
                ...r,
                modelName: delta.modelName,
                usedBackupModel: r.usedBackupModel || delta.usedBackup,
                usage: {
                  requests: r.usage.requests + delta.requestsMade,
                  promptTokens: r.usage.promptTokens + delta.promptTokens,
                  outputTokens: r.usage.outputTokens + delta.outputTokens,
                  thoughtTokens: r.usage.thoughtTokens + delta.thoughtTokens,
                },
              }));
            }
            setSessionUsage((prev) => ({
              requestsMade: prev.requestsMade + delta.requestsMade,
              promptTokens: prev.promptTokens + delta.promptTokens,
              outputTokens: prev.outputTokens + delta.outputTokens,
              thoughtTokens: (prev.thoughtTokens ?? 0) + delta.thoughtTokens,
            }));
          },
          onStatus: (ev) => {
            if (!ev || controller.signal.aborted) return;
            if (ev.type === 'attempt') {
              updateLiveRun((r) => ({
                ...r,
                modelName: ev.model,
                usedBackupModel: r.usedBackupModel || ev.isBackup,
              }));
            } else if (ev.type === 'waiting') {
              const reasonLabel =
                ev.reasonKind === 'quota_minute'
                  ? 'Rate limit reached — waiting to retry'
                  : ev.reasonKind === 'overloaded'
                    ? 'Google was busy — waiting to retry'
                    : 'Request timed out — retrying';
              updateLiveRun((r) => appendRunSubNote(r, reasonLabel));
            } else if (ev.type === 'fallback') {
              updateLiveRun((r) => {
                const withNote = appendRunSubNote(
                  r,
                  'Google was busy, switched to the backup model'
                );
                return {
                  ...withNote,
                  modelName: ev.toModel,
                  usedBackupModel: true,
                };
              });
            }
          },
        });

        if (controller.signal.aborted) {
          return;
        }

        updateLiveRun((r) => withStepStatus(r, 'save', 'running'));

        const mp4MediaId = createDbId();
        await putMediaRecord({
          id: mp4MediaId,
          projectId: targetProject.id,
          kind: 'video',
          name: `motionai-edit-${Date.now()}.mp4`,
          mime: 'video/mp4',
          size: mediaResult.mp4Blob.size,
          createdAt: Date.now(),
          blob: mediaResult.mp4Blob,
          duration: mediaResult.durationSec,
        });

        let thumbMediaId: string | undefined;
        if (mediaResult.thumbBlob) {
          thumbMediaId = createDbId();
          await putMediaRecord({
            id: thumbMediaId,
            projectId: targetProject.id,
            kind: 'image',
            name: `motionai-edit-thumb-${Date.now()}.jpg`,
            mime: 'image/jpeg',
            size: mediaResult.thumbBlob.size,
            createdAt: Date.now(),
            blob: mediaResult.thumbBlob,
          });
        }

        const finalizedRun = withRunFinalState(
          withStepStatus(
            {
              ...currentRun,
              modelName: mediaResult.modelName,
              usedBackupModel: mediaResult.usedBackupModel,
              artifacts: {
                ...currentRun.artifacts,
                brief: mediaResult.brief,
                warnings: mediaResult.warnings,
              },
            },
            'save',
            'done'
          ),
          { status: 'done' }
        );
        currentRun = finalizedRun;
        await persistRun(finalizedRun);
        setRunsById((prev) => ({
          ...prev,
          [finalizedRun.id]: finalizedRun,
        }));

        const agentDebugInfo: AgentDebugInfo = {
          runId: finalizedRun.id,
          action: finalizedRun.action,
          modelName: mediaResult.modelName,
          requestedModelName: effectiveModel,
          usedBackupModel: mediaResult.usedBackupModel,
          requests: finalizedRun.usage.requests || mediaResult.calls,
          tokens: {
            prompt: finalizedRun.usage.promptTokens,
            output: finalizedRun.usage.outputTokens,
            thinking: finalizedRun.usage.thoughtTokens,
          },
          elapsedMs: Date.now() - finalizedRun.createdAt,
          timestamp: new Date().toISOString(),
          warnings: mediaResult.warnings,
        };

        const updatedIntro: AssistantTextMessage = {
          ...introMsg,
          content: buildMediaResultSummary({
            durationSec: mediaResult.durationSec,
            basis: mediaResult.durationBasis,
            voiceSynced: mediaResult.voiceSynced,
            voiceCutsCount: mediaResult.voiceCutsCount,
            qualityProfile: mediaResult.qualityProfile,
            isBn: useBengali,
          }),
          lengthAdjust: {
            targetSeconds: mediaResult.durationSec,
            basis: mediaResult.durationBasis,
            isMedia: true,
            prompt: userPrompt,
            referenceMediaIds: route.referenceMediaIds,
            mode: options?.agentMode,
          },
          runId: finalizedRun.id,
          debugInfo: agentDebugInfo,
        };
        await updateMessage(updatedIntro);

        const { allMessages } = await saveMediaVideoVersion({
          projectId: targetProject.id,
          editSpec: mediaResult.editSpec,
          analysis: mediaResult.analysis,
          mediaBlobKey: mp4MediaId,
          thumbnailMediaKey: thumbMediaId,
          durationSec: mediaResult.durationSec,
          format: mediaResult.format,
          brief: mediaResult.brief,
          usedMediaIds: mediaResult.usedMediaIds,
          warnings: mediaResult.warnings,
          routerReason: route.reason,
          runId: finalizedRun.id,
          parentVideoId: existingMediaVideo?.id,
          mode: options?.agentMode,
          durationBasis: mediaResult.durationBasis,
          voiceSynced: mediaResult.voiceSynced,
          voiceCutsCount: mediaResult.voiceCutsCount,
          qualityProfile: mediaResult.qualityProfile,
          debugInfo: agentDebugInfo,
          createdAt: Math.max(Date.now(), introMsg.createdAt + 1),
        });

        setStoredProjectFormat(targetProject.id, mediaResult.format);
        if (activeProjectIdRef.current === targetProject.id) {
          setActiveProjectFormatPref(mediaResult.format);
          setMessages(allMessages);
        }
        await refreshProjectsList();
        turnSucceeded = true;
      } catch (err: unknown) {
        if (isAbortError(err) || controller.signal.aborted) {
          return;
        }
        terminateFFmpeg();

        const isGeminiErr = err instanceof GeminiRequestError;
        const currentAutoAttempt = options?.autoBusyAttempt ?? 0;
        if (
          isGeminiErr &&
          isBusyPauseErrorKind(err.kind) &&
          currentAutoAttempt < AUTO_RESUME_DELAYS_MS.length
        ) {
          pausedForBusy = true;
          scheduleBusyRetry({
            mode: 'media',
            project: targetProject,
            conversationMessages,
            userPrompt,
            mediaRecords: newMediaRecords,
            userMessageId,
            agentMode: options?.agentMode,
            route,
            existingIntroMsg: introMsg,
            nextAutoAttempt: currentAutoAttempt + 1,
            isBengali: useBengali,
          });
          return;
        }

        const oom = isOutOfMemoryError(err);
        const rawErrMsg = err instanceof Error ? err.message : String(err);
        const isValidationErr =
          !isGeminiErr &&
          !oom &&
          /validation|editspec|edit spec|timeline|tracks?\.\d|inpoint|outpoint|invalid/i.test(
            rawErrMsg
          );

        const summary = isGeminiErr
          ? err.message
          : oom
            ? 'The browser ran out of memory while editing. Try fewer or shorter clips.'
            : isValidationErr
              ? useBengali
                ? 'এই ক্লিপগুলো কীভাবে এডিট করতে হবে তা স্পষ্ট নয়। কোন স্টাইল, ক্রম বা দৈর্ঘ্য চান তা বলুন।'
                : 'I could not understand how to edit those clips together. Tell me the style, order, or length you want.'
              : rawErrMsg;
        const userAction = isGeminiErr
          ? err.userAction
          : oom
            ? 'Try trimming clips shorter or attaching fewer clips, then retry.'
            : isValidationErr
              ? useBengali
                ? 'আপনার পছন্দের স্টাইল, ক্লিপের ক্রম বা কত সেকেন্ডের ভিডিও চান লিখে আবার চেষ্টা করুন।'
                : 'Tell me the style, clip order, or target length you want and try again.'
              : 'Review your clips or edit instructions and retry.';
        const details = isGeminiErr
          ? err.rawDetails || err.explanation
          : err instanceof Error
            ? err.stack || err.message
            : rawErrMsg;

        const retryAttachments = newMediaRecords.map((m) => ({
          mediaId: m.id,
          kind: m.kind,
          name: m.name,
          mime: m.mime,
          size: m.size,
          width: m.width,
          height: m.height,
          duration: m.duration,
        }));

        const failedRun = withRunFinalState(currentRun, {
          status: 'failed',
          error: {
            summary,
            userAction,
            errorKind: isGeminiErr ? err.kind : undefined,
            needsBackupModel:
              isGeminiErr &&
              err.kind === 'model_not_found' &&
              !effectiveBackupModel,
            details,
            retryable: isGeminiErr ? err.retryable : true,
            retryPrompt: userPrompt,
            retryAttachments,
            retryMedia: true,
          },
        });
        await persistRun(failedRun);
        setRunsById((prev) => ({ ...prev, [failedRun.id]: failedRun }));

        if (introMsg) {
          const updatedIntro: AssistantTextMessage = {
            ...introMsg,
            runId: failedRun.id,
          };
          await updateMessage(updatedIntro);
          if (activeProjectIdRef.current === targetProject.id) {
            setMessages((prev) =>
              prev.map((m) => (m.id === updatedIntro.id ? updatedIntro : m))
            );
          }
        }

        const errorMsg = await addMessage({
          projectId: targetProject.id,
          type: 'error',
          runId: failedRun.id,
          summary,
          userAction,
          errorKind: isGeminiErr ? err.kind : undefined,
          needsBackupModel:
            isGeminiErr &&
            err.kind === 'model_not_found' &&
            !effectiveBackupModel,
          details,
          retryable: isGeminiErr ? err.retryable : true,
          retryPrompt: userPrompt,
          retryAttachments,
          retryMedia: true,
        });
        if (activeProjectIdRef.current === targetProject.id) {
          setMessages((prev) => [...prev, errorMsg]);
        }
        await refreshProjectsList();
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
          setThinkingStartedAt(null);
          setActiveRun(null);

          if (turnSucceeded) {
            const pendingQueue = queuedDraftsRef.current;
            const nextQueued = pendingQueue.find((d) => d.status === 'queued');
            if (nextQueued) {
              setQueuedDrafts((prev) =>
                prev.filter((d) => d.id !== nextQueued.id)
              );
              window.setTimeout(() => {
                void dispatchUserTurnImmediate(
                  nextQueued.text,
                  nextQueued.attachments,
                  nextQueued.mode
                );
              }, 0);
            }
          } else if (!pausedForBusy) {
            setQueuedDrafts((prev) =>
              prev.map((d) =>
                d.status === 'queued' ? { ...d, status: 'paused_failed' } : d
              )
            );
          }
        }
      }
    },
    [
      defaultFormat,
      dispatchUserTurnImmediate,
      effectiveApiKey,
      effectiveBackupModel,
      effectiveModel,
      refreshProjectsList,
      scheduleBusyRetry,
    ]
  );

  useEffect(() => {
    executeMediaTurnRef.current = executeMediaTurn;
  }, [executeMediaTurn]);

  const handleSendMessage = async (
    content: string,
    attachments: Array<Omit<MediaRecord, 'projectId'>>,
    mode?: AgentModeId
  ): Promise<boolean> => {
    if (!effectiveApiKey) {
      return false;
    }

    if (!effectiveModel) {
      setSettingsOpen(true);
      showToast('Select a Gemini model in Settings first.', 'info');
      return false;
    }

    if (thinkingStartedAt !== null || buildingVideoMessageId !== null) {
      const queuedItem: QueuedMessageDraft = {
        id: createDbId(),
        text: content,
        ...(mode ? { mode } : {}),
        attachments,
        createdAt: Date.now(),
        status: 'queued',
      };
      setQueuedDrafts((prev) => [...prev, queuedItem]);
      return true;
    }

    clearBusyRetryState();
    return dispatchUserTurnImmediate(content, attachments, mode);
  };

  const handleSelectAssistantOption = async (
    messageId: string,
    option: string
  ) => {
    const updated = await markAssistantOptionAnswered(messageId, option);
    if (updated && activeProjectIdRef.current === updated.projectId) {
      setMessages((prev) =>
        prev.map((m) => (m.id === updated.id ? updated : m))
      );
    }
    await handleSendMessage(option, []);
  };

  const handleAdjustLength = async (
    message: AssistantTextMessage,
    direction: 'shorter' | 'longer'
  ) => {
    if (
      !activeProject ||
      !message.lengthAdjust ||
      thinkingStartedAt !== null ||
      buildingVideoMessageId !== null
    ) {
      return;
    }
    const { lengthAdjust } = message;
    const markedMsg: AssistantTextMessage = {
      ...message,
      lengthAdjust: {
        ...lengthAdjust,
        adjustedApplied: true,
      },
    };
    await updateMessage(markedMsg);
    if (activeProjectIdRef.current === activeProject.id) {
      setMessages((prev) =>
        prev.map((m) => (m.id === markedMsg.id ? markedMsg : m))
      );
    }

    const nextTarget = adjustDurationTarget(lengthAdjust.targetSeconds, direction);
    const label = formatClockDuration(nextTarget);
    const adjustPrompt = `Make the video ${direction} (target ${label}): ${lengthAdjust.prompt}`;

    if (lengthAdjust.isMedia) {
      const route: RouteTurnResult = {
        route: 'media',
        reason: `Adjusting edit length to ${label} (${direction}).`,
        useFootage: true,
        referenceOnly: (lengthAdjust.referenceMediaIds?.length ?? 0) > 0,
        editExisting: true,
        referenceMediaIds: lengthAdjust.referenceMediaIds ?? [],
        usedAiClassifier: false,
      };
      await executeMediaTurn(
        activeProject,
        messages,
        adjustPrompt,
        [],
        createDbId(),
        route,
        {
          agentMode: lengthAdjust.mode,
          targetSecondsOverride: nextTarget,
        }
      );
      return;
    }

    await executeDirectorTurn(
      activeProject,
      messages,
      adjustPrompt,
      [],
      createDbId(),
      {
        agentMode: lengthAdjust.mode,
        targetSecondsOverride: nextTarget,
      }
    );
  };

  const handleHighQualityRender = async (targetVideoMsg: MediaVideoMessage) => {
    if (
      !activeProject ||
      thinkingStartedAt !== null ||
      buildingVideoMessageId !== null
    ) {
      return;
    }
    const allMedia = filterOutRenderedArtifacts(
      await listProjectMedia(activeProject.id),
      messages
    );
    const refIds = Array.from(
      new Set([
        ...(activeProject.brief?.referenceIds ?? []),
        ...allMedia.filter((r) => r.role === 'reference').map((r) => r.id),
      ])
    );
    const route: RouteTurnResult = {
      route: targetVideoMsg.editSpec.tracks.some((t) => t.kind === 'mg')
        ? 'hybrid'
        : 'media',
      reason: 'Re-rendering video in high quality.',
      useFootage: true,
      referenceOnly: refIds.length > 0,
      editExisting: true,
      targetMediaVideoId: targetVideoMsg.id,
      referenceMediaIds: refIds,
      usedAiClassifier: false,
    };
    await executeMediaTurn(
      activeProject,
      messages,
      targetVideoMsg.brief || 'Render high quality version',
      [],
      createDbId(),
      route,
      {
        agentMode: targetVideoMsg.mode,
        targetSecondsOverride: targetVideoMsg.durationSec,
        highQuality: true,
      }
    );
  };

  const handleCancelQueued = (draftId: string) => {
    setQueuedDrafts((prev) => prev.filter((d) => d.id !== draftId));
  };

  const handleSendQueuedNow = (draftId: string) => {
    if (thinkingStartedAt !== null || buildingVideoMessageId !== null) {
      return;
    }
    const target = queuedDrafts.find((d) => d.id === draftId);
    if (!target) return;
    setQueuedDrafts((prev) => prev.filter((d) => d.id !== draftId));
    void dispatchUserTurnImmediate(target.text, target.attachments, target.mode);
  };

  const handleRetryAssistantTurn = (assistantMessageId: string) => {
    if (
      !activeProject ||
      thinkingStartedAt !== null ||
      buildingVideoMessageId !== null
    ) {
      return;
    }
    if (!effectiveModel) {
      setSettingsOpen(true);
      showToast('Select a Gemini model in Settings first.', 'info');
      return;
    }

    const assistantIdx = messages.findIndex((m) => m.id === assistantMessageId);
    if (assistantIdx < 0) return;

    let userIdx = -1;
    for (let i = assistantIdx - 1; i >= 0; i--) {
      if (messages[i].type === 'user_text') {
        userIdx = i;
        break;
      }
    }
    if (userIdx < 0) return;

    const userMsg = messages[userIdx];
    if (userMsg.type !== 'user_text') return;

    const historyPrior = messages.slice(0, userIdx);
    const attachmentIds = (userMsg.attachments ?? []).map((a) => a.mediaId);
    const staleErrorsAfterUser = messages
      .slice(userIdx + 1)
      .filter((m) => m.type === 'error' || m.type === 'run_error');
    if (staleErrorsAfterUser.length > 0) {
      const removeIds = new Set(staleErrorsAfterUser.map((m) => m.id));
      const cleanedMessages = messages.filter((m) => !removeIds.has(m.id));
      setMessages(cleanedMessages);
      setMessageCountByProjectId((prev) => ({
        ...prev,
        [activeProject.id]: cleanedMessages.length,
      }));
    }

    void (async () => {
      for (const errMsg of staleErrorsAfterUser) {
        await deleteMessage(errMsg.id);
      }
      const mediaRecords =
        attachmentIds.length > 0
          ? await getMediaRecordsByIds(attachmentIds)
          : [];
      const route = await routeTurn({
        userText: userMsg.content,
        currentAttachments: userMsg.attachments ?? [],
        messages: historyPrior,
        useMediaEnabled: useMedia,
        apiKey: effectiveApiKey,
        modelName: effectiveModel,
        backupModelName: effectiveBackupModel || undefined,
      });
      if (route.route === 'media' || route.route === 'hybrid') {
        await executeMediaTurn(
          activeProject,
          [...historyPrior, userMsg],
          userMsg.content,
          mediaRecords,
          userMsg.id,
          route
        );
        return;
      }
      await executeDirectorTurn(
        activeProject,
        historyPrior,
        userMsg.content,
        mediaRecords,
        userMsg.id
      );
    })();
  };

  const handleRetryError = (errorMessage: ErrorMessage | RunErrorMessage) => {
    if (
      !activeProject ||
      (errorMessage.retryPrompt === undefined &&
        (!errorMessage.retryAttachments ||
          errorMessage.retryAttachments.length === 0)) ||
      thinkingStartedAt !== null ||
      buildingVideoMessageId !== null
    ) {
      return;
    }
    if (!effectiveModel) {
      setSettingsOpen(true);
      showToast('Select a Gemini model in Settings first.', 'info');
      return;
    }

    const attachmentIds = (errorMessage.retryAttachments ?? []).map(
      (a) => a.mediaId
    );
    const messagesWithoutError = messages.filter(
      (m) => m.id !== errorMessage.id
    );
    setMessages(messagesWithoutError);
    setMessageCountByProjectId((prev) => ({
      ...prev,
      [activeProject.id]: messagesWithoutError.length,
    }));

    void (async () => {
      await deleteMessage(errorMessage.id);
      const mediaRecords =
        attachmentIds.length > 0
          ? await getMediaRecordsByIds(attachmentIds)
          : [];
      const retryPromptText = errorMessage.retryPrompt ?? '';
      const latestActivePlanMsg =
        [...messagesWithoutError]
          .reverse()
          .find(
            (m): m is PlanMessage =>
              m.type === 'plan' && m.status !== 'superseded'
          ) ?? null;

      if (errorMessage.retryMedia) {
        const route = await routeTurn({
          userText: retryPromptText,
          currentAttachments: errorMessage.retryAttachments ?? [],
          messages: messagesWithoutError,
          useMediaEnabled: useMedia,
          apiKey: effectiveApiKey,
          modelName: effectiveModel,
          backupModelName: effectiveBackupModel || undefined,
        });
        const forcedRoute: RouteTurnResult =
          route.route === 'media' || route.route === 'hybrid'
            ? route
            : {
                route: 'media',
                reason: 'Retrying failed media edit.',
                useFootage: true,
                referenceOnly: false,
                editExisting: mediaRecords.length === 0,
                referenceMediaIds: [],
                usedAiClassifier: false,
              };
        await executeMediaTurn(
          activeProject,
          messagesWithoutError,
          retryPromptText,
          mediaRecords,
          createDbId(),
          forcedRoute
        );
        return;
      }

      if (
        mediaRecords.length === 0 &&
        !retryPromptText.includes('?') &&
        isBuildIntent(
          retryPromptText,
          latestActivePlanMsg ? latestActivePlanMsg.plan : null
        ) &&
        latestActivePlanMsg
      ) {
        if (startVideoBuildRef.current) {
          await startVideoBuildRef.current(
            activeProject,
            latestActivePlanMsg,
            messagesWithoutError
          );
        }
        return;
      }

      const route = await routeTurn({
        userText: retryPromptText,
        currentAttachments: errorMessage.retryAttachments ?? [],
        messages: messagesWithoutError,
        useMediaEnabled: useMedia,
        apiKey: effectiveApiKey,
        modelName: effectiveModel,
        backupModelName: effectiveBackupModel || undefined,
      });
      if (route.route === 'media' || route.route === 'hybrid') {
        await executeMediaTurn(
          activeProject,
          messagesWithoutError,
          retryPromptText,
          mediaRecords,
          createDbId(),
          route
        );
        return;
      }

      await executeDirectorTurn(
        activeProject,
        messagesWithoutError,
        retryPromptText,
        mediaRecords
      );
    })();
  };

  const handleUndoEdit = useCallback(
    async (assistantMessageId: string) => {
      const targetMsg = messages.find(
        (m): m is AssistantTextMessage =>
          m.id === assistantMessageId && m.type === 'assistant_text'
      );
      if (!targetMsg?.undoEdit || targetMsg.undoEdit.undone) {
        return;
      }
      const { undoEdit } = targetMsg;
      let restoredTargetMsg: ChatMessage | null = null;
      let restoredLegacyMsg: LegacyVideoMessage | null = null;

      if (undoEdit.targetKind === 'kit') {
        const history = kitHistoryRef.current.get(undoEdit.targetMessageId);
        const undoneSpec = history?.undo()?.spec ?? undoEdit.previousSpec;
        if (!undoneSpec) return;

        const saved = await updateKitVideoSpecInPlace({
          messageId: undoEdit.targetMessageId,
          spec: undoneSpec,
        });
        if (saved) {
          restoredTargetMsg = saved;
        }
        if (undoEdit.previousFormat) {
          const updatedProj = await updateProject(targetMsg.projectId, {
            format: undoEdit.previousFormat,
          });
          setProjects((prev) =>
            prev.map((p) => (p.id === updatedProj.id ? updatedProj : p))
          );
        }
      } else if (undoEdit.targetKind === 'plan' && undoEdit.previousPlan) {
        const existingPlanMsg = messages.find(
          (m): m is PlanMessage =>
            m.id === undoEdit.targetMessageId && m.type === 'plan'
        );
        if (existingPlanMsg) {
          const restoredFormat =
            undoEdit.previousFormat ?? existingPlanMsg.format;
          const restoredPlanMsg: PlanMessage = {
            ...existingPlanMsg,
            plan: undoEdit.previousPlan,
            format: restoredFormat,
          };
          await updateMessage(restoredPlanMsg);
          restoredTargetMsg = restoredPlanMsg;

          if (undoEdit.previousFormat) {
            const updatedProj = await updateProject(targetMsg.projectId, {
              format: undoEdit.previousFormat,
            });
            setProjects((prev) =>
              prev.map((p) => (p.id === updatedProj.id ? updatedProj : p))
            );
            const activeLegacy = [...messages]
              .reverse()
              .find(
                (m): m is LegacyVideoMessage =>
                  isLegacyVideoMessage(m) && m.status !== 'superseded'
              );
            if (activeLegacy && activeLegacy.format !== undoEdit.previousFormat) {
              const dims = getDimensionsForFormat(undoEdit.previousFormat);
              const restoredLegacy: LegacyVideoMessage = {
                ...activeLegacy,
                format: undoEdit.previousFormat,
                width: dims.width,
                height: dims.height,
              };
              await updateMessage(restoredLegacy);
              restoredLegacyMsg = restoredLegacy;
            }
          }
        }
      }

      const markedAssistantMsg: AssistantTextMessage = {
        ...targetMsg,
        undoEdit: {
          ...undoEdit,
          undone: true,
        },
      };
      await updateMessage(markedAssistantMsg);

      if (activeProjectIdRef.current === targetMsg.projectId) {
        setMessages((prev) =>
          prev.map((m) => {
            if (m.id === markedAssistantMsg.id) return markedAssistantMsg;
            if (restoredTargetMsg && m.id === restoredTargetMsg.id) {
              return restoredTargetMsg;
            }
            if (restoredLegacyMsg && m.id === restoredLegacyMsg.id) {
              return restoredLegacyMsg;
            }
            return m;
          })
        );
      }
      showToast('Edit undone', 'info');
    },
    [messages, showToast]
  );

  const executeVideoSceneQueue = useCallback(
    async (params: {
      projectId: string;
      planMessage: PlanMessage;
      initialVideoMessage: VideoMessage;
      sceneIdsToBuild: Set<string>;
      initialRepairContextBySceneId?: Record<
        string,
        { previousCode: string; errorMessage: string }
      >;
    }) => {
      const {
        projectId,
        planMessage,
        initialVideoMessage,
        sceneIdsToBuild,
        initialRepairContextBySceneId,
      } = params;

      const controller = new AbortController();
      videoAbortControllerRef.current = controller;
      setBuildingVideoMessageId(initialVideoMessage.id);
      setActiveVideoStatusDetail(null);
      setActiveVideoWaitStartedAt(Date.now());

      let workingVideo: VideoMessage = initialVideoMessage;
      let pausedByBusy = false;
      let pausedBusyMessage: string | undefined;

      const commitVideoState = async (
        nextVideo: VideoMessage,
        persistToDb: boolean
      ) => {
        workingVideo = nextVideo;
        if (activeProjectIdRef.current === projectId) {
          setMessages((prev) =>
            prev.map((m) => (m.id === nextVideo.id ? nextVideo : m))
          );
        }
        if (persistToDb) {
          await updateMessage(nextVideo);
        }
      };

      const plan = planMessage.plan;
      const otherScenesSummary = plan.scenes.map((s) => ({
        name: s.name,
        motion: s.motion,
      }));

      const endOfBuildRetryIds: string[] = [];

      const applyBusyPause = async (
        targetSceneId: string,
        targetSceneName: string,
        planSceneSpecHash: string,
        result: Extract<Awaited<ReturnType<typeof buildSingleScene>>, { ok: false }>,
        candidateScopeIds: Set<string>
      ) => {
        pausedByBusy = true;
        pausedBusyMessage = result.userAction
          ? `${result.error} ${result.userAction}`
          : result.error;
        const statusNoteLabel =
          result.errorKind === 'quota_day'
            ? 'Daily quota used up'
            : result.errorKind === 'quota_minute'
              ? 'Rate limit reached'
              : result.errorKind === 'timeout' ||
                  result.errorKind === 'timeout_budget'
                ? 'Timed out'
                : 'Model overloaded';

        await commitVideoState(
          {
            ...workingVideo,
            scenes: workingVideo.scenes.map((s) => {
              if (s.sceneId === targetSceneId) {
                return {
                  ...s,
                  name: targetSceneName,
                  specHash: planSceneSpecHash,
                  status: 'pending',
                  statusNote: statusNoteLabel,
                  modelName: result.modelName,
                  tokens: s.tokens + result.tokens,
                  promptTokens: (s.promptTokens ?? 0) + result.promptTokens,
                  outputTokens: (s.outputTokens ?? 0) + result.outputTokens,
                  thoughtTokens: (s.thoughtTokens ?? 0) + result.thoughtTokens,
                  elapsedMs: s.elapsedMs + result.elapsedMs,
                  error: undefined,
                  errorKind: undefined,
                };
              }
              if (
                candidateScopeIds.has(s.sceneId) &&
                s.status !== 'ok' &&
                s.status !== 'failed'
              ) {
                return {
                  ...s,
                  status: 'pending',
                  statusNote: statusNoteLabel,
                  error: undefined,
                  errorKind: undefined,
                };
              }
              return s;
            }),
          },
          true
        );
      };

      try {
        for (let idx = 0; idx < plan.scenes.length; idx++) {
          const planScene = plan.scenes[idx];
          if (!sceneIdsToBuild.has(planScene.id)) continue;

          if (controller.signal.aborted) {
            throw new DOMException('Aborted', 'AbortError');
          }

          setActiveVideoWaitStartedAt(Date.now());

          const initialStage = initialRepairContextBySceneId?.[planScene.id]
            ? 'repairing'
            : 'writing';

          await commitVideoState(
            {
              ...workingVideo,
              scenes: workingVideo.scenes.map((s) =>
                s.sceneId === planScene.id
                  ? {
                      ...s,
                      name: planScene.name,
                      specHash: computeSceneSpecHash(planScene),
                      status: initialStage,
                      statusNote: undefined,
                      error: undefined,
                      errorKind: undefined,
                    }
                  : s
              ),
            },
            false
          );

          const result = await buildSingleScene({
            apiKey: effectiveApiKey,
            modelName: effectiveModel,
            backupModelName: effectiveBackupModel || undefined,
            format: workingVideo.format,
            width: workingVideo.width,
            height: workingVideo.height,
            fps: workingVideo.fps,
            style: plan.style,
            scene: planScene,
            sceneIndex: idx,
            totalScenes: plan.scenes.length,
            otherScenes: otherScenesSummary,
            initialRepairContext: initialRepairContextBySceneId?.[planScene.id],
            signal: controller.signal,
            probeScene: async (probeReq) => {
              if (!probeRef.current) {
                return { ok: true };
              }
              return probeRef.current.probeScene(probeReq);
            },
            onStageChange: (stage) => {
              if (controller.signal.aborted) return;
              workingVideo = {
                ...workingVideo,
                scenes: workingVideo.scenes.map((s) =>
                  s.sceneId === planScene.id ? { ...s, status: stage } : s
                ),
              };
              if (activeProjectIdRef.current === projectId) {
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === workingVideo.id ? workingVideo : m
                  )
                );
              }
            },
            onStatus: (ev) => {
              if (!controller.signal.aborted) {
                setActiveVideoStatusDetail(ev ? ev.message : null);
              }
            },
            onUsage: (delta) => {
              setActiveVideoWaitStartedAt(Date.now());
              setSessionUsage((prev) => ({
                requestsMade: prev.requestsMade + delta.requestsMade,
                promptTokens: prev.promptTokens + delta.promptTokens,
                outputTokens: prev.outputTokens + delta.outputTokens,
                thoughtTokens: (prev.thoughtTokens ?? 0) + delta.thoughtTokens,
              }));
            },
          });

          setActiveVideoStatusDetail(null);

          if (result.ok) {
            setCompiledByVideoId((prev) => ({
              ...prev,
              [workingVideo.id]: {
                ...(prev[workingVideo.id] ?? {}),
                [planScene.id]: result.component,
              },
            }));

            await commitVideoState(
              {
                ...workingVideo,
                scenes: workingVideo.scenes.map((s) =>
                  s.sceneId === planScene.id
                    ? {
                        ...s,
                        name: planScene.name,
                        specHash: computeSceneSpecHash(planScene),
                        status: 'ok',
                        statusNote: undefined,
                        modelName: result.modelName,
                        code: result.code,
                        rawOutputs: result.rawOutputs,
                        attempts: result.attempts,
                        tokens: result.tokens,
                        promptTokens: result.promptTokens,
                        outputTokens: result.outputTokens,
                        thoughtTokens: result.thoughtTokens,
                        elapsedMs: result.elapsedMs,
                        error: undefined,
                        errorKind: undefined,
                      }
                    : s
                ),
              },
              true
            );
          } else if (result.transientBusy) {
            await applyBusyPause(
              planScene.id,
              planScene.name,
              computeSceneSpecHash(planScene),
              result,
              sceneIdsToBuild
            );
            break;
          } else {
            const fullSceneError = result.userAction
              ? `${result.error} ${result.userAction}`
              : result.error;
            if (isEndOfBuildRetryEligible(result.errorKind)) {
              endOfBuildRetryIds.push(planScene.id);
            }
            await commitVideoState(
              {
                ...workingVideo,
                scenes: workingVideo.scenes.map((s) =>
                  s.sceneId === planScene.id
                    ? {
                        ...s,
                        name: planScene.name,
                        specHash: computeSceneSpecHash(planScene),
                        status: 'failed',
                        statusNote: undefined,
                        modelName: result.modelName,
                        code: result.code,
                        rawOutputs: result.rawOutputs,
                        attempts: result.attempts,
                        tokens: result.tokens,
                        promptTokens: result.promptTokens,
                        outputTokens: result.outputTokens,
                        thoughtTokens: result.thoughtTokens,
                        elapsedMs: result.elapsedMs,
                        error: fullSceneError,
                        errorKind: result.errorKind,
                      }
                    : s
                ),
              },
              true
            );
          }
        }

        // End-of-build single automatic retry for scenes that failed for a
        // transient or model reason (overloaded, timeout, quota, model_not_found).
        if (
          !controller.signal.aborted &&
          !pausedByBusy &&
          endOfBuildRetryIds.length > 0
        ) {
          const retryScopeIds = new Set(endOfBuildRetryIds);
          const retryPrimaryModel = effectiveBackupModel || effectiveModel;
          const retryStatusNote = effectiveBackupModel
            ? RETRYING_ON_BACKUP_MODEL_NOTE
            : 'retrying failed scene';

          for (const retrySceneId of endOfBuildRetryIds) {
            const idx = plan.scenes.findIndex((s) => s.id === retrySceneId);
            if (idx < 0) continue;
            const planScene = plan.scenes[idx];

            if (controller.signal.aborted) {
              throw new DOMException('Aborted', 'AbortError');
            }

            setActiveVideoWaitStartedAt(Date.now());
            const existingRecord = workingVideo.scenes.find(
              (s) => s.sceneId === planScene.id
            );
            const retryStage = initialRepairContextBySceneId?.[planScene.id]
              ? 'repairing'
              : 'writing';

            await commitVideoState(
              {
                ...workingVideo,
                scenes: workingVideo.scenes.map((s) =>
                  s.sceneId === planScene.id
                    ? {
                        ...s,
                        status: retryStage,
                        statusNote: retryStatusNote,
                        error: undefined,
                        errorKind: undefined,
                      }
                    : s
                ),
              },
              false
            );

            const retryResult = await buildSingleScene({
              apiKey: effectiveApiKey,
              modelName: retryPrimaryModel,
              backupModelName: undefined,
              format: workingVideo.format,
              width: workingVideo.width,
              height: workingVideo.height,
              fps: workingVideo.fps,
              style: plan.style,
              scene: planScene,
              sceneIndex: idx,
              totalScenes: plan.scenes.length,
              otherScenes: otherScenesSummary,
              initialRepairContext: initialRepairContextBySceneId?.[planScene.id],
              signal: controller.signal,
              probeScene: async (probeReq) => {
                if (!probeRef.current) {
                  return { ok: true };
                }
                return probeRef.current.probeScene(probeReq);
              },
              onStageChange: (stage) => {
                if (controller.signal.aborted) return;
                workingVideo = {
                  ...workingVideo,
                  scenes: workingVideo.scenes.map((s) =>
                    s.sceneId === planScene.id ? { ...s, status: stage } : s
                  ),
                };
                if (activeProjectIdRef.current === projectId) {
                  setMessages((prev) =>
                    prev.map((m) =>
                      m.id === workingVideo.id ? workingVideo : m
                    )
                  );
                }
              },
              onStatus: (ev) => {
                if (!controller.signal.aborted) {
                  setActiveVideoStatusDetail(ev ? ev.message : null);
                }
              },
              onUsage: (delta) => {
                setActiveVideoWaitStartedAt(Date.now());
                setSessionUsage((prev) => ({
                  requestsMade: prev.requestsMade + delta.requestsMade,
                  promptTokens: prev.promptTokens + delta.promptTokens,
                  outputTokens: prev.outputTokens + delta.outputTokens,
                  thoughtTokens: (prev.thoughtTokens ?? 0) + delta.thoughtTokens,
                }));
              },
            });

            setActiveVideoStatusDetail(null);

            const prevRawOutputs = existingRecord?.rawOutputs ?? [];
            const prevAttempts = existingRecord?.attempts ?? [];
            const prevTokens = existingRecord?.tokens ?? 0;
            const prevPromptTokens = existingRecord?.promptTokens ?? 0;
            const prevOutputTokens = existingRecord?.outputTokens ?? 0;
            const prevThoughtTokens = existingRecord?.thoughtTokens ?? 0;
            const prevElapsedMs = existingRecord?.elapsedMs ?? 0;

            if (retryResult.ok) {
              setCompiledByVideoId((prev) => ({
                ...prev,
                [workingVideo.id]: {
                  ...(prev[workingVideo.id] ?? {}),
                  [planScene.id]: retryResult.component,
                },
              }));

              await commitVideoState(
                {
                  ...workingVideo,
                  scenes: workingVideo.scenes.map((s) =>
                    s.sceneId === planScene.id
                      ? {
                          ...s,
                          name: planScene.name,
                          specHash: computeSceneSpecHash(planScene),
                          status: 'ok',
                          statusNote: undefined,
                          modelName: retryResult.modelName,
                          code: retryResult.code,
                          rawOutputs: [...prevRawOutputs, ...retryResult.rawOutputs],
                          attempts: [...prevAttempts, ...retryResult.attempts],
                          tokens: prevTokens + retryResult.tokens,
                          promptTokens: prevPromptTokens + retryResult.promptTokens,
                          outputTokens: prevOutputTokens + retryResult.outputTokens,
                          thoughtTokens:
                            prevThoughtTokens + retryResult.thoughtTokens,
                          elapsedMs: prevElapsedMs + retryResult.elapsedMs,
                          error: undefined,
                          errorKind: undefined,
                        }
                      : s
                  ),
                },
                true
              );
            } else if (retryResult.transientBusy) {
              await applyBusyPause(
                planScene.id,
                planScene.name,
                computeSceneSpecHash(planScene),
                retryResult,
                retryScopeIds
              );
              break;
            } else {
              const fullRetryError = retryResult.userAction
                ? `${retryResult.error} ${retryResult.userAction}`
                : retryResult.error;
              await commitVideoState(
                {
                  ...workingVideo,
                  scenes: workingVideo.scenes.map((s) =>
                    s.sceneId === planScene.id
                      ? {
                          ...s,
                          name: planScene.name,
                          specHash: computeSceneSpecHash(planScene),
                          status: 'failed',
                          statusNote: undefined,
                          modelName: retryResult.modelName,
                          code: retryResult.code || existingRecord?.code || '',
                          rawOutputs: [...prevRawOutputs, ...retryResult.rawOutputs],
                          attempts: [...prevAttempts, ...retryResult.attempts],
                          tokens: prevTokens + retryResult.tokens,
                          promptTokens: prevPromptTokens + retryResult.promptTokens,
                          outputTokens: prevOutputTokens + retryResult.outputTokens,
                          thoughtTokens:
                            prevThoughtTokens + retryResult.thoughtTokens,
                          elapsedMs: prevElapsedMs + retryResult.elapsedMs,
                          error: fullRetryError,
                          errorKind: retryResult.errorKind,
                        }
                      : s
                  ),
                },
                true
              );
            }
          }
        }
      } catch (err: unknown) {
        if (!isAbortError(err) && !controller.signal.aborted) {
          const fallbackMsg = err instanceof Error ? err.message : String(err);
          showToast(fallbackMsg, 'danger');
        }
      } finally {
        const wasAborted = controller.signal.aborted;
        const finalizedScenes: VideoSceneRecord[] = workingVideo.scenes.map(
          (scene) => {
            if (scene.status === 'ok' || scene.status === 'failed') {
              return scene;
            }
            if (wasAborted) {
              return {
                ...scene,
                status: 'pending',
                statusNote: 'Stopped',
                error: undefined,
              };
            }
            if (pausedByBusy) {
              return {
                ...scene,
                status: 'pending',
                statusNote: scene.statusNote ?? 'Paused',
                error: undefined,
              };
            }
            return {
              ...scene,
              status: 'failed',
              error: 'Scene build did not complete.',
            };
          }
        );

        let finalStatus: VideoStatus;
        let pauseReason: VideoMessage['pauseReason'] = undefined;

        if (wasAborted) {
          finalStatus = 'paused';
          pauseReason = 'stopped';
        } else if (pausedByBusy) {
          finalStatus = 'paused';
          pauseReason = 'google_busy';
        } else {
          const okCount = finalizedScenes.filter((s) => s.status === 'ok').length;
          finalStatus =
            okCount === finalizedScenes.length
              ? 'ready'
              : okCount > 0
                ? 'partial'
                : 'failed';
        }

        await commitVideoState(
          {
            ...workingVideo,
            status: finalStatus,
            pauseReason,
            pauseMessage:
              finalStatus === 'paused' && pausedByBusy
                ? pausedBusyMessage
                : undefined,
            scenes: finalizedScenes,
            finishedAt: Date.now(),
          },
          true
        );

        let haltExplanation: string | null = null;
        if (finalStatus === 'failed') {
          const firstError = (
            finalizedScenes.find((s) => s.status === 'failed')?.error ??
            'Unknown error'
          )
            .trim()
            .slice(0, 120);
          haltExplanation = `I ran into an error building your video. ${firstError}. Tap Retry on any failed scene or try a different model in Settings.`;
        } else if (finalStatus === 'partial') {
          const okCount = finalizedScenes.filter(
            (s) => s.status === 'ok'
          ).length;
          const firstError = (
            finalizedScenes.find((s) => s.status === 'failed')?.error ??
            'Unknown error'
          )
            .trim()
            .slice(0, 100);
          haltExplanation = `I built ${okCount} of ${finalizedScenes.length} scenes. ${firstError}. You can retry the failed scenes individually.`;
        } else if (finalStatus === 'paused' && pauseReason === 'google_busy') {
          haltExplanation =
            "Google's servers were busy so I paused the build. Tap Resume on the video card to continue from where it stopped, or switch to another model in Settings.";
        }

        if (haltExplanation) {
          const explanationMsg = await addMessage({
            projectId,
            type: 'assistant_text',
            content: haltExplanation,
            createdAt: Date.now(),
          });
          if (activeProjectIdRef.current === projectId) {
            setMessages((prev) => [...prev, explanationMsg]);
          }
        }

        await refreshProjectsList();

        if (videoAbortControllerRef.current === controller) {
          videoAbortControllerRef.current = null;
          setBuildingVideoMessageId(null);
          setActiveVideoStatusDetail(null);
          setActiveVideoWaitStartedAt(null);
        }
      }
    },
    [
      effectiveApiKey,
      effectiveBackupModel,
      effectiveModel,
      refreshProjectsList,
      showToast,
    ]
  );

  const startVideoBuildForPlan = useCallback(
    async (
      targetProject: Project,
      planMsg: PlanMessage,
      currentMessages: ChatMessage[],
      minCreatedAt?: number
    ) => {
      if (!effectiveApiKey || !effectiveModel) return;

      const durationValidation = validatePlanTotalDuration(
        planMsg.plan,
        planMsg.projectType
      );
      if (!durationValidation.valid) {
        showToast(
          durationValidation.error || 'Adjust scene durations before building.',
          'danger'
        );
        return;
      }

      const approvedPlanMsg: PlanMessage =
        planMsg.status === 'approved'
          ? planMsg
          : { ...planMsg, status: 'approved' };

      if (planMsg.status !== 'approved') {
        await updateMessage(approvedPlanMsg);
        if (activeProjectIdRef.current === targetProject.id) {
          setMessages((prev) =>
            prev.map((m) => (m.id === approvedPlanMsg.id ? approvedPlanMsg : m))
          );
        }
      }

      const existingLinkedVideo = [...currentMessages]
        .reverse()
        .find(
          (m): m is LegacyVideoMessage =>
            isLegacyVideoMessage(m) &&
            m.planMessageId === approvedPlanMsg.id &&
            m.status !== 'superseded'
        );

      const prevCompiled = existingLinkedVideo
        ? compiledByVideoId[existingLinkedVideo.id] ?? {}
        : {};

      const sceneIdsToBuild = new Set<string>();
      const reusedCompiled: Record<string, CompiledComponentType> = {};
      const scenes: VideoSceneRecord[] = approvedPlanMsg.plan.scenes.map(
        (planScene) => {
          const specHash = computeSceneSpecHash(planScene);
          const existingRecord = existingLinkedVideo?.scenes.find(
            (s) => s.sceneId === planScene.id
          );
          if (
            existingRecord &&
            existingRecord.status === 'ok' &&
            existingRecord.specHash === specHash &&
            existingRecord.code
          ) {
            const compiled =
              prevCompiled[planScene.id] ??
              (() => {
                const res = compileComponent(existingRecord.code);
                return res.ok ? res.component : undefined;
              })();
            if (compiled) {
              reusedCompiled[planScene.id] = compiled;
              return {
                ...existingRecord,
                name: planScene.name,
                specHash,
              };
            }
          }
          sceneIdsToBuild.add(planScene.id);
          return {
            sceneId: planScene.id,
            name: planScene.name,
            specHash,
            status: 'pending',
            code: '',
            attempts: [],
            tokens: 0,
            elapsedMs: 0,
          };
        }
      );

      if (sceneIdsToBuild.size === 0) {
        for (const sc of approvedPlanMsg.plan.scenes) {
          sceneIdsToBuild.add(sc.id);
        }
        for (let i = 0; i < scenes.length; i++) {
          scenes[i] = {
            ...scenes[i],
            status: 'pending',
            statusNote: undefined,
            error: undefined,
            errorKind: undefined,
          };
        }
      }

      const format = approvedPlanMsg.format ?? targetProject.format ?? '16:9';
      const { width, height } = getDimensionsForFormat(format);
      const fps = VIDEO_FPS;

      const { createdVideoMessage, allMessages } = await saveNewVideoBuildTurn({
        projectId: targetProject.id,
        planMessageId: approvedPlanMsg.id,
        planVersion: approvedPlanMsg.version,
        scenes,
        width,
        height,
        fps,
        modelName: effectiveModel,
        format,
        ...(minCreatedAt !== undefined
          ? { createdAt: Math.max(Date.now(), minCreatedAt) }
          : {}),
      });

      if (Object.keys(reusedCompiled).length > 0) {
        setCompiledByVideoId((prev) => ({
          ...prev,
          [createdVideoMessage.id]: reusedCompiled,
        }));
      }

      if (activeProjectIdRef.current === targetProject.id) {
        setMessages(allMessages);
      }
      await refreshProjectsList();

      await executeVideoSceneQueue({
        projectId: targetProject.id,
        planMessage: approvedPlanMsg,
        initialVideoMessage: createdVideoMessage,
        sceneIdsToBuild,
      });
    },
    [
      compiledByVideoId,
      effectiveApiKey,
      effectiveModel,
      executeVideoSceneQueue,
      refreshProjectsList,
      showToast,
    ]
  );

  useEffect(() => {
    startVideoBuildRef.current = startVideoBuildForPlan;
  }, [startVideoBuildForPlan]);
  const handleRuntimeErrorDetected = useCallback(
    async (videoMessageId: string, errorMessage: string) => {
      if (buildingVideoMessageId !== null || !effectiveModel || !effectiveApiKey) {
        return;
      }

      const dedupeKey = `${videoMessageId}:${errorMessage}`;
      if (handledRuntimeErrorsRef.current.has(dedupeKey)) {
        return;
      }
      handledRuntimeErrorsRef.current.add(dedupeKey);

      const videoMsg = messages.find(
        (m): m is LegacyVideoMessage =>
          m.id === videoMessageId && isLegacyVideoMessage(m)
      );
      if (!videoMsg || videoMsg.status === 'superseded') return;

      const planMsg = messages.find(
        (m): m is PlanMessage =>
          m.id === videoMsg.planMessageId && m.type === 'plan'
      );
      if (!planMsg) return;

      const compiledMap = compiledByVideoId[videoMsg.id] ?? {};
      const theme = buildSceneTheme(planMsg.plan.style);

      let targetSceneId: string | null = null;
      let targetSceneError = errorMessage;

      if (probeRef.current) {
        for (const record of videoMsg.scenes) {
          if (record.status !== 'ok') continue;
          const compiled = compiledMap[record.sceneId];
          const planScene = planMsg.plan.scenes.find(
            (s) => s.id === record.sceneId
          );
          if (!compiled || !planScene) continue;

          const probeOutcome = await probeRef.current.probeScene({
            component: compiled,
            props: {
              texts: planScene.onScreenText,
              theme,
              durationInFrames: secondsToFrames(
                planScene.durationSeconds,
                videoMsg.fps
              ),
            },
            width: videoMsg.width,
            height: videoMsg.height,
            fps: videoMsg.fps,
          });

          if (!probeOutcome.ok) {
            targetSceneId = record.sceneId;
            targetSceneError = probeOutcome.error;
            break;
          }
        }
      }

      if (!targetSceneId) {
        const firstOk = videoMsg.scenes.find((s) => s.status === 'ok');
        targetSceneId = firstOk?.sceneId ?? null;
      }
      if (!targetSceneId) return;

      const previousCode =
        videoMsg.scenes.find((s) => s.sceneId === targetSceneId)?.code ?? '';

      showToast(
        'Playback runtime error detected — repairing scene...',
        'info'
      );

      const resetVideo: VideoMessage = {
        ...videoMsg,
        status: 'building',
        pauseReason: undefined,
        startedAt: Date.now(),
        finishedAt: undefined,
        scenes: videoMsg.scenes.map((s) =>
          s.sceneId === targetSceneId
            ? {
                ...s,
                status: 'repairing',
                statusNote: undefined,
                error: undefined,
              }
            : s
        ),
      };

      await updateMessage(resetVideo);
      setMessages((prev) =>
        prev.map((m) => (m.id === resetVideo.id ? resetVideo : m))
      );

      await executeVideoSceneQueue({
        projectId: videoMsg.projectId,
        planMessage: planMsg,
        initialVideoMessage: resetVideo,
        sceneIdsToBuild: new Set([targetSceneId]),
        initialRepairContextBySceneId: {
          [targetSceneId]: {
            previousCode,
            errorMessage: targetSceneError,
          },
        },
      });
    },
    [
      buildingVideoMessageId,
      compiledByVideoId,
      effectiveApiKey,
      effectiveModel,
      executeVideoSceneQueue,
      messages,
      showToast,
    ]
  );

  const stageContext = useMemo(() => {
    const latestVideo =
      [...messages]
        .reverse()
        .find(
          (m): m is LegacyVideoMessage =>
            isLegacyVideoMessage(m) && m.status !== 'superseded'
        ) ?? null;

    if (!latestVideo) {
      return {
        latestVideo: null,
        linkedPlan: null,
        compiledBySceneId: {} as Record<string, CompiledComponentType>,
      };
    }

    const planMsg = messages.find(
      (m): m is PlanMessage =>
        m.id === latestVideo.planMessageId && m.type === 'plan'
    );

    return {
      latestVideo,
      linkedPlan: planMsg ? planMsg.plan : null,
      compiledBySceneId: compiledByVideoId[latestVideo.id] ?? {},
    };
  }, [compiledByVideoId, messages]);

  if (!hydrated) {
    return (
      <div className="flex h-dvh w-full items-center justify-center bg-bg">
        <div className="h-8 w-8 animate-pulse rounded-full bg-surface-2" />
      </div>
    );
  }

  if (!effectiveApiKey) {
    return (
      <Onboarding
        onComplete={(result) => {
          setApiKey(result.apiKey);
          setSelectedModel(result.selectedModel);
          setModels(result.models);
        }}
      />
    );
  }

  return (
    <div
      style={vvHeight !== null ? { height: `${vvHeight}px` } : undefined}
      className="flex h-dvh w-full flex-col overflow-hidden bg-bg text-text"
    >
      {!isOnline && (
        <div
          role="status"
          className="flex shrink-0 items-center justify-center gap-2 border-b border-warning/30 bg-warning/12 px-4 py-2 text-xs text-text"
        >
          <WifiOff className="h-3.5 w-3.5 shrink-0 text-warning" />
          <span>
            You are offline. Local projects and saved messages continue to work.
          </span>
        </div>
      )}

      <div className="flex min-h-0 flex-1 overflow-hidden">
        <div className="flex min-h-0 w-full min-w-0 flex-col md:w-[clamp(340px,36vw,440px)] md:shrink-0 md:border-r md:border-border">
          <TopBar
            project={activeProject}
            onOpenProjects={() => setProjectsOpen(true)}
            onOpenSettings={() => setSettingsOpen(true)}
            onRenameProject={async (newTitle) => {
              if (!activeProject) return;
              await handleRenameProject(activeProject.id, newTitle);
            }}
          />

          {loadingProjects ? (
            <div className="flex-1 space-y-3 p-4">
              <div className="h-12 animate-pulse rounded-[12px] bg-surface-2" />
              <div className="h-12 w-3/4 animate-pulse rounded-[12px] bg-surface-2" />
            </div>
          ) : (
            <ChatPanel
              project={activeProject}
              messages={messages}
              runsById={runsById}
              activeRun={activeRun}
              loadingMessages={loadingMessages}
              focusComposerSignal={focusComposerSignal}
              buildingVideoMessageId={buildingVideoMessageId}
              queuedDrafts={queuedDrafts}
              cachedMediaById={cachedMediaById}
              pausedBusyRetry={pausedBusyRetry}
              onRetryBusyNow={handleRetryBusyNow}
              onCancelBusyRetry={handleCancelBusyRetry}
              onSendMessage={handleSendMessage}
              onStopThinking={abortInFlight}
              onCancelQueued={handleCancelQueued}
              onSendQueuedNow={handleSendQueuedNow}
              onRetryAssistantTurn={handleRetryAssistantTurn}
              onRetryError={handleRetryError}
              onUndoEdit={(id) => void handleUndoEdit(id)}
              onSelectAssistantOption={(msgId, opt) =>
                void handleSelectAssistantOption(msgId, opt)
              }
              onAdjustLength={(msg, dir) => void handleAdjustLength(msg, dir)}
              onRequestMediaEdit={() => setFocusComposerSignal((n) => n + 1)}
              onHighQualityRender={(msg) => void handleHighQualityRender(msg)}
              hasBackupModel={Boolean(effectiveBackupModel)}
              onOpenSettings={() => setSettingsOpen(true)}
              formatPreference={composerFormat}
              onFormatChange={(fmt) => void handleComposerFormatChange(fmt)}
            />
          )}
        </div>

        <div className="hidden min-w-0 flex-1 md:flex">
          <StagePanel
            project={activeProject}
            formatPreference={composerFormat}
            latestVideo={stageContext.latestVideo}
            linkedPlan={stageContext.linkedPlan}
            compiledBySceneId={stageContext.compiledBySceneId}
            activeVideoStatusDetail={activeVideoStatusDetail}
            activeVideoWaitStartedAt={activeVideoWaitStartedAt}
            onStopBuild={abortInFlight}
            onRuntimeErrorDetected={(videoId, errMsg) =>
              void handleRuntimeErrorDetected(videoId, errMsg)
            }
          />
        </div>
      </div>

      <SceneRuntimeProbe ref={probeRef} />

      <ProjectsDrawer
        open={projectsOpen}
        onClose={() => setProjectsOpen(false)}
        projects={drawerProjects}
        activeProjectId={activeProjectId}
        loading={loadingProjects}
        onSelectProject={(id) => void handleSelectProject(id)}
        onNewProject={handleNewProject}
        onRenameProject={handleRenameProject}
        onDeleteProject={handleDeleteProject}
      />

      <SettingsSheet
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        apiKey={effectiveApiKey}
        selectedModel={effectiveModel}
        backupModel={effectiveBackupModel}
        models={models}
        autoBuild={autoBuild}
        onAutoBuildChange={setAutoBuild}
        useMedia={useMedia}
        onUseMediaChange={setUseMedia}
        autoBackupModels={autoBackupModels}
        onAutoBackupModelsChange={setAutoBackupModels}
        defaultFormat={defaultFormat}
        onDefaultFormatChange={setDefaultFormat}
        sessionUsage={sessionUsage}
        onResetSessionUsage={() => setSessionUsage(EMPTY_SESSION_USAGE)}
        onApiKeyUpdated={(newKey) => setApiKey(newKey)}
        onApiKeyRemoved={() => {
          abortInFlight();
          clearStoredModel();
          clearStoredBackupModel();
          setApiKey('');
          setSelectedModel('');
          setBackupModel('');
          setModels([]);
        }}
        onModelsUpdated={(nextModels, nextSelected) => {
          setModels(nextModels);
          setSelectedModel(nextSelected);
        }}
        onModelSelected={(modelName) => setSelectedModel(modelName)}
        onBackupModelSelected={(modelName) => setBackupModel(modelName)}
        onLocalDataDeleted={loadWorkspaceProjects}
      />
    </div>
  );
}

export function AppShell() {
  return (
    <ToastProvider>
      <ErrorBoundary
        resetKey="motionai-shell"
        fallback={(error, reset) => (
          <div className="flex min-h-dvh flex-col items-center justify-center bg-bg p-6 text-center text-text">
            <div className="max-w-md rounded-[16px] border border-border bg-surface-1 p-6 space-y-4">
              <h1 className="text-lg font-semibold">Something went wrong</h1>
              <p className="font-mono text-xs text-text-secondary break-words">
                {error.message}
              </p>
              <Button variant="primary" onClick={reset}>
                Reload workspace
              </Button>
            </div>
          </div>
        )}
      >
        <WorkspaceShell />
      </ErrorBoundary>
    </ToastProvider>
  );
}

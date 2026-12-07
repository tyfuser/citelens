import type {
  ContextTelemetry,
  DocumentInfo,
  EvidenceChunk,
  GroundingAudit,
  GroundingSentence,
  LLMSettings,
  McpConfigResponse,
  NormalizedBBox,
  ResearchHopEvent,
  ResearchPlanEvent,
  SearchScope,
  StudioFlashcard,
  StudioMode,
  StudioOutlineResult,
  StudioSummaryResult,
  SystemStatus,
} from './types';

const STORAGE_KEY = 'citelens.llm_settings.v1';
const API_KEY_SESSION_KEY = 'citelens.llm_apikey.v1';

export const DEFAULT_LLM_SETTINGS: LLMSettings = {
  baseUrl: '',
  model: '',
  apiKey: '',
  topK: 6,
};

export function loadLLMSettings(): LLMSettings {
  try {
    let apiKey = '';
    try {
      apiKey = sessionStorage.getItem(API_KEY_SESSION_KEY) ?? '';
    } catch {
      // ignore sessionStorage access errors
    }

    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_LLM_SETTINGS, apiKey };
    const parsed = JSON.parse(raw) as Partial<LLMSettings>;

    // Strip any legacy apiKey persisted in localStorage and migrate to sessionStorage
    if (typeof parsed.apiKey === 'string') {
      if (!apiKey && parsed.apiKey) {
        apiKey = parsed.apiKey;
        try {
          sessionStorage.setItem(API_KEY_SESSION_KEY, apiKey);
        } catch {
          // ignore
        }
      }
      try {
        const sanitized = {
          baseUrl: typeof parsed.baseUrl === 'string' ? parsed.baseUrl : '',
          model: typeof parsed.model === 'string' ? parsed.model : '',
          topK:
            typeof parsed.topK === 'number' && parsed.topK >= 2 && parsed.topK <= 15
              ? parsed.topK
              : 6,
        };
        localStorage.setItem(STORAGE_KEY, JSON.stringify(sanitized));
      } catch {
        // ignore
      }
    }

    return {
      baseUrl: typeof parsed.baseUrl === 'string' ? parsed.baseUrl : '',
      model: typeof parsed.model === 'string' ? parsed.model : '',
      apiKey,
      topK: typeof parsed.topK === 'number' && parsed.topK >= 2 && parsed.topK <= 15 ? parsed.topK : 6,
    };
  } catch {
    return { ...DEFAULT_LLM_SETTINGS };
  }
}

export function saveLLMSettings(settings: LLMSettings): void {
  try {
    const nonSecret = {
      baseUrl: settings.baseUrl,
      model: settings.model,
      topK: settings.topK,
    };
    localStorage.setItem(STORAGE_KEY, JSON.stringify(nonSecret));
  } catch {
    // ignore storage quota errors
  }
  try {
    if (settings.apiKey.trim()) {
      sessionStorage.setItem(API_KEY_SESSION_KEY, settings.apiKey);
    } else {
      sessionStorage.removeItem(API_KEY_SESSION_KEY);
    }
  } catch {
    // ignore sessionStorage errors
  }
}

export function normalizeBBox(raw: unknown): NormalizedBBox {
  if (Array.isArray(raw) && raw.length >= 4) {
    const [x0, y0, x1, y1] = raw.map((v) => Number(v) || 0);
    return [
      Math.max(0, Math.min(1, x0)),
      Math.max(0, Math.min(1, y0)),
      Math.max(0, Math.min(1, x1)),
      Math.max(0, Math.min(1, y1)),
    ];
  }
  if (raw && typeof raw === 'object') {
    const obj = raw as Record<string, unknown>;
    const x0 = Number(obj.x0 ?? obj.left ?? 0);
    const y0 = Number(obj.y0 ?? obj.top ?? 0);
    const x1 = Number(obj.x1 ?? obj.right ?? 1);
    const y1 = Number(obj.y1 ?? obj.bottom ?? 1);
    return [
      Math.max(0, Math.min(1, x0)),
      Math.max(0, Math.min(1, y0)),
      Math.max(0, Math.min(1, x1)),
      Math.max(0, Math.min(1, y1)),
    ];
  }
  return [0.06, 0.12, 0.94, 0.24];
}

function normalizeDocument(raw: Record<string, unknown>): DocumentInfo {
  const filename = String(raw.filename ?? raw.name ?? raw.title ?? 'Untitled.pdf');
  const title = String(raw.title ?? filename.replace(/\.pdf$/i, ''));
  return {
    doc_id: String(raw.doc_id ?? raw.id ?? ''),
    filename,
    title,
    page_count: Number(raw.page_count ?? raw.pages ?? raw.num_pages ?? 1),
    chunk_count: Number(raw.chunk_count ?? raw.chunks ?? raw.num_chunks ?? 0),
    created_at: raw.created_at ? String(raw.created_at) : undefined,
    file_size: raw.file_size !== undefined ? Number(raw.file_size) : undefined,
    suggested_questions: Array.isArray(raw.suggested_questions)
      ? raw.suggested_questions.map(String)
      : undefined,
  };
}

export function normalizeChunk(raw: Record<string, unknown>, fallbackIndex = 0): EvidenceChunk {
  const chunkIdRaw = raw.chunk_index ?? raw.chunk_id ?? raw.id ?? raw.index ?? fallbackIndex;
  const parsedId =
    typeof chunkIdRaw === 'number'
      ? chunkIdRaw
      : Number(String(chunkIdRaw).replace(/^.*_c/i, '').replace(/\D+/g, '')) || fallbackIndex;

  return {
    id: raw.id !== undefined && raw.id !== null ? String(raw.id) : undefined,
    chunk_id: parsedId,
    page: Math.max(1, Number(raw.page ?? raw.page_num ?? raw.page_number ?? 1)),
    text: String(raw.text ?? raw.content ?? raw.snippet ?? ''),
    bbox: normalizeBBox(raw.bbox ?? raw.box ?? raw.rect),
    doc_id: raw.doc_id ? String(raw.doc_id) : undefined,
    doc_title: raw.doc_title
      ? String(raw.doc_title)
      : raw.document_title
        ? String(raw.document_title)
        : raw.title
          ? String(raw.title)
          : undefined,
    filename: raw.filename ? String(raw.filename) : undefined,
    hop_index:
      raw.hop_index !== undefined && raw.hop_index !== null
        ? Number(raw.hop_index)
        : undefined,
    bm25_rank: raw.bm25_rank !== undefined && raw.bm25_rank !== null ? Number(raw.bm25_rank) : undefined,
    dense_rank: raw.dense_rank !== undefined && raw.dense_rank !== null ? Number(raw.dense_rank) : undefined,
    rrf_score:
      raw.rrf_score !== undefined && raw.rrf_score !== null
        ? Number(raw.rrf_score)
        : raw.score !== undefined && raw.score !== null
          ? Number(raw.score)
          : undefined,
    score: raw.score !== undefined ? Number(raw.score) : undefined,
    section: raw.section ? String(raw.section) : undefined,
  };
}

export function normalizeAudit(raw: Record<string, unknown>): GroundingAudit {
  const rawSentences = Array.isArray(raw.sentences)
    ? raw.sentences
    : Array.isArray(raw.claims)
      ? raw.claims
      : Array.isArray(raw.details)
        ? raw.details
        : [];

  const sentences: GroundingSentence[] = rawSentences.map((item) => {
    const s = (item ?? {}) as Record<string, unknown>;
    const grounded = Boolean(s.grounded ?? s.supported ?? s.verified ?? s.is_grounded ?? true);
    return {
      sentence: String(s.sentence ?? s.claim ?? s.text ?? ''),
      grounded,
      supported: grounded,
      reason: s.reason ? String(s.reason) : s.explanation ? String(s.explanation) : undefined,
      cited_chunks: Array.isArray(s.cited_chunks)
        ? s.cited_chunks.map(Number)
        : Array.isArray(s.citations)
          ? s.citations.map(Number)
          : undefined,
      confidence: s.confidence !== undefined ? Number(s.confidence) : undefined,
    };
  });

  const total = Number(raw.total_sentences ?? sentences.length);
  const groundedCount = Number(
    raw.grounded_sentences ?? sentences.filter((s) => s.grounded).length,
  );
  const ungroundedCount = Number(
    raw.ungrounded_sentences ?? Math.max(0, total - groundedCount),
  );
  const ratio =
    raw.grounded_ratio !== undefined
      ? Number(raw.grounded_ratio)
      : raw.score !== undefined
        ? Number(raw.score)
        : total > 0
          ? groundedCount / total
          : 1;

  const statusRaw = String(raw.status ?? '').toLowerCase();
  const status: GroundingAudit['status'] =
    statusRaw === 'flagged' || ungroundedCount > 0
      ? ungroundedCount === total && total > 0
        ? 'flagged'
        : ungroundedCount > 0
          ? 'flagged'
          : 'verified'
      : 'verified';

  return {
    status,
    grounded_ratio: Math.max(0, Math.min(1, ratio)),
    total_sentences: total,
    grounded_sentences: groundedCount,
    ungrounded_sentences: ungroundedCount,
    sentences,
    summary: raw.summary ? String(raw.summary) : undefined,
  };
}

export function getPdfUrl(docId: string): string {
  return `/api/documents/${encodeURIComponent(docId)}/pdf`;
}

export async function fetchHealth(): Promise<SystemStatus> {
  try {
    const res = await fetch('/api/health');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = (await res.json()) as Record<string, unknown>;
    const embedder = data.embedder ? String(data.embedder) : '';
    const engineLabel = data.retrieval_engine
      ? String(data.retrieval_engine)
      : embedder && embedder.toLowerCase().includes('bge')
        ? 'Hybrid BM25 + BGE'
        : embedder
          ? `Hybrid BM25 + ${embedder}`
          : 'Hybrid BM25 + BGE';
    return {
      status: String(data.status ?? 'ok'),
      retrieval_engine: engineLabel,
      dense_model: embedder || undefined,
      llm_mode: data.llm_mode ? String(data.llm_mode) : undefined,
    };
  } catch {
    return {
      status: 'offline',
      retrieval_engine: 'Hybrid BM25 + BGE',
    };
  }
}

export async function listDocuments(): Promise<DocumentInfo[]> {
  const res = await fetch('/api/documents');
  if (!res.ok) {
    throw new Error(`Failed to fetch documents (${res.status})`);
  }
  const data = (await res.json()) as unknown;
  const arr = Array.isArray(data)
    ? data
    : Array.isArray((data as Record<string, unknown>)?.documents)
      ? ((data as Record<string, unknown>).documents as unknown[])
      : [];
  return arr.map((item) => normalizeDocument((item ?? {}) as Record<string, unknown>));
}

export async function uploadDocument(file: File): Promise<DocumentInfo> {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch('/api/documents/upload', {
    method: 'POST',
    body: formData,
  });
  if (!res.ok) {
    let msg = `Upload failed (${res.status})`;
    try {
      const err = (await res.json()) as Record<string, unknown>;
      if (err.detail) msg = String(err.detail);
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  const data = (await res.json()) as Record<string, unknown>;
  const docRaw = (data.document ?? data) as Record<string, unknown>;
  return normalizeDocument(docRaw);
}

export async function deleteDocument(docId: string): Promise<void> {
  const res = await fetch(`/api/documents/${encodeURIComponent(docId)}`, {
    method: 'DELETE',
  });
  if (!res.ok) {
    throw new Error(`Failed to delete document (${res.status})`);
  }
}

export async function fetchDocumentChunks(docId: string): Promise<EvidenceChunk[]> {
  try {
    const res = await fetch(`/api/documents/${encodeURIComponent(docId)}/chunks`);
    if (!res.ok) return [];
    const data = (await res.json()) as unknown;
    const arr = Array.isArray(data)
      ? data
      : Array.isArray((data as Record<string, unknown>)?.chunks)
        ? ((data as Record<string, unknown>).chunks as unknown[])
        : [];
    return arr.map((item, idx) => normalizeChunk((item ?? {}) as Record<string, unknown>, idx + 1));
  } catch {
    return [];
  }
}

function buildLLMConfigPayload(settings: LLMSettings): Record<string, unknown> | undefined {
  const hasAny = settings.baseUrl.trim() || settings.model.trim() || settings.apiKey.trim();
  if (!hasAny) return undefined;
  return {
    base_url: settings.baseUrl.trim() || undefined,
    model: settings.model.trim() || undefined,
    api_key: settings.apiKey.trim() || undefined,
  };
}

export function normalizeContextTelemetry(raw: Record<string, unknown>): ContextTelemetry {
  const breakdown =
    raw.breakdown && typeof raw.breakdown === 'object'
      ? (raw.breakdown as Record<string, unknown>)
      : raw.tokens && typeof raw.tokens === 'object'
        ? (raw.tokens as Record<string, unknown>)
        : {};

  const systemTokens = Math.max(
    0,
    Number(raw.system_tokens ?? breakdown.system ?? breakdown.system_tokens ?? 0),
  );
  const evidenceTokens = Math.max(
    0,
    Number(
      raw.evidence_tokens ??
        raw.context_tokens ??
        breakdown.evidence ??
        breakdown.evidence_tokens ??
        0,
    ),
  );
  const historyTokens = Math.max(
    0,
    Number(raw.history_tokens ?? breakdown.history ?? breakdown.history_tokens ?? 0),
  );
  const queryTokens = Math.max(
    0,
    Number(raw.query_tokens ?? breakdown.query ?? breakdown.query_tokens ?? 0),
  );

  const computedTotal = systemTokens + evidenceTokens + historyTokens + queryTokens;
  const totalTokens = Math.max(
    0,
    Number(raw.total_tokens ?? raw.used_tokens ?? computedTotal),
  );
  const maxTokens = Math.max(
    1,
    Number(
      raw.max_context_tokens ??
        raw.max_tokens ??
        raw.budget_tokens ??
        raw.context_window ??
        8192,
    ),
  );

  let utilizationPct: number;
  if (raw.utilization_pct !== undefined && raw.utilization_pct !== null) {
    utilizationPct = Number(raw.utilization_pct);
  } else if (raw.utilization !== undefined && raw.utilization !== null) {
    const u = Number(raw.utilization);
    utilizationPct = u <= 1 ? u * 100 : u;
  } else {
    utilizationPct = (totalTokens / maxTokens) * 100;
  }
  utilizationPct = Math.max(0, Math.min(100, Math.round(utilizationPct * 10) / 10));

  const prefixRaw =
    raw.prefix_cache_stable ??
    raw.prefix_cache_status ??
    raw.prefix_cache ??
    raw.cache_status;
  const prefixCacheStatus =
    typeof prefixRaw === 'boolean'
      ? prefixRaw
        ? 'stable'
        : 'volatile'
      : String(prefixRaw ?? 'stable');

  const rotRaw = raw.context_rot_risk ?? raw.context_rot ?? raw.rot_risk;
  let contextRotRisk = 'low';
  if (rotRaw !== undefined && rotRaw !== null) {
    contextRotRisk = String(rotRaw).toLowerCase();
  } else if (utilizationPct >= 75) {
    contextRotRisk = 'high';
  } else if (utilizationPct >= 45) {
    contextRotRisk = 'medium';
  }

  return {
    max_tokens: maxTokens,
    total_tokens: totalTokens,
    system_tokens: systemTokens,
    evidence_tokens: evidenceTokens,
    history_tokens: historyTokens,
    query_tokens: queryTokens,
    utilization_pct: utilizationPct,
    prefix_cache_status: prefixCacheStatus,
    context_rot_risk: contextRotRisk,
    evicted_chunks:
      raw.evicted_chunks !== undefined && raw.evicted_chunks !== null
        ? Number(raw.evicted_chunks)
        : undefined,
    retained_chunks:
      raw.retained_chunks !== undefined && raw.retained_chunks !== null
        ? Number(raw.retained_chunks)
        : raw.deduped_chunks_count !== undefined && raw.deduped_chunks_count !== null
          ? Number(raw.deduped_chunks_count)
          : undefined,
    history_turns:
      raw.history_turns !== undefined && raw.history_turns !== null
        ? Number(raw.history_turns)
        : undefined,
    notes: raw.notes ? String(raw.notes) : undefined,
  };
}

export function normalizeResearchPlan(raw: Record<string, unknown>): ResearchPlanEvent {
  const rawSubs = Array.isArray(raw.sub_queries)
    ? raw.sub_queries
    : Array.isArray(raw.steps)
      ? raw.steps
      : Array.isArray(raw.queries)
        ? raw.queries
        : [];
  const subQueries = rawSubs
    .map((item) => {
      if (typeof item === 'string') return item;
      if (item && typeof item === 'object') {
        const obj = item as Record<string, unknown>;
        return String(obj.sub_query ?? obj.query ?? obj.text ?? '');
      }
      return '';
    })
    .filter(Boolean);

  return {
    query: String(raw.query ?? raw.original_query ?? ''),
    sub_queries: subQueries,
    scope: raw.scope ? String(raw.scope) : undefined,
    doc_count:
      raw.doc_count !== undefined && raw.doc_count !== null
        ? Number(raw.doc_count)
        : Array.isArray(raw.doc_ids)
          ? raw.doc_ids.length
          : undefined,
    strategy: raw.strategy ? String(raw.strategy) : undefined,
  };
}

export function normalizeResearchHop(
  raw: Record<string, unknown>,
  fallbackIndex = 1,
): ResearchHopEvent {
  const rawIdx = raw.hop_index ?? raw.hop ?? raw.step ?? raw.index;
  const hopIndex =
    rawIdx !== undefined && rawIdx !== null ? Math.max(1, Number(rawIdx)) : fallbackIndex;
  const statusRaw = String(raw.status ?? 'completed').toLowerCase();
  const status: ResearchHopEvent['status'] =
    statusRaw === 'running' || statusRaw === 'in_progress' || statusRaw === 'started'
      ? 'running'
      : statusRaw === 'failed' || statusRaw === 'error'
        ? 'failed'
        : 'completed';

  const hits = Number(
    raw.hits_count ??
      raw.hits ??
      raw.hit_count ??
      raw.chunk_count ??
      (Array.isArray(raw.chunks) ? raw.chunks.length : 0),
  );

  return {
    hop_index: hopIndex,
    sub_query: String(raw.sub_query ?? raw.query ?? raw.question ?? ''),
    status,
    hits: Number.isFinite(hits) ? hits : 0,
    latency_ms:
      raw.latency_ms !== undefined && raw.latency_ms !== null
        ? Math.round(Number(raw.latency_ms))
        : raw.elapsed_ms !== undefined && raw.elapsed_ms !== null
          ? Math.round(Number(raw.elapsed_ms))
          : undefined,
    doc_ids: Array.isArray(raw.doc_ids) ? raw.doc_ids.map(String) : undefined,
    top_score:
      raw.top_score !== undefined && raw.top_score !== null ? Number(raw.top_score) : undefined,
  };
}

export interface StreamChatCallbacks {
  onEvidence?: (chunks: EvidenceChunk[]) => void;
  onContextTelemetry?: (telemetry: ContextTelemetry) => void;
  onToken?: (delta: string) => void;
  onAudit?: (audit: GroundingAudit) => void;
  onError?: (message: string) => void;
  onDone?: () => void;
}

export interface StreamDeepResearchCallbacks extends StreamChatCallbacks {
  onPlan?: (plan: ResearchPlanEvent) => void;
  onHop?: (hop: ResearchHopEvent) => void;
}

async function consumeSseStream(
  body: ReadableStream<Uint8Array>,
  onEvent: (eventType: string, dataStr: string) => void,
): Promise<void> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let eventName = 'message';
  let dataLines: string[] = [];

  const processLines = (lines: string[]) => {
    for (const line of lines) {
      if (line === '') {
        if (dataLines.length > 0) {
          onEvent(eventName, dataLines.join('\n'));
          dataLines = [];
        }
        eventName = 'message';
        continue;
      }
      if (line.startsWith(':')) {
        continue;
      }
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim() || 'message';
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) {
      buffer += decoder.decode();
      if (buffer.length > 0) {
        processLines(buffer.split(/\r?\n/));
      }
      if (dataLines.length > 0) {
        onEvent(eventName, dataLines.join('\n'));
        dataLines = [];
      }
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split(/\r?\n/);
    buffer = lines.pop() ?? '';
    processLines(lines);
  }
}

export async function streamChat(
  params: {
    docId: string;
    question: string;
    history: Array<{ role: 'user' | 'assistant'; content: string }>;
    settings: LLMSettings;
    signal?: AbortSignal;
  },
  callbacks: StreamChatCallbacks,
): Promise<void> {
  const llmConfig = buildLLMConfigPayload(params.settings);
  const body: Record<string, unknown> = {
    doc_id: params.docId,
    query: params.question,
    history: params.history.slice(-8),
    top_k: params.settings.topK,
  };
  if (llmConfig) {
    if (llmConfig.base_url) body.base_url = llmConfig.base_url;
    if (llmConfig.model) body.model = llmConfig.model;
    if (llmConfig.api_key) body.api_key = llmConfig.api_key;
  }

  const res = await fetch('/api/chat/stream', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream, application/json',
    },
    body: JSON.stringify(body),
    signal: params.signal,
  });

  if (!res.ok) {
    let detail = `Chat request failed (${res.status})`;
    try {
      const errJson = (await res.json()) as Record<string, unknown>;
      if (errJson.detail) detail = String(errJson.detail);
    } catch {
      // ignore
    }
    throw new Error(detail);
  }

  const contentType = res.headers.get('content-type') || '';

  // Non-streaming JSON fallback
  if (contentType.includes('application/json') || !res.body) {
    const data = (await res.json()) as Record<string, unknown>;
    const rawEvidence = (data.evidence ?? data.chunks ?? data.sources) as unknown[];
    if (Array.isArray(rawEvidence)) {
      callbacks.onEvidence?.(
        rawEvidence.map((c, idx) => normalizeChunk((c ?? {}) as Record<string, unknown>, idx + 1)),
      );
    }
    if (data.context_telemetry && typeof data.context_telemetry === 'object') {
      callbacks.onContextTelemetry?.(
        normalizeContextTelemetry(data.context_telemetry as Record<string, unknown>),
      );
    }
    const answer = String(data.answer ?? data.content ?? data.response ?? '');
    if (answer) callbacks.onToken?.(answer);
    const rawAudit = (data.audit ?? data.grounding ?? data.verification) as
      | Record<string, unknown>
      | undefined;
    if (rawAudit && typeof rawAudit === 'object') {
      callbacks.onAudit?.(normalizeAudit(rawAudit));
    }
    callbacks.onDone?.();
    return;
  }

  let doneDispatched = false;
  const dispatchDone = () => {
    if (doneDispatched) return;
    doneDispatched = true;
    callbacks.onDone?.();
  };

  const processEvent = (eventType: string, dataStr: string) => {
    const trimmed = dataStr.trim();
    if (!trimmed || trimmed === '[DONE]') return;

    let payload: unknown;
    try {
      payload = JSON.parse(trimmed);
    } catch {
      callbacks.onToken?.(trimmed);
      return;
    }

    if (typeof payload === 'string') {
      callbacks.onToken?.(payload);
      return;
    }

    const obj = (payload ?? {}) as Record<string, unknown>;
    const kind = String(obj.type ?? obj.event ?? eventType).toLowerCase();

    if (kind === 'error') {
      const errMsg = String(obj.error ?? obj.message ?? 'Streaming error');
      if (callbacks.onError) {
        doneDispatched = true;
        callbacks.onError(errMsg);
        return;
      }
      throw new Error(errMsg);
    }

    if (kind === 'context_telemetry' || kind === 'telemetry' || kind === 'context_budget') {
      const telemetryObj = (obj.context_telemetry ?? obj.telemetry ?? obj) as Record<string, unknown>;
      callbacks.onContextTelemetry?.(normalizeContextTelemetry(telemetryObj));
      return;
    }

    if (kind === 'evidence' || kind === 'retrieval' || kind === 'chunks' || kind === 'sources') {
      const list = Array.isArray(obj.chunks)
        ? obj.chunks
        : Array.isArray(obj.evidence)
          ? obj.evidence
          : Array.isArray(obj.sources)
            ? obj.sources
            : Array.isArray(payload)
              ? payload
              : [];
      callbacks.onEvidence?.(
        list.map((c, idx) => normalizeChunk((c ?? {}) as Record<string, unknown>, idx + 1)),
      );
      return;
    }

    if (kind === 'audit' || kind === 'grounding' || kind === 'verification') {
      const auditObj = (obj.audit ?? obj.grounding ?? obj) as Record<string, unknown>;
      callbacks.onAudit?.(normalizeAudit(auditObj));
      return;
    }

    if (kind === 'token' || kind === 'delta' || kind === 'chunk' || kind === 'content' || kind === 'message') {
      const delta = obj.delta ?? obj.token ?? obj.content ?? obj.text;
      if (typeof delta === 'string' && delta.length > 0) {
        callbacks.onToken?.(delta);
      }
      if (Array.isArray(obj.evidence ?? obj.chunks)) {
        const list = (obj.evidence ?? obj.chunks) as unknown[];
        callbacks.onEvidence?.(
          list.map((c, idx) => normalizeChunk((c ?? {}) as Record<string, unknown>, idx + 1)),
        );
      }
      if (obj.context_telemetry && typeof obj.context_telemetry === 'object') {
        callbacks.onContextTelemetry?.(
          normalizeContextTelemetry(obj.context_telemetry as Record<string, unknown>),
        );
      }
      if (obj.audit && typeof obj.audit === 'object') {
        callbacks.onAudit?.(normalizeAudit(obj.audit as Record<string, unknown>));
      }
      return;
    }

    if (kind === 'done' || kind === 'complete') {
      if (Array.isArray(obj.evidence ?? obj.chunks)) {
        const list = (obj.evidence ?? obj.chunks) as unknown[];
        callbacks.onEvidence?.(
          list.map((c, idx) => normalizeChunk((c ?? {}) as Record<string, unknown>, idx + 1)),
        );
      }
      if (obj.context_telemetry && typeof obj.context_telemetry === 'object') {
        callbacks.onContextTelemetry?.(
          normalizeContextTelemetry(obj.context_telemetry as Record<string, unknown>),
        );
      }
      const auditObj = (obj.audit ?? obj.verification ?? obj.grounding) as
        | Record<string, unknown>
        | undefined;
      if (auditObj && typeof auditObj === 'object') {
        callbacks.onAudit?.(normalizeAudit(auditObj));
      }
      dispatchDone();
    }
  };

  await consumeSseStream(res.body, processEvent);
  dispatchDone();
}

export async function streamDeepResearch(
  params: {
    docId?: string | null;
    docIds?: string[];
    scope: SearchScope;
    question: string;
    history: Array<{ role: 'user' | 'assistant'; content: string }>;
    settings: LLMSettings;
    maxSubqueries?: number;
    signal?: AbortSignal;
  },
  callbacks: StreamDeepResearchCallbacks,
): Promise<void> {
  const llmConfig = buildLLMConfigPayload(params.settings);
  const topKPerHop = Math.max(1, Math.min(12, Math.round(params.settings.topK || 4)));

  const body: Record<string, unknown> = {
    query: params.question,
    scope: params.scope,
    doc_id: params.scope === 'current' ? params.docId ?? undefined : undefined,
    max_subqueries: params.maxSubqueries ?? 3,
    top_k_per_hop: topKPerHop,
  };
  if (llmConfig) {
    if (llmConfig.base_url) body.llm_base_url = llmConfig.base_url;
    if (llmConfig.model) body.llm_model = llmConfig.model;
    if (llmConfig.api_key) body.llm_api_key = llmConfig.api_key;
  }

  const res = await fetch('/api/research/stream', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream, application/json',
    },
    body: JSON.stringify(body),
    signal: params.signal,
  });

  if (!res.ok) {
    let detail = `Deep Research request failed (${res.status})`;
    try {
      const errJson = (await res.json()) as Record<string, unknown>;
      if (errJson.detail) detail = String(errJson.detail);
    } catch {
      // ignore
    }
    throw new Error(detail);
  }

  const contentType = res.headers.get('content-type') || '';

  // Non-streaming JSON fallback
  if (contentType.includes('application/json') || !res.body) {
    const data = (await res.json()) as Record<string, unknown>;
    if (data.plan && typeof data.plan === 'object') {
      callbacks.onPlan?.(normalizeResearchPlan(data.plan as Record<string, unknown>));
    }
    if (Array.isArray(data.hops)) {
      data.hops.forEach((h, idx) => {
        callbacks.onHop?.(normalizeResearchHop((h ?? {}) as Record<string, unknown>, idx + 1));
      });
    }
    const rawEvidence = (data.evidence ?? data.chunks ?? data.sources) as unknown[];
    if (Array.isArray(rawEvidence)) {
      callbacks.onEvidence?.(
        rawEvidence.map((c, idx) => normalizeChunk((c ?? {}) as Record<string, unknown>, idx + 1)),
      );
    }
    if (data.context_telemetry && typeof data.context_telemetry === 'object') {
      callbacks.onContextTelemetry?.(
        normalizeContextTelemetry(data.context_telemetry as Record<string, unknown>),
      );
    }
    const answer = String(data.answer ?? data.content ?? data.response ?? '');
    if (answer) callbacks.onToken?.(answer);
    const rawAudit = (data.audit ?? data.grounding ?? data.verification) as
      | Record<string, unknown>
      | undefined;
    if (rawAudit && typeof rawAudit === 'object') {
      callbacks.onAudit?.(normalizeAudit(rawAudit));
    }
    callbacks.onDone?.();
    return;
  }

  let hopCounter = 0;
  let doneDispatched = false;
  const dispatchDone = () => {
    if (doneDispatched) return;
    doneDispatched = true;
    callbacks.onDone?.();
  };

  const processEvent = (eventType: string, dataStr: string) => {
    const trimmed = dataStr.trim();
    if (!trimmed || trimmed === '[DONE]') return;

    let payload: unknown;
    try {
      payload = JSON.parse(trimmed);
    } catch {
      callbacks.onToken?.(trimmed);
      return;
    }

    if (typeof payload === 'string') {
      callbacks.onToken?.(payload);
      return;
    }

    const obj = (payload ?? {}) as Record<string, unknown>;
    const kind = String(obj.type ?? obj.event ?? eventType).toLowerCase();

    if (kind === 'error') {
      const errMsg = String(obj.error ?? obj.message ?? 'Deep Research streaming error');
      if (callbacks.onError) {
        doneDispatched = true;
        callbacks.onError(errMsg);
        return;
      }
      throw new Error(errMsg);
    }

    if (kind === 'plan' || kind === 'research_plan') {
      const planObj = (obj.plan ?? obj) as Record<string, unknown>;
      callbacks.onPlan?.(normalizeResearchPlan(planObj));
      return;
    }

    if (kind === 'hop' || kind === 'research_hop' || kind === 'step') {
      hopCounter += 1;
      const hopObj = (obj.hop ?? obj) as Record<string, unknown>;
      callbacks.onHop?.(normalizeResearchHop(hopObj, hopCounter));
      return;
    }

    if (kind === 'context_telemetry' || kind === 'telemetry' || kind === 'context_budget') {
      const telemetryObj = (obj.context_telemetry ?? obj.telemetry ?? obj) as Record<string, unknown>;
      callbacks.onContextTelemetry?.(normalizeContextTelemetry(telemetryObj));
      return;
    }

    if (kind === 'evidence' || kind === 'retrieval' || kind === 'chunks' || kind === 'sources') {
      const list = Array.isArray(obj.chunks)
        ? obj.chunks
        : Array.isArray(obj.evidence)
          ? obj.evidence
          : Array.isArray(obj.sources)
            ? obj.sources
            : Array.isArray(payload)
              ? payload
              : [];
      callbacks.onEvidence?.(
        list.map((c, idx) => normalizeChunk((c ?? {}) as Record<string, unknown>, idx + 1)),
      );
      return;
    }

    if (kind === 'audit' || kind === 'grounding' || kind === 'verification') {
      const auditObj = (obj.audit ?? obj.grounding ?? obj) as Record<string, unknown>;
      callbacks.onAudit?.(normalizeAudit(auditObj));
      return;
    }

    if (kind === 'token' || kind === 'delta' || kind === 'chunk' || kind === 'content' || kind === 'message') {
      const delta = obj.delta ?? obj.token ?? obj.content ?? obj.text;
      if (typeof delta === 'string' && delta.length > 0) {
        callbacks.onToken?.(delta);
      }
      return;
    }

    if (kind === 'done' || kind === 'complete') {
      if (Array.isArray(obj.evidence ?? obj.chunks)) {
        const list = (obj.evidence ?? obj.chunks) as unknown[];
        callbacks.onEvidence?.(
          list.map((c, idx) => normalizeChunk((c ?? {}) as Record<string, unknown>, idx + 1)),
        );
      }
      if (obj.context_telemetry && typeof obj.context_telemetry === 'object') {
        callbacks.onContextTelemetry?.(
          normalizeContextTelemetry(obj.context_telemetry as Record<string, unknown>),
        );
      }
      const auditObj = (obj.audit ?? obj.verification ?? obj.grounding) as
        | Record<string, unknown>
        | undefined;
      if (auditObj && typeof auditObj === 'object') {
        callbacks.onAudit?.(normalizeAudit(auditObj));
      }
      dispatchDone();
    }
  };

  await consumeSseStream(res.body, processEvent);
  dispatchDone();
}

export const FALLBACK_MCP_CONFIG: McpConfigResponse = {
  server_name: 'citelens',
  transport: 'stdio',
  command: 'python',
  args: ['-m', 'citelens.mcp_server'],
  config: {
    mcpServers: {
      citelens: {
        command: 'python',
        args: ['-m', 'citelens.mcp_server'],
      },
    },
  },
  tools: [
    {
      name: 'list_papers',
      description: 'List all indexed PDF papers in the local CiteLens SQLite library.',
    },
    {
      name: 'search_papers',
      description:
        'Run hybrid BM25 + dense RRF search across one or all indexed PDFs with exact page & bbox citations.',
    },
    {
      name: 'verify_claim',
      description:
        'Retrieve top evidence for a claim from a paper and run numeric, polarity, and citation verification.',
    },
  ],
};

export async function fetchMcpConfig(): Promise<McpConfigResponse> {
  try {
    const res = await fetch('/api/mcp/config');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = (await res.json()) as Record<string, unknown>;
    const configObj =
      data.config && typeof data.config === 'object'
        ? (data.config as Record<string, unknown>)
        : data.mcpServers && typeof data.mcpServers === 'object'
          ? { mcpServers: data.mcpServers }
          : FALLBACK_MCP_CONFIG.config;

    const rawTools = Array.isArray(data.tools) ? data.tools : FALLBACK_MCP_CONFIG.tools ?? [];
    const tools = rawTools.map((t) => {
      if (typeof t === 'string') return { name: t };
      const o = (t ?? {}) as Record<string, unknown>;
      return {
        name: String(o.name ?? ''),
        description: o.description ? String(o.description) : undefined,
      };
    }).filter((t) => t.name);

    return {
      server_name: data.server_name ? String(data.server_name) : 'citelens',
      transport: data.transport ? String(data.transport) : 'stdio',
      command: data.command ? String(data.command) : undefined,
      args: Array.isArray(data.args) ? data.args.map(String) : undefined,
      config: configObj,
      tools,
    };
  } catch {
    return FALLBACK_MCP_CONFIG;
  }
}

export async function generateStudioArtifact(
  docId: string,
  mode: StudioMode,
  _settings: LLMSettings,
): Promise<StudioSummaryResult | StudioFlashcard[] | StudioOutlineResult> {
  const body: Record<string, unknown> = {
    doc_id: docId,
    mode,
  };

  const res = await fetch('/api/studio/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });

  if (!res.ok) {
    let detail = `Studio generation failed (${res.status})`;
    try {
      const err = (await res.json()) as Record<string, unknown>;
      if (err.detail) detail = String(err.detail);
    } catch {
      // ignore
    }
    throw new Error(detail);
  }

  const data = (await res.json()) as Record<string, unknown>;

  if (mode === 'summary') {
    const rawItems = Array.isArray(data.items)
      ? data.items
      : Array.isArray(data.key_takeaways)
        ? data.key_takeaways
        : Array.isArray(data.bullets)
          ? data.bullets
          : [];
    return {
      title: data.title ? String(data.title) : 'Executive Summary',
      overview: String(data.overview ?? data.executive_summary ?? data.summary ?? ''),
      key_takeaways: rawItems.map((item, idx) => {
        const o = (item ?? {}) as Record<string, unknown>;
        const heading = o.heading ? `${String(o.heading)} — ` : '';
        return {
          text: `${heading}${String(o.text ?? o.point ?? o.summary ?? '')}`,
          page: Math.max(1, Number(o.page ?? 1)),
          chunk_id: Number(o.chunk_index ?? o.chunk_id ?? idx + 1) || idx + 1,
          bbox: o.bbox ? normalizeBBox(o.bbox) : undefined,
        };
      }),
    };
  }

  if (mode === 'flashcards') {
    const rawCards = Array.isArray(data.items)
      ? data.items
      : Array.isArray(data.cards)
        ? data.cards
        : Array.isArray(data.flashcards)
          ? data.flashcards
          : [];
    return rawCards.map((item, idx) => {
      const o = (item ?? {}) as Record<string, unknown>;
      return {
        id: String(o.id ?? `card-${idx + 1}`),
        front: String(o.front ?? o.question ?? o.term ?? ''),
        back: String(o.back ?? o.answer ?? o.definition ?? ''),
        tag: o.tag ? String(o.tag) : o.topic ? String(o.topic) : `Page ${Number(o.page ?? 1)}`,
        page: Math.max(1, Number(o.page ?? 1)),
        chunk_id: Number(o.chunk_index ?? o.chunk_id ?? idx + 1) || idx + 1,
        bbox: o.bbox ? normalizeBBox(o.bbox) : undefined,
      };
    });
  }

  // outline
  if (Array.isArray(data.sections)) {
    return {
      title: data.title ? String(data.title) : 'Structured Outline',
      sections: (data.sections as unknown[]).map((sec) => {
        const s = (sec ?? {}) as Record<string, unknown>;
        const rawBullets = Array.isArray(s.bullets) ? s.bullets : [];
        return {
          heading: String(s.heading ?? s.title ?? 'Section'),
          page: Math.max(1, Number(s.page ?? 1)),
          chunk_id: s.chunk_index !== undefined ? Number(s.chunk_index) : undefined,
          bbox: s.bbox ? normalizeBBox(s.bbox) : undefined,
          bullets: rawBullets.map((b, bIdx) => {
            const bo = (b ?? {}) as Record<string, unknown>;
            return {
              text: String(bo.text ?? bo.point ?? ''),
              page: Math.max(1, Number(bo.page ?? s.page ?? 1)),
              chunk_id: Number(bo.chunk_index ?? bo.chunk_id ?? bIdx + 1) || bIdx + 1,
              bbox: bo.bbox ? normalizeBBox(bo.bbox) : undefined,
            };
          }),
        };
      }),
    };
  }

  const rawItems = Array.isArray(data.items) ? data.items : [];
  return {
    title: data.title ? String(data.title) : 'Structured Outline',
    sections: rawItems.map((item, idx) => {
      const o = (item ?? {}) as Record<string, unknown>;
      const page = Math.max(1, Number(o.page ?? 1));
      const chunkIdx = Number(o.chunk_index ?? o.chunk_id ?? idx + 1) || idx + 1;
      const bbox = o.bbox ? normalizeBBox(o.bbox) : undefined;
      return {
        heading: String(o.section ?? o.heading ?? `Section ${idx + 1}`),
        page,
        chunk_id: chunkIdx,
        bbox,
        bullets: [
          {
            text: String(o.summary ?? o.text ?? ''),
            page,
            chunk_id: chunkIdx,
            bbox,
          },
        ],
      };
    }),
  };
}

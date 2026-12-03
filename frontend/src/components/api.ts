import type {
  DocumentInfo,
  EvidenceChunk,
  GroundingAudit,
  GroundingSentence,
  LLMSettings,
  NormalizedBBox,
  StudioFlashcard,
  StudioMode,
  StudioOutlineResult,
  StudioSummaryResult,
  SystemStatus,
} from './types';

const STORAGE_KEY = 'citelens.llm_settings.v1';

export const DEFAULT_LLM_SETTINGS: LLMSettings = {
  baseUrl: '',
  model: '',
  apiKey: '',
  topK: 6,
};

export function loadLLMSettings(): LLMSettings {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_LLM_SETTINGS };
    const parsed = JSON.parse(raw) as Partial<LLMSettings>;
    return {
      baseUrl: typeof parsed.baseUrl === 'string' ? parsed.baseUrl : '',
      model: typeof parsed.model === 'string' ? parsed.model : '',
      apiKey: typeof parsed.apiKey === 'string' ? parsed.apiKey : '',
      topK: typeof parsed.topK === 'number' && parsed.topK >= 2 && parsed.topK <= 15 ? parsed.topK : 6,
    };
  } catch {
    return { ...DEFAULT_LLM_SETTINGS };
  }
}

export function saveLLMSettings(settings: LLMSettings): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
  } catch {
    // ignore storage quota errors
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
    chunk_id: parsedId,
    page: Math.max(1, Number(raw.page ?? raw.page_num ?? raw.page_number ?? 1)),
    text: String(raw.text ?? raw.content ?? raw.snippet ?? ''),
    bbox: normalizeBBox(raw.bbox ?? raw.box ?? raw.rect),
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

export interface StreamChatCallbacks {
  onEvidence?: (chunks: EvidenceChunk[]) => void;
  onToken?: (delta: string) => void;
  onAudit?: (audit: GroundingAudit) => void;
  onDone?: () => void;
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

  // SSE streaming parser
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let currentEvent = 'message';

  const processEvent = (eventType: string, dataStr: string) => {
    const trimmed = dataStr.trim();
    if (!trimmed || trimmed === '[DONE]') return;

    let payload: unknown;
    try {
      payload = JSON.parse(trimmed);
    } catch {
      // Raw text token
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
      throw new Error(String(obj.error ?? obj.message ?? 'Streaming error'));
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
      const auditObj = (obj.audit ?? obj.verification ?? obj.grounding) as
        | Record<string, unknown>
        | undefined;
      if (auditObj && typeof auditObj === 'object') {
        callbacks.onAudit?.(normalizeAudit(auditObj));
      }
      callbacks.onDone?.();
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const lines = buffer.split(/\r?\n/);
    buffer = lines.pop() ?? '';

    let dataLines: string[] = [];
    for (const line of lines) {
      if (line === '') {
        if (dataLines.length > 0) {
          processEvent(currentEvent, dataLines.join('\n'));
          dataLines = [];
          currentEvent = 'message';
        }
        continue;
      }
      if (line.startsWith('event:')) {
        currentEvent = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (dataLines.length > 0) {
      processEvent(currentEvent, dataLines.join('\n'));
    }
  }

  callbacks.onDone?.();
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

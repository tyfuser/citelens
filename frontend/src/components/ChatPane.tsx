import React, { useEffect, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  Send,
  Square,
  Sparkles,
  ShieldCheck,
  ShieldAlert,
  ChevronDown,
  ChevronRight,
  BookOpen,
  RotateCcw,
  AlertCircle,
  MapPin,
  Loader2,
  Copy,
  Check,
  Compass,
  Zap,
  FileText,
  Library,
  CheckCircle2,
  Clock,
  ArrowUpRight,
} from 'lucide-react';
import { ContextMeter } from './ContextMeter';
import type {
  ChatMessage,
  ChatMode,
  DocumentInfo,
  EvidenceChunk,
  GroundingAudit,
  ResearchHopEvent,
  ResearchPlanEvent,
  SearchScope,
} from './types';

interface ChatPaneProps {
  document: DocumentInfo | null;
  documents: DocumentInfo[];
  messages: ChatMessage[];
  isStreaming: boolean;
  chatMode: ChatMode;
  searchScope: SearchScope;
  onChangeChatMode: (mode: ChatMode) => void;
  onChangeSearchScope: (scope: SearchScope) => void;
  onSendMessage: (question: string) => void;
  onStopStreaming: () => void;
  onClearChat: () => void;
  onSelectCitation: (
    page: number,
    chunkId?: number,
    messageEvidence?: EvidenceChunk[],
    rawChunkId?: string,
  ) => void;
  onSelectEvidenceChunk: (chunk: EvidenceChunk) => void;
}

/**
 * Converts inline citations like [p.2 · #4], [p.2 · #abc123_c5], [p. 2, #4], [p.2 #4], or [p.2]
 * into synthetic markdown links so react-markdown renders them cleanly inside any block.
 */
function preprocessCitations(markdown: string): string {
  // Match [p.2 · #4], [p.2 · #abc123_c5], [p.2, #4], [p. 2 - #4], or [p.2]
  return markdown.replace(
    /\[\s*p\.?\s*(\d+)\s*(?:[·•,;\-/|]\s*#?\s*([A-Za-z0-9_-]+)|\s+#([A-Za-z0-9_-]+))?\s*\]/gi,
    (_match, pageStr: string, chunkA?: string, chunkB?: string) => {
      const page = Number(pageStr);
      const rawChunk = chunkA ?? chunkB;
      if (rawChunk) {
        return `[p.${page} · #${rawChunk}](#citelens-cite-${page}-${encodeURIComponent(rawChunk)})`;
      }
      return `[p.${page}](#citelens-cite-${page}-0)`;
    },
  );
}

const GroundingAuditBar: React.FC<{ audit: GroundingAudit }> = ({ audit }) => {
  const [expanded, setExpanded] = useState(false);
  const pct = Math.round(audit.grounded_ratio * 100);
  const isVerified = audit.status === 'verified' && audit.ungrounded_sentences === 0;

  return (
    <div className="mt-2.5 overflow-hidden rounded-lg border border-stone-200 bg-stone-50/80 dark:border-zinc-800/90 dark:bg-zinc-950/65">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        className="flex w-full items-center justify-between px-2.5 py-1.5 text-left transition hover:bg-stone-100/80 dark:hover:bg-zinc-900/70"
      >
        <div className="flex items-center gap-1.5">
          {isVerified ? (
            <ShieldCheck className="h-3.5 w-3.5 text-emerald-500" />
          ) : (
            <ShieldAlert className="h-3.5 w-3.5 text-amber-500" />
          )}
          <span
            className={`text-[11px] font-semibold ${
              isVerified
                ? 'text-emerald-700 dark:text-emerald-400'
                : 'text-amber-700 dark:text-amber-400'
            }`}
          >
            {isVerified
              ? `Verified · ${pct}% grounded`
              : `Flagged · ${audit.ungrounded_sentences} ungrounded`}
          </span>
          {audit.total_sentences > 0 && (
            <span className="font-mono text-[10px] text-stone-400 dark:text-zinc-500">
              ({audit.grounded_sentences}/{audit.total_sentences} claims)
            </span>
          )}
        </div>
        <span className="flex items-center gap-1 text-[10px] text-stone-400 dark:text-zinc-500">
          <span>Audit</span>
          {expanded ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
        </span>
      </button>

      {expanded && (
        <div className="space-y-1.5 border-t border-stone-200 px-2.5 py-2 dark:border-zinc-800/80">
          {audit.sentences.length === 0 ? (
            <p className="text-[11px] text-stone-500 dark:text-zinc-400">
              {audit.summary || 'All claims verified against retrieved source chunks.'}
            </p>
          ) : (
            audit.sentences.map((item, idx) => (
              <div
                key={idx}
                className="flex items-start gap-2 rounded-md bg-white/80 px-2 py-1.5 text-[11px] dark:bg-zinc-900/70"
              >
                <span
                  className={`mt-0.5 h-1.5 w-1.5 shrink-0 rounded-full ${
                    item.grounded ? 'bg-emerald-500' : 'bg-amber-500'
                  }`}
                />
                <div className="min-w-0 flex-1">
                  <p className="leading-snug text-stone-700 dark:text-zinc-200">
                    {item.sentence}
                  </p>
                  {item.reason && (
                    <p className="mt-0.5 text-[10px] text-stone-500 dark:text-zinc-400">
                      {item.reason}
                    </p>
                  )}
                </div>
              </div>
            ))
          )}
        </div>
      )}
    </div>
  );
};

const ResearchTracePanel: React.FC<{
  plan?: ResearchPlanEvent;
  hops?: ResearchHopEvent[];
  scope?: SearchScope;
  isStreaming?: boolean;
}> = ({ plan, hops = [], scope, isStreaming }) => {
  const [userExpanded, setUserExpanded] = useState<boolean | null>(null);
  const expanded = userExpanded !== null ? userExpanded : Boolean(isStreaming);

  const completedHops = hops.filter((h) => h.status === 'completed').length;
  const totalHops = Math.max(hops.length, plan?.sub_queries.length ?? 0);
  const totalHits = hops.reduce((sum, h) => sum + (h.hits || 0), 0);
  const totalLatency = hops.reduce((sum, h) => sum + (h.latency_ms || 0), 0);
  const allDone = !isStreaming || (totalHops > 0 && completedHops >= totalHops);

  return (
    <div className="mb-2.5 overflow-hidden rounded-lg border border-amber-500/25 bg-amber-500/[0.04] dark:border-amber-500/20 dark:bg-amber-500/[0.05]">
      <button
        type="button"
        onClick={() => setUserExpanded(!expanded)}
        className="flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left transition hover:bg-amber-500/[0.08]"
      >
        <div className="flex min-w-0 items-center gap-1.5">
          {allDone ? (
            <Compass className="h-3.5 w-3.5 shrink-0 text-amber-500" />
          ) : (
            <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-amber-500" />
          )}
          <span className="truncate text-[11px] font-semibold text-stone-800 dark:text-zinc-200">
            Agentic Research Trace
          </span>
          {scope === 'all' && (
            <span className="rounded bg-amber-500/15 px-1.5 py-0.2 text-[9.5px] font-medium text-amber-700 dark:text-amber-300">
              All Library
            </span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-2 font-mono text-[10px] text-stone-500 dark:text-zinc-400">
          {totalHops > 0 && (
            <span>
              {completedHops}/{totalHops} hops
            </span>
          )}
          {totalHits > 0 && <span>· {totalHits} hits</span>}
          {totalLatency > 0 && <span>· {totalLatency}ms</span>}
          {expanded ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
        </div>
      </button>

      {expanded && (
        <div className="space-y-1.5 border-t border-amber-500/15 px-2.5 py-2">
          {hops.length === 0 ? (
            isStreaming ? (
              <div className="flex items-center gap-2 py-0.5 text-[11px] text-stone-500 dark:text-zinc-400">
                <Loader2 className="h-3 w-3 animate-spin text-amber-500" />
                <span>Decomposing research query into multi-hop sub-queries…</span>
              </div>
            ) : (
              <div className="py-0.5 text-[11px] text-stone-500 dark:text-zinc-400">
                Research stopped before retrieval hops completed.
              </div>
            )
          ) : (
            hops.map((hop) => (
              <div
                key={`hop-${hop.hop_index}`}
                className="flex items-start justify-between gap-2 rounded-md border border-stone-200/80 bg-white/85 px-2 py-1.5 dark:border-zinc-800/80 dark:bg-zinc-900/75"
              >
                <div className="flex min-w-0 items-start gap-2">
                  <div className="mt-0.5 shrink-0">
                    {hop.status === 'completed' ? (
                      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" />
                    ) : hop.status === 'failed' ? (
                      <AlertCircle className="h-3.5 w-3.5 text-rose-500" />
                    ) : (
                      <Loader2 className="h-3.5 w-3.5 animate-spin text-amber-500" />
                    )}
                  </div>
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span className="rounded bg-stone-100 px-1 py-0.2 font-mono text-[9.5px] font-semibold text-stone-600 dark:bg-zinc-800 dark:text-zinc-300">
                        Hop {hop.hop_index}
                      </span>
                      <span className="text-[11px] leading-snug text-stone-700 dark:text-zinc-200">
                        {hop.sub_query}
                      </span>
                    </div>
                  </div>
                </div>

                {hop.status === 'completed' && (
                  <div className="flex shrink-0 items-center gap-1.5 font-mono text-[9.5px] text-stone-500 dark:text-zinc-400">
                    <span className="rounded bg-emerald-500/10 px-1.5 py-0.5 text-emerald-700 dark:text-emerald-300">
                      {hop.hits} {hop.hits === 1 ? 'hit' : 'hits'}
                    </span>
                    {hop.latency_ms !== undefined && (
                      <span className="inline-flex items-center gap-0.5 text-stone-400 dark:text-zinc-500">
                        <Clock className="h-2.5 w-2.5" />
                        {hop.latency_ms}ms
                      </span>
                    )}
                  </div>
                )}
              </div>
            ))
          )}
        </div>
      )}
    </div>
  );
};

const EvidenceAccordion: React.FC<{
  evidence: EvidenceChunk[];
  activeDocId?: string | null;
  documents: DocumentInfo[];
  onSelectChunk: (chunk: EvidenceChunk) => void;
}> = ({ evidence, activeDocId, documents, onSelectChunk }) => {
  const [expanded, setExpanded] = useState(false);

  if (!evidence.length) return null;

  const docTitleById = new Map(documents.map((d) => [d.doc_id, d.title]));

  return (
    <div className="mt-2 overflow-hidden rounded-lg border border-stone-200 bg-stone-50/70 dark:border-zinc-800/90 dark:bg-zinc-950/55">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        className="flex w-full items-center justify-between px-2.5 py-1.5 text-left transition hover:bg-stone-100/80 dark:hover:bg-zinc-900/70"
      >
        <div className="flex items-center gap-1.5">
          <BookOpen className="h-3.5 w-3.5 text-amber-500" />
          <span className="text-[11px] font-medium text-stone-700 dark:text-zinc-300">
            Retrieved Evidence
          </span>
          <span className="rounded bg-stone-200/80 px-1.5 py-0.2 font-mono text-[10px] text-stone-600 dark:bg-zinc-800 dark:text-zinc-400">
            {evidence.length} chunks
          </span>
        </div>
        {expanded ? (
          <ChevronDown className="h-3.5 w-3.5 text-stone-400 dark:text-zinc-500" />
        ) : (
          <ChevronRight className="h-3.5 w-3.5 text-stone-400 dark:text-zinc-500" />
        )}
      </button>

      {expanded && (
        <div className="space-y-1.5 border-t border-stone-200 p-2 dark:border-zinc-800/80">
          {evidence.map((chunk, idx) => {
            const isCrossDoc = Boolean(chunk.doc_id && activeDocId && chunk.doc_id !== activeDocId);
            const resolvedDocTitle =
              chunk.doc_title ?? (chunk.doc_id ? docTitleById.get(chunk.doc_id) : undefined);

            return (
              <button
                key={`${chunk.doc_id ?? 'doc'}-${chunk.page}-${chunk.chunk_id}-${idx}`}
                type="button"
                onClick={() => onSelectChunk(chunk)}
                className="group block w-full rounded-lg border border-stone-200/80 bg-white p-2 text-left transition hover:border-amber-500/50 hover:bg-amber-500/5 dark:border-zinc-800 dark:bg-zinc-900/70 dark:hover:border-amber-500/45 dark:hover:bg-zinc-900"
              >
                <div className="mb-1 flex flex-wrap items-center justify-between gap-1">
                  <div className="flex flex-wrap items-center gap-1">
                    <span className="inline-flex items-center gap-1 rounded bg-amber-500/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-amber-700 dark:text-amber-300">
                      <MapPin className="h-2.5 w-2.5" />
                      p.{chunk.page} · #{chunk.chunk_id}
                    </span>
                    {resolvedDocTitle && (isCrossDoc || chunk.doc_id) && (
                      <span
                        className={`inline-flex max-w-[170px] items-center gap-0.5 truncate rounded px-1.5 py-0.5 text-[9.5px] font-medium ${
                          isCrossDoc
                            ? 'bg-sky-500/12 text-sky-700 dark:text-sky-300'
                            : 'bg-stone-100 text-stone-500 dark:bg-zinc-800 dark:text-zinc-400'
                        }`}
                        title={isCrossDoc ? `Switch PDF to ${resolvedDocTitle}` : resolvedDocTitle}
                      >
                        <span className="truncate">{resolvedDocTitle}</span>
                        {isCrossDoc && <ArrowUpRight className="h-2.5 w-2.5 shrink-0" />}
                      </span>
                    )}
                  </div>
                  <span className="font-mono text-[9.5px] text-stone-400 dark:text-zinc-500">
                    {chunk.bm25_rank !== undefined ? `BM25 #${chunk.bm25_rank}` : 'BM25 —'}
                    {' · '}
                    {chunk.dense_rank !== undefined ? `Dense #${chunk.dense_rank}` : 'Dense —'}
                    {chunk.rrf_score !== undefined ? ` · RRF ${chunk.rrf_score.toFixed(3)}` : ''}
                  </span>
                </div>
                <p className="line-clamp-3 text-[11px] leading-relaxed text-stone-600 group-hover:text-stone-900 dark:text-zinc-400 dark:group-hover:text-zinc-200">
                  {chunk.text}
                </p>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
};

export const ChatPane: React.FC<ChatPaneProps> = ({
  document: activeDoc,
  documents,
  messages,
  isStreaming,
  chatMode,
  searchScope,
  onChangeChatMode,
  onChangeSearchScope,
  onSendMessage,
  onStopStreaming,
  onClearChat,
  onSelectCitation,
  onSelectEvidenceChunk,
}) => {
  const [input, setInput] = useState('');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const scrollListRef = useRef<HTMLDivElement | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const pinnedToBottomRef = useRef(true);
  const prevMsgCountRef = useRef(messages.length);

  const canSend =
    !isStreaming &&
    (chatMode === 'deep_research' && searchScope === 'all'
      ? documents.length > 0
      : Boolean(activeDoc));

  const lastMessage = messages[messages.length - 1];
  const lastContentLen = lastMessage?.content.length ?? 0;
  const lastHopsLen = lastMessage?.researchHops?.length ?? 0;

  const handleListScroll = () => {
    const el = scrollListRef.current;
    if (!el) return;
    const distFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    pinnedToBottomRef.current = distFromBottom < 80;
  };

  // Pin to bottom on new messages and during live token streaming (unless user scrolled up)
  useEffect(() => {
    const isNewMessage = messages.length > prevMsgCountRef.current;
    prevMsgCountRef.current = messages.length;
    if (isNewMessage) {
      pinnedToBottomRef.current = true;
    }
    if (!pinnedToBottomRef.current) return;

    const el = scrollListRef.current;
    if (!el) return;

    const rafId = window.requestAnimationFrame(() => {
      if (isStreaming && !isNewMessage) {
        el.scrollTop = el.scrollHeight;
      } else {
        bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
      }
    });
    return () => window.cancelAnimationFrame(rafId);
  }, [messages.length, lastContentLen, lastHopsLen, isStreaming]);

  const handleCopyMarkdown = async (msgId: string, markdown: string) => {
    try {
      await navigator.clipboard.writeText(markdown);
    } catch {
      const ta = window.document.createElement('textarea');
      ta.value = markdown;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      window.document.body.appendChild(ta);
      ta.select();
      window.document.execCommand('copy');
      window.document.body.removeChild(ta);
    }
    setCopiedId(msgId);
    window.setTimeout(() => {
      setCopiedId((prev) => (prev === msgId ? null : prev));
    }, 1800);
  };

  const handleSubmit = () => {
    const trimmed = input.trim();
    if (!trimmed || !canSend) return;
    setInput('');
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
    }
    onSendMessage(trimmed);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  const handleTextareaChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setInput(e.target.value);
    const el = e.target;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 130)}px`;
  };

  const isAllLibraryMode =
    chatMode === 'deep_research' && searchScope === 'all' && documents.length > 0;

  const suggestedQuestions = isAllLibraryMode
    ? [
        `Compare the core methodologies and architectures across all ${documents.length} papers in the library.`,
        'What key findings, benchmarks, or claims agree or conflict across these documents?',
        'Synthesize a unified literature review with cross-paper page citations.',
        'Identify shared limitations and open research questions across the library.',
      ]
    : activeDoc?.suggested_questions && activeDoc.suggested_questions.length > 0
      ? activeDoc.suggested_questions
      : activeDoc
        ? [
            `What are the main findings and contributions in "${activeDoc.title}"?`,
            'Summarize the methodology and key technical architecture.',
            'What quantitative results, benchmarks, or limitations are reported?',
            'Extract the most important definitions and key takeaways with page citations.',
          ]
        : [];

  return (
    <div className="flex h-full min-h-0 flex-col">
      {/* Message List */}
      <div
        ref={scrollListRef}
        onScroll={handleListScroll}
        className="flex-1 space-y-4 overflow-y-auto px-4 py-4"
      >
        {!activeDoc && !isAllLibraryMode ? (
          <div className="flex h-full flex-col items-center justify-center px-4 text-center">
            <Sparkles className="mb-2.5 h-6 w-6 text-amber-500/70" />
            <p className="text-xs font-medium text-stone-700 dark:text-zinc-300">
              Select or upload a PDF to begin cited research
            </p>
            <p className="mt-1 text-[11px] text-stone-400 dark:text-zinc-500">
              Every claim is audited and linked to exact PDF bounding boxes.
            </p>
          </div>
        ) : messages.length === 0 ? (
          <div className="flex h-full flex-col justify-center">
            <div className="mb-5">
              <div className="mb-2 inline-flex items-center gap-1.5 rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-0.5 text-[10px] font-semibold text-amber-700 dark:text-amber-300">
                {isAllLibraryMode ? (
                  <>
                    <Library className="h-3 w-3" />
                    Cross-Library Deep Research
                  </>
                ) : (
                  <>
                    <Sparkles className="h-3 w-3" />
                    Grounded Research Mode
                  </>
                )}
              </div>
              {isAllLibraryMode ? (
                <>
                  <h3 className="text-sm font-semibold tracking-tight text-stone-900 dark:text-zinc-100">
                    Cross-Library Deep Research{' '}
                    <span className="text-amber-600 dark:text-amber-400">
                      ({documents.length} {documents.length === 1 ? 'PDF' : 'PDFs'})
                    </span>
                  </h3>
                  <p className="mt-1 text-xs leading-relaxed text-stone-500 dark:text-zinc-400">
                    Multi-hop decomposition synthesizes evidence across all indexed papers with clickable{' '}
                    <span className="font-mono text-[11px] text-amber-600 dark:text-amber-400">
                      [p.X · #doc_cY]
                    </span>{' '}
                    citations that jump directly to the matching PDF and bounding box.
                  </p>
                </>
              ) : (
                <>
                  <h3 className="text-sm font-semibold tracking-tight text-stone-900 dark:text-zinc-100">
                    Ask anything about{' '}
                    <span className="text-amber-600 dark:text-amber-400">{activeDoc?.title}</span>
                  </h3>
                  <p className="mt-1 text-xs leading-relaxed text-stone-500 dark:text-zinc-400">
                    Answers include clickable{' '}
                    <span className="font-mono text-[11px] text-amber-600 dark:text-amber-400">
                      [p.X · #Y]
                    </span>{' '}
                    citations that jump straight to the highlighted passage in the PDF.
                  </p>
                </>
              )}
            </div>

            <div className="space-y-2">
              <span className="block text-[10px] font-semibold uppercase tracking-wider text-stone-400 dark:text-zinc-500">
                {isAllLibraryMode ? 'Suggested Cross-Paper Prompts' : 'Suggested Questions'}
              </span>
              {suggestedQuestions.map((q, idx) => (
                <button
                  key={idx}
                  type="button"
                  onClick={() => onSendMessage(q)}
                  className="flex w-full items-start gap-2 rounded-xl border border-stone-200 bg-stone-50/70 px-3 py-2.5 text-left text-xs leading-snug text-stone-700 transition hover:border-amber-500/50 hover:bg-amber-500/5 hover:text-stone-950 dark:border-zinc-800/90 dark:bg-zinc-900/55 dark:text-zinc-300 dark:hover:border-amber-500/45 dark:hover:bg-zinc-900 dark:hover:text-zinc-100"
                >
                  {isAllLibraryMode ? (
                    <Compass className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-500/80" />
                  ) : (
                    <Sparkles className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-500/80" />
                  )}
                  <span>{q}</span>
                </button>
              ))}
            </div>
          </div>
        ) : (
          <>
            <div className="flex items-center justify-end">
              <button
                type="button"
                onClick={onClearChat}
                disabled={isStreaming}
                className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-[10px] font-medium text-stone-400 transition hover:bg-stone-100 hover:text-stone-700 disabled:opacity-40 dark:text-zinc-500 dark:hover:bg-zinc-800 dark:hover:text-zinc-300"
              >
                <RotateCcw className="h-3 w-3" />
                Clear thread
              </button>
            </div>

            {messages.map((msg) => {
              if (msg.role === 'user') {
                return (
                  <div key={msg.id} className="flex justify-end">
                    <div className="max-w-[86%] rounded-2xl rounded-tr-sm bg-stone-900 px-3.5 py-2.5 text-[13px] leading-relaxed text-stone-50 shadow-xs dark:bg-zinc-800 dark:text-zinc-100">
                      {msg.content}
                    </div>
                  </div>
                );
              }

              const processed = preprocessCitations(msg.content);
              const showResearchTrace =
                msg.mode === 'deep_research' ||
                Boolean(msg.researchPlan) ||
                Boolean(msg.researchHops && msg.researchHops.length > 0);

              return (
                <div key={msg.id} className="space-y-1">
                  <div className="rounded-2xl rounded-tl-sm border border-stone-200/90 bg-white px-3.5 py-3 shadow-2xs dark:border-zinc-800/90 dark:bg-zinc-900/75">
                    {/* Collapsible Agentic Research Trace (Deep Research Mode) */}
                    {showResearchTrace && (
                      <ResearchTracePanel
                        plan={msg.researchPlan}
                        hops={msg.researchHops}
                        scope={msg.scope}
                        isStreaming={msg.isStreaming}
                      />
                    )}

                    {msg.error ? (
                      <div className="flex items-start gap-2 text-xs text-rose-600 dark:text-rose-400">
                        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                        <span>{msg.error}</span>
                      </div>
                    ) : !msg.content && msg.isStreaming ? (
                      <div className="flex items-center gap-2 py-1 text-xs text-stone-500 dark:text-zinc-400">
                        <Loader2 className="h-3.5 w-3.5 animate-spin text-amber-500" />
                        <span>
                          {showResearchTrace
                            ? 'Synthesizing multi-hop evidence into a cited report…'
                            : 'Retrieving hybrid evidence & synthesizing grounded answer…'}
                        </span>
                      </div>
                    ) : (
                      <div className="citelens-prose text-[13px] text-stone-800 dark:text-zinc-200">
                        <ReactMarkdown
                          remarkPlugins={[remarkGfm]}
                          components={{
                            a: ({ href, children }) => {
                              if (href && href.startsWith('#citelens-cite-')) {
                                const rest = href.slice('#citelens-cite-'.length);
                                const dashIdx = rest.indexOf('-');
                                const page = Number(dashIdx >= 0 ? rest.slice(0, dashIdx) : rest) || 1;
                                const rawToken =
                                  dashIdx >= 0 ? decodeURIComponent(rest.slice(dashIdx + 1)) : '';
                                const isNumeric = /^\d+$/.test(rawToken);
                                const chunkNum = isNumeric ? Number(rawToken) : 0;
                                const rawChunkId =
                                  rawToken && rawToken !== '0' ? rawToken : undefined;
                                return (
                                  <button
                                    type="button"
                                    onClick={() =>
                                      onSelectCitation(
                                        page,
                                        chunkNum > 0 ? chunkNum : undefined,
                                        msg.evidence,
                                        rawChunkId,
                                      )
                                    }
                                    className="mx-0.5 inline-flex -translate-y-[0.5px] cursor-pointer items-center gap-0.5 rounded-md border border-amber-500/40 bg-amber-500/12 px-1.5 py-[1px] font-mono text-[10.5px] font-semibold text-amber-700 transition hover:border-amber-400 hover:bg-amber-500 hover:text-zinc-950 dark:text-amber-300 dark:hover:text-zinc-950"
                                    title={`Jump to page ${page}${rawChunkId ? `, chunk #${rawChunkId}` : ''}`}
                                  >
                                    {children}
                                  </button>
                                );
                              }
                              return (
                                <a
                                  href={href}
                                  target="_blank"
                                  rel="noreferrer"
                                  className="text-amber-600 underline decoration-amber-500/40 underline-offset-2 hover:text-amber-500 dark:text-amber-400"
                                >
                                  {children}
                                </a>
                              );
                            },
                          }}
                        >
                          {processed}
                        </ReactMarkdown>
                        {msg.isStreaming && (
                          <span className="ml-1 inline-block h-3.5 w-1.5 animate-pulse rounded-xs bg-amber-500 align-middle" />
                        )}
                      </div>
                    )}

                    {/* Context Engineering Budget Meter */}
                    {msg.contextTelemetry && <ContextMeter telemetry={msg.contextTelemetry} />}

                    {/* Grounding Audit Bar */}
                    {msg.audit && !msg.isStreaming && <GroundingAuditBar audit={msg.audit} />}

                    {/* Retrieved Evidence Accordion */}
                    {msg.evidence && msg.evidence.length > 0 && (
                      <EvidenceAccordion
                        evidence={msg.evidence}
                        activeDocId={activeDoc?.doc_id}
                        documents={documents}
                        onSelectChunk={onSelectEvidenceChunk}
                      />
                    )}

                    {/* Assistant Message Footer Actions */}
                    {!msg.isStreaming && !msg.error && msg.content && (
                      <div className="mt-2 flex items-center justify-end border-t border-stone-100 pt-1.5 dark:border-zinc-800/70">
                        <button
                          type="button"
                          onClick={() => void handleCopyMarkdown(msg.id, msg.content)}
                          className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[10.5px] font-medium text-stone-400 transition hover:bg-stone-100 hover:text-stone-700 dark:text-zinc-500 dark:hover:bg-zinc-800 dark:hover:text-zinc-200"
                          title="Copy answer as Markdown"
                        >
                          {copiedId === msg.id ? (
                            <>
                              <Check className="h-3 w-3 text-emerald-500" />
                              <span className="text-emerald-600 dark:text-emerald-400">Copied</span>
                            </>
                          ) : (
                            <>
                              <Copy className="h-3 w-3" />
                              <span>Copy Markdown</span>
                            </>
                          )}
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
            <div ref={bottomRef} />
          </>
        )}
      </div>

      {/* Bottom Composer */}
      <div className="shrink-0 border-t border-stone-200 bg-white/95 p-3 dark:border-zinc-800/90 dark:bg-zinc-950/90">
        {/* Mode & Scope Control Bar */}
        <div className="mb-2 flex flex-wrap items-center justify-between gap-1.5">
          {/* Quick QA vs Deep Research Segmented Pill */}
          <div className="inline-flex items-center rounded-lg border border-stone-200/90 bg-stone-100/85 p-0.5 dark:border-zinc-800 dark:bg-zinc-900/90">
            <button
              type="button"
              disabled={isStreaming}
              onClick={() => onChangeChatMode('qa')}
              className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium transition disabled:opacity-50 ${
                chatMode === 'qa'
                  ? 'bg-white text-stone-900 shadow-2xs dark:bg-zinc-800 dark:text-zinc-100'
                  : 'text-stone-500 hover:text-stone-800 dark:text-zinc-400 dark:hover:text-zinc-200'
              }`}
            >
              <Zap className="h-3 w-3 text-sky-500" />
              Quick QA
            </button>
            <button
              type="button"
              disabled={isStreaming}
              onClick={() => onChangeChatMode('deep_research')}
              className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium transition disabled:opacity-50 ${
                chatMode === 'deep_research'
                  ? 'bg-amber-500/15 text-amber-800 shadow-2xs ring-1 ring-amber-500/35 dark:bg-amber-500/20 dark:text-amber-300'
                  : 'text-stone-500 hover:text-stone-800 dark:text-zinc-400 dark:hover:text-zinc-200'
              }`}
            >
              <Compass className="h-3 w-3 text-amber-500" />
              Deep Research
            </button>
          </div>

          {/* Multi-Doc Scope Pill (visible in Deep Research mode) */}
          {chatMode === 'deep_research' && documents.length >= 1 && (
            <div className="inline-flex items-center rounded-lg border border-stone-200/90 bg-stone-100/75 p-0.5 dark:border-zinc-800 dark:bg-zinc-900/80">
              <button
                type="button"
                disabled={isStreaming}
                onClick={() => onChangeSearchScope('current')}
                className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[10.5px] font-medium transition disabled:opacity-50 ${
                  searchScope === 'current'
                    ? 'bg-white text-stone-900 shadow-2xs dark:bg-zinc-800 dark:text-zinc-100'
                    : 'text-stone-500 hover:text-stone-800 dark:text-zinc-400 dark:hover:text-zinc-200'
                }`}
              >
                <FileText className="h-2.5 w-2.5" />
                This PDF
              </button>
              <button
                type="button"
                disabled={isStreaming}
                onClick={() => onChangeSearchScope('all')}
                className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[10.5px] font-medium transition disabled:opacity-50 ${
                  searchScope === 'all'
                    ? 'bg-white text-stone-900 shadow-2xs dark:bg-zinc-800 dark:text-zinc-100'
                    : 'text-stone-500 hover:text-stone-800 dark:text-zinc-400 dark:hover:text-zinc-200'
                }`}
              >
                <Library className="h-2.5 w-2.5 text-amber-500" />
                All Library
                {documents.length > 1 && (
                  <span className="font-mono text-[9.5px] text-stone-400 dark:text-zinc-500">
                    ({documents.length})
                  </span>
                )}
              </button>
            </div>
          )}
        </div>

        <div className="flex items-end gap-2 rounded-xl border border-stone-300/90 bg-stone-50/80 px-3 py-2 transition focus-within:border-amber-500/70 focus-within:ring-2 focus-within:ring-amber-500/15 dark:border-zinc-800 dark:bg-zinc-900/80">
          <textarea
            ref={textareaRef}
            rows={1}
            value={input}
            onChange={handleTextareaChange}
            onKeyDown={handleKeyDown}
            disabled={!canSend && !isStreaming}
            placeholder={
              chatMode === 'deep_research' && searchScope === 'all' && documents.length > 0
                ? `Run multi-hop Deep Research across ${documents.length} PDFs…`
                : activeDoc
                  ? chatMode === 'deep_research'
                    ? `Deep Research "${activeDoc.title}" with multi-hop decomposition…`
                    : `Ask a grounded question about ${activeDoc.title}…`
                  : 'Upload or select a PDF first…'
            }
            className="max-h-[130px] min-h-[24px] flex-1 resize-none bg-transparent text-[13px] leading-relaxed text-stone-900 placeholder:text-stone-400 focus:outline-none disabled:opacity-50 dark:text-zinc-100 dark:placeholder:text-zinc-500"
          />

          {isStreaming ? (
            <button
              type="button"
              onClick={onStopStreaming}
              className="flex h-8 shrink-0 items-center gap-1 rounded-lg bg-rose-500/15 px-2.5 text-xs font-semibold text-rose-600 ring-1 ring-rose-500/30 transition hover:bg-rose-500/25 dark:text-rose-300"
              title="Stop generation"
            >
              <Square className="h-3 w-3 fill-current" />
              Stop
            </button>
          ) : (
            <button
              type="button"
              onClick={handleSubmit}
              disabled={!canSend || !input.trim()}
              className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-amber-500 text-zinc-950 shadow-xs transition hover:bg-amber-400 disabled:cursor-not-allowed disabled:opacity-35"
              title="Send (Enter)"
            >
              <Send className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
        <div className="mt-1.5 flex items-center justify-between px-1 text-[10px] text-stone-400 dark:text-zinc-600">
          <span>Enter to send · Shift+Enter for new line</span>
          <span className="font-mono">
            {chatMode === 'deep_research'
              ? searchScope === 'all'
                ? 'Multi-hop · Cross-PDF citations'
                : 'Multi-hop agentic research'
              : 'Inline bbox citations enabled'}
          </span>
        </div>
      </div>
    </div>
  );
};

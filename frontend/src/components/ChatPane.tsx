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
} from 'lucide-react';
import type {
  ChatMessage,
  DocumentInfo,
  EvidenceChunk,
  GroundingAudit,
} from './types';

interface ChatPaneProps {
  document: DocumentInfo | null;
  messages: ChatMessage[];
  isStreaming: boolean;
  onSendMessage: (question: string) => void;
  onStopStreaming: () => void;
  onClearChat: () => void;
  onSelectCitation: (page: number, chunkId?: number, messageEvidence?: EvidenceChunk[]) => void;
  onSelectEvidenceChunk: (chunk: EvidenceChunk) => void;
}

/**
 * Converts inline citations like [p.2 · #4], [p. 2, #4], [p.2 #4], or [p.2]
 * into synthetic markdown links so react-markdown renders them cleanly inside any block.
 */
function preprocessCitations(markdown: string): string {
  // Match [p.2 · #4] or [p.2, #4] or [p. 2 - #4] or [p.2]
  return markdown.replace(
    /\[\s*p\.?\s*(\d+)\s*(?:[·•,;\-/|]\s*#?\s*(\d+)|\s+#(\d+))?\s*\]/gi,
    (_match, pageStr: string, chunkA?: string, chunkB?: string) => {
      const page = Number(pageStr);
      const chunk = chunkA ?? chunkB;
      if (chunk) {
        return `[p.${page} · #${chunk}](#citelens-cite-${page}-${chunk})`;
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

const EvidenceAccordion: React.FC<{
  evidence: EvidenceChunk[];
  onSelectChunk: (chunk: EvidenceChunk) => void;
}> = ({ evidence, onSelectChunk }) => {
  const [expanded, setExpanded] = useState(false);

  if (!evidence.length) return null;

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
          {evidence.map((chunk, idx) => (
            <button
              key={`${chunk.page}-${chunk.chunk_id}-${idx}`}
              type="button"
              onClick={() => onSelectChunk(chunk)}
              className="group block w-full rounded-lg border border-stone-200/80 bg-white p-2 text-left transition hover:border-amber-500/50 hover:bg-amber-500/5 dark:border-zinc-800 dark:bg-zinc-900/70 dark:hover:border-amber-500/45 dark:hover:bg-zinc-900"
            >
              <div className="mb-1 flex flex-wrap items-center justify-between gap-1">
                <span className="inline-flex items-center gap-1 rounded bg-amber-500/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-amber-700 dark:text-amber-300">
                  <MapPin className="h-2.5 w-2.5" />
                  p.{chunk.page} · #{chunk.chunk_id}
                </span>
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
          ))}
        </div>
      )}
    </div>
  );
};

export const ChatPane: React.FC<ChatPaneProps> = ({
  document: activeDoc,
  messages,
  isStreaming,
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

  const lastMessage = messages[messages.length - 1];
  const lastContentLen = lastMessage?.content.length ?? 0;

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
  }, [messages.length, lastContentLen, isStreaming]);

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
    if (!trimmed || !activeDoc || isStreaming) return;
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

  const suggestedQuestions =
    activeDoc?.suggested_questions && activeDoc.suggested_questions.length > 0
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
        {!activeDoc ? (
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
                <Sparkles className="h-3 w-3" />
                Grounded Research Mode
              </div>
              <h3 className="text-sm font-semibold tracking-tight text-stone-900 dark:text-zinc-100">
                Ask anything about{' '}
                <span className="text-amber-600 dark:text-amber-400">{activeDoc.title}</span>
              </h3>
              <p className="mt-1 text-xs leading-relaxed text-stone-500 dark:text-zinc-400">
                Answers include clickable <span className="font-mono text-[11px] text-amber-600 dark:text-amber-400">[p.X · #Y]</span> citations
                that jump straight to the highlighted passage in the PDF.
              </p>
            </div>

            <div className="space-y-2">
              <span className="block text-[10px] font-semibold uppercase tracking-wider text-stone-400 dark:text-zinc-500">
                Suggested Questions
              </span>
              {suggestedQuestions.map((q, idx) => (
                <button
                  key={idx}
                  type="button"
                  onClick={() => onSendMessage(q)}
                  className="flex w-full items-start gap-2 rounded-xl border border-stone-200 bg-stone-50/70 px-3 py-2.5 text-left text-xs leading-snug text-stone-700 transition hover:border-amber-500/50 hover:bg-amber-500/5 hover:text-stone-950 dark:border-zinc-800/90 dark:bg-zinc-900/55 dark:text-zinc-300 dark:hover:border-amber-500/45 dark:hover:bg-zinc-900 dark:hover:text-zinc-100"
                >
                  <Sparkles className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-500/80" />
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

              return (
                <div key={msg.id} className="space-y-1">
                  <div className="rounded-2xl rounded-tl-sm border border-stone-200/90 bg-white px-3.5 py-3 shadow-2xs dark:border-zinc-800/90 dark:bg-zinc-900/75">
                    {msg.error ? (
                      <div className="flex items-start gap-2 text-xs text-rose-600 dark:text-rose-400">
                        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                        <span>{msg.error}</span>
                      </div>
                    ) : !msg.content && msg.isStreaming ? (
                      <div className="flex items-center gap-2 py-1 text-xs text-stone-500 dark:text-zinc-400">
                        <Loader2 className="h-3.5 w-3.5 animate-spin text-amber-500" />
                        <span>Retrieving hybrid evidence & synthesizing grounded answer…</span>
                      </div>
                    ) : (
                      <div className="citelens-prose text-[13px] text-stone-800 dark:text-zinc-200">
                        <ReactMarkdown
                          remarkPlugins={[remarkGfm]}
                          components={{
                            a: ({ href, children }) => {
                              if (href && href.startsWith('#citelens-cite-')) {
                                const parts = href.replace('#citelens-cite-', '').split('-');
                                const page = Number(parts[0]) || 1;
                                const chunkNum = Number(parts[1]) || 0;
                                return (
                                  <button
                                    type="button"
                                    onClick={() =>
                                      onSelectCitation(
                                        page,
                                        chunkNum > 0 ? chunkNum : undefined,
                                        msg.evidence,
                                      )
                                    }
                                    className="mx-0.5 inline-flex -translate-y-[0.5px] cursor-pointer items-center gap-0.5 rounded-md border border-amber-500/40 bg-amber-500/12 px-1.5 py-[1px] font-mono text-[10.5px] font-semibold text-amber-700 transition hover:border-amber-400 hover:bg-amber-500 hover:text-zinc-950 dark:text-amber-300 dark:hover:text-zinc-950"
                                    title={`Jump to page ${page}${chunkNum > 0 ? `, chunk #${chunkNum}` : ''}`}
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

                    {/* Grounding Audit Bar */}
                    {msg.audit && !msg.isStreaming && <GroundingAuditBar audit={msg.audit} />}

                    {/* Retrieved Evidence Accordion */}
                    {msg.evidence && msg.evidence.length > 0 && (
                      <EvidenceAccordion
                        evidence={msg.evidence}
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
        <div className="flex items-end gap-2 rounded-xl border border-stone-300/90 bg-stone-50/80 px-3 py-2 transition focus-within:border-amber-500/70 focus-within:ring-2 focus-within:ring-amber-500/15 dark:border-zinc-800 dark:bg-zinc-900/80">
          <textarea
            ref={textareaRef}
            rows={1}
            value={input}
            onChange={handleTextareaChange}
            onKeyDown={handleKeyDown}
            disabled={!activeDoc}
            placeholder={
              activeDoc
                ? `Ask a grounded question about ${activeDoc.title}…`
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
              disabled={!activeDoc || !input.trim()}
              className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-amber-500 text-zinc-950 shadow-xs transition hover:bg-amber-400 disabled:cursor-not-allowed disabled:opacity-35"
              title="Send (Enter)"
            >
              <Send className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
        <div className="mt-1.5 flex items-center justify-between px-1 text-[10px] text-stone-400 dark:text-zinc-600">
          <span>Enter to send · Shift+Enter for new line</span>
          <span className="font-mono">Inline bbox citations enabled</span>
        </div>
      </div>
    </div>
  );
};

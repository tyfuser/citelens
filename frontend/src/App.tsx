import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { MessageSquareText, GraduationCap, Sun, Moon } from 'lucide-react';
import { Sidebar } from './components/Sidebar';
import { PdfViewer } from './components/PdfViewer';
import { ChatPane } from './components/ChatPane';
import { StudioPane } from './components/StudioPane';
import { SettingsModal } from './components/SettingsModal';
import {
  deleteDocument,
  fetchDocumentChunks,
  fetchHealth,
  listDocuments,
  loadLLMSettings,
  saveLLMSettings,
  streamChat,
  streamDeepResearch,
  uploadDocument,
} from './components/api';
import type {
  ChatMessage,
  ChatMode,
  DocumentInfo,
  EvidenceChunk,
  HighlightTarget,
  LLMSettings,
  NormalizedBBox,
  ResearchHopEvent,
  SearchScope,
  SystemStatus,
} from './components/types';

type RightTab = 'chat' | 'studio';
type ThemeMode = 'dark' | 'light';

const THEME_KEY = 'citelens.theme.v1';
const LIBRARY_THREAD_KEY = '__library__';

function getInitialTheme(): ThemeMode {
  try {
    const saved = localStorage.getItem(THEME_KEY);
    if (saved === 'light' || saved === 'dark') return saved;
  } catch {
    // ignore
  }
  return 'dark';
}

export const App: React.FC = () => {
  const [theme, setTheme] = useState<ThemeMode>(getInitialTheme);
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(() =>
    typeof window !== 'undefined' ? window.innerWidth < 1100 : false,
  );
  const [rightTab, setRightTab] = useState<RightTab>('chat');

  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [activeDocId, setActiveDocId] = useState<string | null>(null);
  const [chunksByDoc, setChunksByDoc] = useState<Record<string, EvidenceChunk[]>>({});

  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [messagesByDoc, setMessagesByDoc] = useState<Record<string, ChatMessage[]>>({});
  const [chatMode, setChatMode] = useState<ChatMode>('qa');
  const [searchScope, setSearchScope] = useState<SearchScope>('current');
  const [isStreaming, setIsStreaming] = useState(false);
  const abortControllerRef = useRef<AbortController | null>(null);

  const [activeHighlight, setActiveHighlight] = useState<HighlightTarget | null>(null);
  const highlightNonceRef = useRef(0);
  const [llmSettings, setLlmSettings] = useState<LLMSettings>(loadLLMSettings);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [systemStatus, setSystemStatus] = useState<SystemStatus>({
    status: 'ok',
    retrieval_engine: 'Hybrid BM25 + BGE',
  });

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Auto-collapse sidebar on narrow screens (< 1100px) so the PDF canvas has breathing room
  useEffect(() => {
    let wasNarrow = window.innerWidth < 1100;
    const handleResize = () => {
      const isNarrow = window.innerWidth < 1100;
      if (isNarrow && !wasNarrow) {
        setSidebarCollapsed(true);
      }
      wasNarrow = isNarrow;
    };
    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, []);

  // Sync theme class on <html>
  useEffect(() => {
    const root = window.document.documentElement;
    if (theme === 'dark') {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch {
      // ignore
    }
  }, [theme]);

  // Initial load of health + document library
  useEffect(() => {
    let cancelled = false;
    const bootstrap = async () => {
      const [health, docs] = await Promise.all([
        fetchHealth(),
        listDocuments().catch(() => [] as DocumentInfo[]),
      ]);
      if (cancelled) return;
      setSystemStatus(health);
      setDocuments(docs);
      if (docs.length > 0) {
        setActiveDocId((prev) => prev ?? docs[0].doc_id);
      }
    };
    void bootstrap();
    return () => {
      cancelled = true;
    };
  }, []);

  // Load full chunks list for active document (enables exact bbox lookup for any citation)
  useEffect(() => {
    if (!activeDocId || chunksByDoc[activeDocId]) return;
    let cancelled = false;
    void fetchDocumentChunks(activeDocId).then((chunks) => {
      if (!cancelled && chunks.length > 0) {
        setChunksByDoc((prev) => ({ ...prev, [activeDocId]: chunks }));
      }
    });
    return () => {
      cancelled = true;
    };
  }, [activeDocId, chunksByDoc]);

  const activeDoc = useMemo(
    () => documents.find((d) => d.doc_id === activeDocId) ?? null,
    [documents, activeDocId],
  );

  const activeThreadKey =
    chatMode === 'deep_research' && searchScope === 'all' ? LIBRARY_THREAD_KEY : activeDocId;
  const activeMessages = activeThreadKey ? messagesByDoc[activeThreadKey] ?? [] : [];

  const handleUploadFile = async (file: File) => {
    setUploadError(null);
    setUploading(true);
    try {
      const created = await uploadDocument(file);
      setDocuments((prev) => [created, ...prev.filter((d) => d.doc_id !== created.doc_id)]);
      setActiveDocId(created.doc_id);
      setActiveHighlight(null);
      const chunks = await fetchDocumentChunks(created.doc_id);
      if (chunks.length > 0) {
        setChunksByDoc((prev) => ({ ...prev, [created.doc_id]: chunks }));
      }
    } catch (err) {
      setUploadError((err as Error)?.message || 'Failed to upload PDF');
    } finally {
      setUploading(false);
    }
  };

  const handleDeleteDoc = async (docId: string) => {
    try {
      await deleteDocument(docId);
      setDocuments((prev) => {
        const next = prev.filter((d) => d.doc_id !== docId);
        if (activeDocId === docId) {
          setActiveDocId(next[0]?.doc_id ?? null);
          setActiveHighlight(null);
        }
        return next;
      });
      setMessagesByDoc((prev) => {
        const copy = { ...prev };
        delete copy[docId];
        return copy;
      });
    } catch {
      // ignore delete errors
    }
  };

  const triggerHighlight = useCallback(
    (
      page: number,
      chunkId?: number,
      explicitBBox?: NormalizedBBox,
      messageEvidence?: EvidenceChunk[],
      explicitDocId?: string,
      rawChunkId?: string,
    ) => {
      let resolvedBBox: NormalizedBBox | undefined = explicitBBox;
      let resolvedPage = page;
      let resolvedChunkId = chunkId;
      let resolvedDocId: string | null = explicitDocId ?? activeDocId;
      let snippet: string | undefined;

      if (!resolvedBBox || !explicitDocId) {
        const allPools = [
          messageEvidence ?? [],
          resolvedDocId ? chunksByDoc[resolvedDocId] ?? [] : [],
          ...Object.values(chunksByDoc),
        ];

        // 1. Match full chunk ID (e.g. "abc123_c5") FIRST so cross-doc citations never collide on chunk_index
        let exact: EvidenceChunk | undefined;
        if (rawChunkId) {
          for (const pool of allPools) {
            if (!pool.length) continue;
            exact = pool.find((c) => c.id === rawChunkId);
            if (exact) break;
          }
        }

        // 2. Fallback to (doc_id + chunk_index) or (chunk_id + page)
        if (!exact) {
          let inferredDocId: string | undefined;
          let inferredChunkNum: number | undefined = chunkId;
          if (rawChunkId) {
            const m = rawChunkId.match(/^(.+)_c(\d+)$/i);
            if (m) {
              inferredDocId = m[1];
              inferredChunkNum = Number(m[2]);
            }
          }

          const fallbackPools = [
            messageEvidence ?? [],
            inferredDocId ? chunksByDoc[inferredDocId] ?? [] : [],
            resolvedDocId ? chunksByDoc[resolvedDocId] ?? [] : [],
          ];
          for (const pool of fallbackPools) {
            if (!pool.length) continue;
            exact =
              inferredChunkNum !== undefined
                ? pool.find(
                    (c) =>
                      (!inferredDocId || c.doc_id === inferredDocId) &&
                      c.chunk_id === inferredChunkNum &&
                      c.page === page,
                  ) ??
                  pool.find(
                    (c) =>
                      (!inferredDocId || c.doc_id === inferredDocId) &&
                      c.chunk_id === inferredChunkNum,
                  )
                : pool.find(
                    (c) => (!inferredDocId || c.doc_id === inferredDocId) && c.page === page,
                  );
            if (exact) break;
          }

          if (!exact && inferredDocId && !explicitDocId) {
            resolvedDocId = inferredDocId;
            if (inferredChunkNum !== undefined) resolvedChunkId = inferredChunkNum;
          }
        }

        if (exact) {
          if (!resolvedBBox) resolvedBBox = exact.bbox;
          resolvedPage = exact.page;
          resolvedChunkId = exact.chunk_id;
          if (!explicitDocId && exact.doc_id) {
            resolvedDocId = exact.doc_id;
          }
          snippet = exact.text;
        }
      }

      if (!resolvedDocId) return;

      if (resolvedDocId !== activeDocId) {
        setActiveDocId(resolvedDocId);
      }

      const finalBBox: NormalizedBBox = resolvedBBox ?? [0.07, 0.14, 0.93, 0.28];
      highlightNonceRef.current += 1;
      setActiveHighlight({
        doc_id: resolvedDocId,
        page: Math.max(1, resolvedPage),
        chunk_id: resolvedChunkId,
        bbox: finalBBox,
        label: resolvedChunkId ? `p.${resolvedPage} · #${resolvedChunkId}` : `p.${resolvedPage}`,
        snippet,
        nonce: highlightNonceRef.current,
      });
    },
    [activeDocId, chunksByDoc],
  );

  const handleSelectEvidenceChunk = useCallback(
    (chunk: EvidenceChunk) => {
      const targetDocId = chunk.doc_id ?? activeDocId;
      if (!targetDocId) return;
      if (targetDocId !== activeDocId) {
        setActiveDocId(targetDocId);
      }
      highlightNonceRef.current += 1;
      setActiveHighlight({
        doc_id: targetDocId,
        page: chunk.page,
        chunk_id: chunk.chunk_id,
        bbox: chunk.bbox,
        label: `p.${chunk.page} · #${chunk.chunk_id}`,
        snippet: chunk.text,
        nonce: highlightNonceRef.current,
      });
    },
    [activeDocId],
  );

  const handleSendMessage = async (question: string) => {
    const isDeepAll = chatMode === 'deep_research' && searchScope === 'all';
    if (isStreaming) return;
    if (isDeepAll ? documents.length === 0 : !activeDocId) return;

    const threadKey = isDeepAll ? LIBRARY_THREAD_KEY : (activeDocId as string);
    const mode = chatMode;
    const scope = searchScope;

    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: 'user',
      content: question,
      timestamp: Date.now(),
      mode,
      scope,
    };
    const assistantId = `a-${Date.now() + 1}`;
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: 'assistant',
      content: '',
      timestamp: Date.now() + 1,
      isStreaming: true,
      mode,
      scope,
      researchHops: mode === 'deep_research' ? [] : undefined,
    };

    const priorHistory = (messagesByDoc[threadKey] ?? []).map((m) => ({
      role: m.role,
      content: m.content,
    }));

    setMessagesByDoc((prev) => ({
      ...prev,
      [threadKey]: [...(prev[threadKey] ?? []), userMsg, assistantMsg],
    }));

    const controller = new AbortController();
    abortControllerRef.current = controller;
    setIsStreaming(true);

    const updateAssistant = (updater: (m: ChatMessage) => ChatMessage) => {
      setMessagesByDoc((prev) => {
        const list = prev[threadKey] ?? [];
        return {
          ...prev,
          [threadKey]: list.map((m) => (m.id === assistantId ? updater(m) : m)),
        };
      });
    };

    const finalizePendingHops = (
      hops: ResearchHopEvent[] | undefined,
      targetStatus: 'completed' | 'failed',
    ): ResearchHopEvent[] | undefined => {
      if (!hops || hops.length === 0) return hops;
      return hops.map((h) =>
        h.status === 'running' || (h.status as string) === 'pending'
          ? { ...h, status: targetStatus }
          : h,
      );
    };

    try {
      if (mode === 'deep_research') {
        await streamDeepResearch(
          {
            docId: activeDocId,
            docIds: documents.map((d) => d.doc_id),
            scope,
            question,
            history: priorHistory,
            settings: llmSettings,
            signal: controller.signal,
          },
          {
            onPlan: (plan) => {
              updateAssistant((m) => {
                const seededHops: ResearchHopEvent[] =
                  m.researchHops && m.researchHops.length > 0
                    ? m.researchHops
                    : plan.sub_queries.map((sq, idx) => ({
                        hop_index: idx + 1,
                        sub_query: sq,
                        status: 'running',
                        hits: 0,
                      }));
                return { ...m, researchPlan: plan, researchHops: seededHops };
              });
            },
            onHop: (hop) => {
              updateAssistant((m) => {
                const existing = m.researchHops ?? [];
                const idx = existing.findIndex((h) => h.hop_index === hop.hop_index);
                const nextHops =
                  idx >= 0
                    ? existing.map((h, i) => (i === idx ? { ...h, ...hop } : h))
                    : [...existing, hop].sort((a, b) => a.hop_index - b.hop_index);
                return { ...m, researchHops: nextHops };
              });
            },
            onEvidence: (chunks) => {
              updateAssistant((m) => ({ ...m, evidence: chunks }));
            },
            onContextTelemetry: (telemetry) => {
              updateAssistant((m) => ({ ...m, contextTelemetry: telemetry }));
            },
            onToken: (delta) => {
              updateAssistant((m) => ({ ...m, content: m.content + delta }));
            },
            onAudit: (audit) => {
              updateAssistant((m) => ({ ...m, audit }));
            },
            onError: (errMsg) => {
              updateAssistant((m) => ({
                ...m,
                isStreaming: false,
                error: errMsg,
                researchHops: finalizePendingHops(m.researchHops, 'failed'),
              }));
            },
            onDone: () => {
              updateAssistant((m) => ({
                ...m,
                isStreaming: false,
                researchHops: finalizePendingHops(m.researchHops, 'completed'),
              }));
            },
          },
        );
      } else {
        await streamChat(
          {
            docId: activeDocId as string,
            question,
            history: priorHistory,
            settings: llmSettings,
            signal: controller.signal,
          },
          {
            onEvidence: (chunks) => {
              updateAssistant((m) => ({ ...m, evidence: chunks }));
            },
            onContextTelemetry: (telemetry) => {
              updateAssistant((m) => ({ ...m, contextTelemetry: telemetry }));
            },
            onToken: (delta) => {
              updateAssistant((m) => ({ ...m, content: m.content + delta }));
            },
            onAudit: (audit) => {
              updateAssistant((m) => ({ ...m, audit }));
            },
            onError: (errMsg) => {
              updateAssistant((m) => ({
                ...m,
                isStreaming: false,
                error: errMsg,
              }));
            },
            onDone: () => {
              updateAssistant((m) => ({ ...m, isStreaming: false }));
            },
          },
        );
      }
      updateAssistant((m) => ({
        ...m,
        isStreaming: false,
        researchHops: finalizePendingHops(m.researchHops, m.error ? 'failed' : 'completed'),
      }));
    } catch (err) {
      const isAbort = (err as Error)?.name === 'AbortError';
      if (isAbort) {
        updateAssistant((m) => ({
          ...m,
          isStreaming: false,
          content: m.content || '_Generation stopped._',
          researchHops: finalizePendingHops(m.researchHops, 'failed'),
        }));
      } else {
        updateAssistant((m) => ({
          ...m,
          isStreaming: false,
          error: (err as Error)?.message || 'Failed to get response from backend',
          researchHops: finalizePendingHops(m.researchHops, 'failed'),
        }));
      }
    } finally {
      abortControllerRef.current = null;
      setIsStreaming(false);
    }
  };

  const handleStopStreaming = () => {
    abortControllerRef.current?.abort();
  };

  const handleClearChat = () => {
    if (!activeThreadKey) return;
    setMessagesByDoc((prev) => ({ ...prev, [activeThreadKey]: [] }));
  };

  const handleSaveSettings = (next: LLMSettings) => {
    setLlmSettings(next);
    saveLLMSettings(next);
  };

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-stone-50 text-stone-900 dark:bg-zinc-950 dark:text-zinc-100">
      {/* 1. Left Rail (264px collapsible) */}
      <Sidebar
        documents={documents}
        activeDocId={activeDocId}
        collapsed={sidebarCollapsed}
        uploading={uploading}
        uploadError={uploadError}
        systemStatus={systemStatus}
        llmSettings={llmSettings}
        onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
        onSelectDoc={(id) => {
          setActiveDocId(id);
          setActiveHighlight(null);
        }}
        onUploadFile={(file) => void handleUploadFile(file)}
        onDeleteDoc={(id) => void handleDeleteDoc(id)}
        onOpenSettings={() => setSettingsOpen(true)}
        fileInputRef={fileInputRef}
      />

      {/* 2. Center Pane (Real PDF.js Viewer + Interactive BBox Overlay) */}
      <PdfViewer
        document={activeDoc}
        activeHighlight={activeHighlight}
        onClearHighlight={() => setActiveHighlight(null)}
        onRequestUpload={() => fileInputRef.current?.click()}
      />

      {/* 3. Right Pane (Responsive Research Chat & Study Studio) */}
      <aside className="flex h-full w-[380px] xl:w-[440px] shrink-0 flex-col border-l border-stone-200 bg-white dark:border-zinc-800/90 dark:bg-zinc-950">
        {/* Segmented Tab Bar + Light/Dark Toggle */}
        <div className="flex h-12 shrink-0 items-center justify-between gap-2 border-b border-stone-200 px-3.5 dark:border-zinc-800/90">
          <div className="flex flex-1 items-center rounded-lg border border-stone-200 bg-stone-100/80 p-0.5 dark:border-zinc-800 dark:bg-zinc-900/90">
            <button
              type="button"
              onClick={() => setRightTab('chat')}
              className={`flex flex-1 items-center justify-center gap-1.5 rounded-md px-3 py-1 text-xs font-medium transition ${
                rightTab === 'chat'
                  ? 'bg-white text-stone-950 shadow-2xs dark:bg-zinc-800 dark:text-zinc-100'
                  : 'text-stone-500 hover:text-stone-900 dark:text-zinc-400 dark:hover:text-zinc-200'
              }`}
            >
              <MessageSquareText className="h-3.5 w-3.5 text-amber-500" />
              Research Chat
            </button>
            <button
              type="button"
              onClick={() => setRightTab('studio')}
              className={`flex flex-1 items-center justify-center gap-1.5 rounded-md px-3 py-1 text-xs font-medium transition ${
                rightTab === 'studio'
                  ? 'bg-white text-stone-950 shadow-2xs dark:bg-zinc-800 dark:text-zinc-100'
                  : 'text-stone-500 hover:text-stone-900 dark:text-zinc-400 dark:hover:text-zinc-200'
              }`}
            >
              <GraduationCap className="h-3.5 w-3.5 text-emerald-500" />
              Study Studio
            </button>
          </div>

          <button
            type="button"
            onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-stone-200 bg-stone-50 text-stone-600 transition hover:border-amber-500/50 hover:text-amber-600 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-400 dark:hover:border-amber-500/50 dark:hover:text-amber-400"
            title={theme === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Studio'}
          >
            {theme === 'dark' ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
          </button>
        </div>

        {/* Keep both tabs mounted so Study Studio state persists across tab switches */}
        <div className="flex min-h-0 flex-1 flex-col">
          <div className={rightTab === 'chat' ? 'flex-1 flex flex-col min-h-0' : 'hidden'}>
            <ChatPane
              document={activeDoc}
              documents={documents}
              messages={activeMessages}
              isStreaming={isStreaming}
              chatMode={chatMode}
              searchScope={searchScope}
              onChangeChatMode={setChatMode}
              onChangeSearchScope={setSearchScope}
              onSendMessage={(q) => void handleSendMessage(q)}
              onStopStreaming={handleStopStreaming}
              onClearChat={handleClearChat}
              onSelectCitation={(page, chunkId, evidence, rawChunkId) =>
                triggerHighlight(page, chunkId, undefined, evidence, undefined, rawChunkId)
              }
              onSelectEvidenceChunk={handleSelectEvidenceChunk}
            />
          </div>
          <div className={rightTab === 'studio' ? 'flex-1 flex flex-col min-h-0' : 'hidden'}>
            <StudioPane
              document={activeDoc}
              llmSettings={llmSettings}
              onJumpToSource={(page, chunkId, bbox) =>
                triggerHighlight(page, chunkId, bbox)
              }
            />
          </div>
        </div>
      </aside>

      {/* Model Settings Modal */}
      <SettingsModal
        open={settingsOpen}
        settings={llmSettings}
        onClose={() => setSettingsOpen(false)}
        onSave={handleSaveSettings}
      />
    </div>
  );
};

export default App;

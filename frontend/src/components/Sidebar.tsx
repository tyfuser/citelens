import React, { useEffect, useRef, useState } from 'react';
import {
  Upload,
  FileText,
  Trash2,
  X,
  SlidersHorizontal,
  PanelLeftClose,
  PanelLeftOpen,
  Loader2,
  Cpu,
  AlertCircle,
  CheckCircle2,
  Layers,
} from 'lucide-react';
import type { DocumentInfo, LLMSettings, SystemStatus } from './types';

interface SidebarProps {
  documents: DocumentInfo[];
  activeDocId: string | null;
  collapsed: boolean;
  uploading: boolean;
  uploadError: string | null;
  systemStatus: SystemStatus;
  llmSettings: LLMSettings;
  onToggleCollapse: () => void;
  onSelectDoc: (docId: string) => void;
  onUploadFile: (file: File) => void;
  onDeleteDoc: (docId: string) => void;
  onOpenSettings: () => void;
  fileInputRef: React.RefObject<HTMLInputElement | null>;
}

export const Sidebar: React.FC<SidebarProps> = ({
  documents,
  activeDocId,
  collapsed,
  uploading,
  uploadError,
  systemStatus,
  llmSettings,
  onToggleCollapse,
  onSelectDoc,
  onUploadFile,
  onDeleteDoc,
  onOpenSettings,
  fileInputRef,
}) => {
  const [dragActive, setDragActive] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const dragDepthRef = useRef(0);

  // Auto-dismiss pending delete confirmation after 4 seconds
  useEffect(() => {
    if (!confirmDeleteId) return;
    const timer = window.setTimeout(() => setConfirmDeleteId(null), 4000);
    return () => window.clearTimeout(timer);
  }, [confirmDeleteId]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      onUploadFile(file);
      e.target.value = '';
    }
  };

  const handleDragEnter = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    dragDepthRef.current += 1;
    setDragActive(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    dragDepthRef.current -= 1;
    if (dragDepthRef.current <= 0) {
      dragDepthRef.current = 0;
      setDragActive(false);
    }
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    dragDepthRef.current = 0;
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file && (file.type === 'application/pdf' || file.name.toLowerCase().endsWith('.pdf'))) {
      onUploadFile(file);
    }
  };

  const handleRequestDelete = (e: React.MouseEvent, docId: string) => {
    e.stopPropagation();
    setConfirmDeleteId(docId);
  };

  const handleConfirmDelete = (e: React.MouseEvent, docId: string) => {
    e.stopPropagation();
    setConfirmDeleteId(null);
    setDeletingId(docId);
    onDeleteDoc(docId);
    window.setTimeout(() => setDeletingId(null), 600);
  };

  const handleCancelDelete = (e: React.MouseEvent) => {
    e.stopPropagation();
    setConfirmDeleteId(null);
  };

  const activeModelLabel = llmSettings.model.trim()
    ? llmSettings.model.trim()
    : systemStatus.llm_mode || 'Server Default';

  if (collapsed) {
    return (
      <aside className="flex h-full w-14 shrink-0 flex-col items-center border-r border-stone-200 bg-white py-3 dark:border-zinc-800/90 dark:bg-zinc-950">
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,application/pdf"
          className="hidden"
          onChange={handleFileChange}
        />
        <button
          type="button"
          onClick={onToggleCollapse}
          className="mb-3 flex h-8 w-8 items-center justify-center rounded-lg text-stone-500 transition hover:bg-stone-100 hover:text-stone-900 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-100"
          title="Expand sidebar"
        >
          <PanelLeftOpen className="h-4 w-4" />
        </button>

        <button
          type="button"
          onClick={() => fileInputRef.current?.click()}
          disabled={uploading}
          className="mb-4 flex h-9 w-9 items-center justify-center rounded-lg bg-amber-500/15 text-amber-600 ring-1 ring-amber-500/30 transition hover:bg-amber-500/25 dark:text-amber-400"
          title="Upload PDF"
        >
          {uploading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Upload className="h-4 w-4" />}
        </button>

        <div className="flex flex-1 flex-col items-center gap-1.5 overflow-y-auto px-1">
          {documents.map((doc) => {
            const isActive = doc.doc_id === activeDocId;
            return (
              <button
                key={doc.doc_id}
                type="button"
                onClick={() => onSelectDoc(doc.doc_id)}
                title={doc.title}
                className={`flex h-9 w-9 items-center justify-center rounded-lg transition ${
                  isActive
                    ? 'bg-amber-500/15 text-amber-600 ring-1 ring-amber-500/40 dark:text-amber-400'
                    : 'text-stone-500 hover:bg-stone-100 hover:text-stone-900 dark:text-zinc-500 dark:hover:bg-zinc-900 dark:hover:text-zinc-200'
                }`}
              >
                <FileText className="h-4 w-4" />
              </button>
            );
          })}
        </div>

        <button
          type="button"
          onClick={onOpenSettings}
          className="mt-2 flex h-9 w-9 items-center justify-center rounded-lg text-stone-500 transition hover:bg-stone-100 hover:text-stone-900 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-100"
          title="Model Settings"
        >
          <SlidersHorizontal className="h-4 w-4" />
        </button>
      </aside>
    );
  }

  return (
    <aside className="flex h-full w-[264px] shrink-0 flex-col border-r border-stone-200 bg-white dark:border-zinc-800/90 dark:bg-zinc-950">
      <input
        ref={fileInputRef}
        type="file"
        accept=".pdf,application/pdf"
        className="hidden"
        onChange={handleFileChange}
      />

      {/* Brand Header */}
      <div className="flex h-12 shrink-0 items-center justify-between border-b border-stone-200 px-3.5 dark:border-zinc-800/90">
        <div className="flex items-center gap-2.5">
          <div className="relative flex h-7 w-7 items-center justify-center rounded-lg bg-gradient-to-br from-emerald-500/20 via-amber-500/20 to-amber-500/30 ring-1 ring-amber-500/40">
            <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none">
              <circle
                cx="11"
                cy="11"
                r="6.5"
                className="stroke-emerald-500 dark:stroke-emerald-400"
                strokeWidth="2"
              />
              <circle
                cx="11"
                cy="11"
                r="2.4"
                className="fill-amber-500 dark:fill-amber-400"
              />
              <path
                d="M16 16L20.5 20.5"
                className="stroke-amber-500 dark:stroke-amber-400"
                strokeWidth="2.2"
                strokeLinecap="round"
              />
            </svg>
          </div>
          <div className="leading-none">
            <span className="text-[14px] font-semibold tracking-tight text-stone-900 dark:text-zinc-100">
              CiteLens
            </span>
            <span className="ml-1.5 rounded bg-emerald-500/12 px-1 py-0.5 font-mono text-[9px] font-semibold uppercase tracking-wider text-emerald-600 dark:text-emerald-400">
              RAG
            </span>
          </div>
        </div>
        <button
          type="button"
          onClick={onToggleCollapse}
          className="rounded-md p-1.5 text-stone-400 transition hover:bg-stone-100 hover:text-stone-700 dark:text-zinc-500 dark:hover:bg-zinc-900 dark:hover:text-zinc-200"
          title="Collapse sidebar"
        >
          <PanelLeftClose className="h-4 w-4" />
        </button>
      </div>

      {/* Drag & Drop Upload Card */}
      <div className="p-3">
        <div
          role="button"
          tabIndex={0}
          onClick={() => !uploading && fileInputRef.current?.click()}
          onKeyDown={(e) => {
            if ((e.key === 'Enter' || e.key === ' ') && !uploading) {
              fileInputRef.current?.click();
            }
          }}
          onDragEnter={handleDragEnter}
          onDragLeave={handleDragLeave}
          onDragOver={handleDragOver}
          onDrop={handleDrop}
          className={`group relative flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed px-3 py-3.5 text-center transition ${
            dragActive
              ? 'border-amber-400 bg-amber-500/12 text-amber-600 dark:text-amber-300'
              : 'border-stone-300 bg-stone-50/70 hover:border-amber-500/60 hover:bg-amber-500/5 dark:border-zinc-800 dark:bg-zinc-900/50 dark:hover:border-amber-500/50 dark:hover:bg-zinc-900'
          }`}
        >
          {uploading ? (
            <>
              <Loader2 className="mb-1.5 h-4 w-4 animate-spin text-amber-500" />
              <span className="text-xs font-medium text-stone-700 dark:text-zinc-200">
                Indexing PDF & bboxes…
              </span>
            </>
          ) : (
            <>
              <div className="mb-1.5 flex h-7 w-7 items-center justify-center rounded-lg bg-amber-500/12 text-amber-600 transition group-hover:bg-amber-500/20 dark:text-amber-400">
                <Upload className="h-3.5 w-3.5" />
              </div>
              <span className="text-xs font-semibold text-stone-800 dark:text-zinc-100">
                + Upload PDF
              </span>
              <span className="mt-0.5 text-[10px] text-stone-500 dark:text-zinc-500">
                Drop file here or click to browse
              </span>
            </>
          )}
        </div>

        {uploadError && (
          <div className="mt-2 flex items-start gap-1.5 rounded-lg border border-rose-500/30 bg-rose-500/10 px-2.5 py-2 text-[11px] text-rose-600 dark:text-rose-300">
            <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span className="leading-snug">{uploadError}</span>
          </div>
        )}
      </div>

      {/* Library Section Header */}
      <div className="flex items-center justify-between px-3.5 pb-1.5 pt-0.5">
        <span className="text-[10px] font-semibold uppercase tracking-wider text-stone-400 dark:text-zinc-500">
          Document Library
        </span>
        <span className="font-mono text-[10px] text-stone-400 dark:text-zinc-500">
          {documents.length}
        </span>
      </div>

      {/* Document List */}
      <div className="flex-1 space-y-1 overflow-y-auto px-2.5 pb-3">
        {documents.length === 0 ? (
          <div className="rounded-xl border border-stone-200/70 bg-stone-50/50 px-3 py-5 text-center dark:border-zinc-800/60 dark:bg-zinc-900/30">
            <Layers className="mx-auto mb-1.5 h-4 w-4 text-stone-400 dark:text-zinc-600" />
            <p className="text-[11px] font-medium text-stone-600 dark:text-zinc-400">
              No PDFs indexed yet
            </p>
            <p className="mt-0.5 text-[10px] text-stone-400 dark:text-zinc-600">
              Upload a PDF to start cited research
            </p>
          </div>
        ) : (
          documents.map((doc) => {
            const isActive = doc.doc_id === activeDocId;
            return (
              <div
                key={doc.doc_id}
                role="button"
                tabIndex={0}
                onClick={() => onSelectDoc(doc.doc_id)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') onSelectDoc(doc.doc_id);
                }}
                className={`group relative flex cursor-pointer items-start gap-2.5 rounded-lg px-2.5 py-2 transition ${
                  isActive
                    ? 'bg-stone-100 text-stone-950 ring-1 ring-stone-200 dark:bg-zinc-900 dark:text-zinc-100 dark:ring-zinc-700/80'
                    : 'text-stone-600 hover:bg-stone-100/70 hover:text-stone-900 dark:text-zinc-400 dark:hover:bg-zinc-900/50 dark:hover:text-zinc-200'
                }`}
              >
                {isActive && (
                  <span className="absolute left-0 top-2 bottom-2 w-[3px] rounded-r-full bg-amber-500" />
                )}
                <FileText
                  className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${
                    isActive
                      ? 'text-amber-500'
                      : 'text-stone-400 group-hover:text-stone-600 dark:text-zinc-500 dark:group-hover:text-zinc-300'
                  }`}
                />
                <div className="min-w-0 flex-1">
                  <div className="truncate text-[12px] font-medium leading-snug">
                    {doc.title}
                  </div>
                  <div className="mt-0.5 flex items-center gap-1.5 font-mono text-[10px] text-stone-400 dark:text-zinc-500">
                    <span>{doc.page_count}p</span>
                    <span>·</span>
                    <span>{doc.chunk_count} chunks</span>
                  </div>
                </div>
                {confirmDeleteId === doc.doc_id ? (
                  <div
                    className="flex shrink-0 items-center gap-1"
                    onClick={(e) => e.stopPropagation()}
                  >
                    <button
                      type="button"
                      onClick={(e) => handleConfirmDelete(e, doc.doc_id)}
                      disabled={deletingId === doc.doc_id}
                      className="rounded-md bg-rose-500 px-1.5 py-0.5 text-[10px] font-semibold text-white shadow-2xs transition hover:bg-rose-600 disabled:opacity-50"
                      title="Confirm delete document and chat history"
                    >
                      Confirm?
                    </button>
                    <button
                      type="button"
                      onClick={handleCancelDelete}
                      className="rounded p-0.5 text-stone-400 transition hover:bg-stone-200/80 hover:text-stone-700 dark:text-zinc-500 dark:hover:bg-zinc-800 dark:hover:text-zinc-200"
                      title="Cancel"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </div>
                ) : (
                  <button
                    type="button"
                    onClick={(e) => handleRequestDelete(e, doc.doc_id)}
                    disabled={deletingId === doc.doc_id}
                    className="rounded p-1 text-stone-400 opacity-0 transition hover:bg-rose-500/15 hover:text-rose-500 group-hover:opacity-100 dark:text-zinc-500 dark:hover:text-rose-400"
                    title="Delete document"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>
            );
          })
        )}
      </div>

      {/* Bottom Engine Status & Settings Card */}
      <div className="shrink-0 border-t border-stone-200 p-3 dark:border-zinc-800/90">
        <div className="rounded-xl border border-stone-200 bg-stone-50/80 p-2.5 dark:border-zinc-800/90 dark:bg-zinc-900/65">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-1.5">
              <Cpu className="h-3.5 w-3.5 text-emerald-500" />
              <span className="text-[11px] font-semibold text-stone-800 dark:text-zinc-200">
                {systemStatus.retrieval_engine}
              </span>
            </div>
            <span
              className={`inline-flex items-center gap-1 rounded-full px-1.5 py-0.5 font-mono text-[9px] font-medium ${
                systemStatus.status === 'offline'
                  ? 'bg-rose-500/15 text-rose-500'
                  : 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-400'
              }`}
            >
              <CheckCircle2 className="h-2.5 w-2.5" />
              {systemStatus.status === 'offline' ? 'Offline' : 'Ready'}
            </span>
          </div>

          <div className="mt-1.5 flex items-center justify-between text-[10px] text-stone-500 dark:text-zinc-500">
            <span>LLM</span>
            <span className="max-w-[155px] truncate font-mono text-stone-700 dark:text-zinc-300">
              {activeModelLabel}
            </span>
          </div>

          <button
            type="button"
            onClick={onOpenSettings}
            className="mt-2.5 flex w-full items-center justify-center gap-1.5 rounded-lg border border-stone-200 bg-white px-2.5 py-1.5 text-[11px] font-medium text-stone-700 shadow-2xs transition hover:border-amber-500/50 hover:text-stone-950 dark:border-zinc-700/80 dark:bg-zinc-950/70 dark:text-zinc-200 dark:hover:border-amber-500/50 dark:hover:text-amber-300"
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            Model Settings
          </button>
        </div>
      </div>
    </aside>
  );
};

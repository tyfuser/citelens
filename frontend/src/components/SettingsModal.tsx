import React, { useEffect, useState } from 'react';
import {
  X,
  SlidersHorizontal,
  Eye,
  EyeOff,
  RotateCcw,
  Check,
  Copy,
  Plug,
  Terminal,
  Loader2,
} from 'lucide-react';
import type { LLMSettings, McpConfigResponse } from './types';
import { DEFAULT_LLM_SETTINGS, FALLBACK_MCP_CONFIG, fetchMcpConfig } from './api';

interface SettingsModalProps {
  open: boolean;
  settings: LLMSettings;
  onClose: () => void;
  onSave: (next: LLMSettings) => void;
}

type SettingsTab = 'model' | 'mcp';

const PRESETS: Array<{ label: string; baseUrl: string; model: string }> = [
  { label: 'Server Default', baseUrl: '', model: '' },
  { label: 'OpenAI', baseUrl: 'https://api.openai.com/v1', model: 'gpt-4o-mini' },
  { label: 'DeepSeek', baseUrl: 'https://api.deepseek.com/v1', model: 'deepseek-chat' },
  { label: 'Ollama', baseUrl: 'http://127.0.0.1:11434/v1', model: 'qwen2.5:7b' },
  { label: 'paged-infer', baseUrl: 'http://127.0.0.1:8080/v1', model: 'Qwen2.5-7B-Instruct' },
];

export const SettingsModal: React.FC<SettingsModalProps> = ({
  open,
  settings,
  onClose,
  onSave,
}) => {
  const [activeTab, setActiveTab] = useState<SettingsTab>('model');
  const [draft, setDraft] = useState<LLMSettings>(settings);
  const [showKey, setShowKey] = useState(false);

  const [mcpConfig, setMcpConfig] = useState<McpConfigResponse>(FALLBACK_MCP_CONFIG);
  const [mcpLoading, setMcpLoading] = useState(false);
  const [copiedMcp, setCopiedMcp] = useState(false);

  useEffect(() => {
    if (open) {
      setDraft(settings);
      setShowKey(false);
      setCopiedMcp(false);
    }
  }, [open, settings]);

  useEffect(() => {
    if (!open || activeTab !== 'mcp') return;
    let cancelled = false;
    setMcpLoading(true);
    void fetchMcpConfig().then((cfg) => {
      if (!cancelled) {
        setMcpConfig(cfg);
        setMcpLoading(false);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [open, activeTab]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const mcpJsonString = JSON.stringify(mcpConfig.config, null, 2);

  const handleCopyMcp = async () => {
    try {
      await navigator.clipboard.writeText(mcpJsonString);
    } catch {
      const ta = window.document.createElement('textarea');
      ta.value = mcpJsonString;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      window.document.body.appendChild(ta);
      ta.select();
      window.document.execCommand('copy');
      window.document.body.removeChild(ta);
    }
    setCopiedMcp(true);
    window.setTimeout(() => setCopiedMcp(false), 1800);
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onSave(draft);
    onClose();
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-zinc-950/65 p-4 backdrop-blur-xs"
      onClick={onClose}
    >
      <div
        className="w-full max-w-lg overflow-hidden rounded-2xl border border-stone-200 bg-white shadow-2xl dark:border-zinc-800 dark:bg-zinc-900"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Modal Header */}
        <div className="border-b border-stone-200 px-5 pt-3.5 pb-3 dark:border-zinc-800">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-amber-500/15 text-amber-600 dark:text-amber-400">
                {activeTab === 'model' ? (
                  <SlidersHorizontal className="h-3.5 w-3.5" />
                ) : (
                  <Plug className="h-3.5 w-3.5" />
                )}
              </div>
              <div>
                <h3 className="text-sm font-semibold text-stone-900 dark:text-zinc-100">
                  {activeTab === 'model'
                    ? 'Model & Retrieval Settings'
                    : 'MCP Server Integration'}
                </h3>
                <p className="text-[11px] text-stone-500 dark:text-zinc-400">
                  {activeTab === 'model'
                    ? 'Connect OpenAI, DeepSeek, Ollama, or local paged-infer endpoints'
                    : 'Plug your local CiteLens PDF library into Claude Code, Cursor, or Antigravity'}
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg p-1.5 text-stone-400 transition hover:bg-stone-100 hover:text-stone-700 dark:text-zinc-500 dark:hover:bg-zinc-800 dark:hover:text-zinc-200"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          {/* Segmented Modal Tabs */}
          <div className="mt-3 flex items-center rounded-lg border border-stone-200 bg-stone-100/80 p-0.5 dark:border-zinc-800 dark:bg-zinc-950/70">
            <button
              type="button"
              onClick={() => setActiveTab('model')}
              className={`flex flex-1 items-center justify-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                activeTab === 'model'
                  ? 'bg-white text-stone-950 shadow-2xs dark:bg-zinc-800 dark:text-zinc-100'
                  : 'text-stone-500 hover:text-stone-900 dark:text-zinc-400 dark:hover:text-zinc-200'
              }`}
            >
              <SlidersHorizontal className="h-3.5 w-3.5 text-amber-500" />
              Model Provider
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('mcp')}
              className={`flex flex-1 items-center justify-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                activeTab === 'mcp'
                  ? 'bg-white text-stone-950 shadow-2xs dark:bg-zinc-800 dark:text-zinc-100'
                  : 'text-stone-500 hover:text-stone-900 dark:text-zinc-400 dark:hover:text-zinc-200'
              }`}
            >
              <Plug className="h-3.5 w-3.5 text-emerald-500" />
              MCP Server
            </button>
          </div>
        </div>

        {activeTab === 'model' ? (
          <form onSubmit={handleSubmit} className="space-y-4 px-5 py-4">
          {/* Quick Presets */}
          <div>
            <label className="mb-1.5 block text-[11px] font-medium text-stone-600 dark:text-zinc-400">
              Quick Presets
            </label>
            <div className="flex flex-wrap gap-1.5">
              {PRESETS.map((preset) => {
                const selected =
                  draft.baseUrl === preset.baseUrl && draft.model === preset.model;
                return (
                  <button
                    key={preset.label}
                    type="button"
                    onClick={() =>
                      setDraft((prev) => ({
                        ...prev,
                        baseUrl: preset.baseUrl,
                        model: preset.model,
                      }))
                    }
                    className={`rounded-lg border px-2.5 py-1 text-[11px] font-medium transition ${
                      selected
                        ? 'border-amber-500/60 bg-amber-500/15 text-amber-700 dark:text-amber-300'
                        : 'border-stone-200 bg-stone-50 text-stone-600 hover:border-stone-300 dark:border-zinc-800 dark:bg-zinc-950/60 dark:text-zinc-400 dark:hover:border-zinc-700 dark:hover:text-zinc-200'
                    }`}
                  >
                    {preset.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Base URL */}
          <div>
            <label
              htmlFor="citelens-base-url"
              className="mb-1 block text-[11px] font-medium text-stone-700 dark:text-zinc-300"
            >
              OpenAI-Compatible Base URL
            </label>
            <input
              id="citelens-base-url"
              type="text"
              value={draft.baseUrl}
              onChange={(e) => setDraft((prev) => ({ ...prev, baseUrl: e.target.value }))}
              placeholder="Leave blank to use backend default / extractive synthesizer"
              className="w-full rounded-lg border border-stone-200 bg-stone-50 px-3 py-2 font-mono text-xs text-stone-900 placeholder:text-stone-400 focus:border-amber-500 focus:outline-none dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-100 dark:placeholder:text-zinc-600"
            />
          </div>

          {/* Model Name */}
          <div>
            <label
              htmlFor="citelens-model"
              className="mb-1 block text-[11px] font-medium text-stone-700 dark:text-zinc-300"
            >
              Model Name
            </label>
            <input
              id="citelens-model"
              type="text"
              value={draft.model}
              onChange={(e) => setDraft((prev) => ({ ...prev, model: e.target.value }))}
              placeholder="e.g. gpt-4o-mini, deepseek-chat, qwen2.5:7b"
              className="w-full rounded-lg border border-stone-200 bg-stone-50 px-3 py-2 font-mono text-xs text-stone-900 placeholder:text-stone-400 focus:border-amber-500 focus:outline-none dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-100 dark:placeholder:text-zinc-600"
            />
          </div>

          {/* API Key */}
          <div>
            <label
              htmlFor="citelens-api-key"
              className="mb-1 block text-[11px] font-medium text-stone-700 dark:text-zinc-300"
            >
              API Key <span className="font-normal text-stone-400 dark:text-zinc-500">(session-only, cleared when tab closes)</span>
            </label>
            <div className="relative">
              <input
                id="citelens-api-key"
                type={showKey ? 'text' : 'password'}
                value={draft.apiKey}
                onChange={(e) => setDraft((prev) => ({ ...prev, apiKey: e.target.value }))}
                placeholder="sk-... (optional for local Ollama / paged-infer)"
                className="w-full rounded-lg border border-stone-200 bg-stone-50 py-2 pl-3 pr-9 font-mono text-xs text-stone-900 placeholder:text-stone-400 focus:border-amber-500 focus:outline-none dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-100 dark:placeholder:text-zinc-600"
              />
              <button
                type="button"
                onClick={() => setShowKey((v) => !v)}
                className="absolute right-2.5 top-1/2 -translate-y-1/2 text-stone-400 hover:text-stone-700 dark:text-zinc-500 dark:hover:text-zinc-300"
                title={showKey ? 'Hide API key' : 'Show API key'}
              >
                {showKey ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
              </button>
            </div>
          </div>

          {/* Top-K Retrieval Slider */}
          <div>
            <div className="mb-1 flex items-center justify-between">
              <label
                htmlFor="citelens-topk"
                className="text-[11px] font-medium text-stone-700 dark:text-zinc-300"
              >
                Retrieved Evidence Chunks (Top-K)
              </label>
              <span className="rounded bg-stone-100 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-amber-600 dark:bg-zinc-800 dark:text-amber-400">
                {draft.topK} chunks
              </span>
            </div>
            <input
              id="citelens-topk"
              type="range"
              min={2}
              max={12}
              step={1}
              value={draft.topK}
              onChange={(e) => setDraft((prev) => ({ ...prev, topK: Number(e.target.value) }))}
              className="w-full accent-amber-500"
            />
          </div>

          {/* Footer Actions */}
          <div className="flex items-center justify-between border-t border-stone-200 pt-3.5 dark:border-zinc-800">
            <button
              type="button"
              onClick={() => setDraft({ ...DEFAULT_LLM_SETTINGS })}
              className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium text-stone-500 transition hover:bg-stone-100 hover:text-stone-800 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-200"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset Defaults
            </button>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={onClose}
                className="rounded-lg border border-stone-200 px-3 py-1.5 text-xs font-medium text-stone-700 transition hover:bg-stone-100 dark:border-zinc-700 dark:text-zinc-300 dark:hover:bg-zinc-800"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500 px-3.5 py-1.5 text-xs font-semibold text-zinc-950 shadow-xs transition hover:bg-amber-400"
              >
                <Check className="h-3.5 w-3.5" />
                Save Settings
              </button>
            </div>
          </div>
        </form>
        ) : (
          <div className="space-y-4 px-5 py-4">
            {/* Compatible Clients Banner */}
            <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/[0.06] px-3.5 py-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-emerald-800 dark:text-emerald-300">
                  1-Click Agent MCP Config
                </span>
                <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] font-medium text-emerald-700 dark:text-emerald-300">
                  {mcpConfig.transport ?? 'stdio'}
                </span>
              </div>
              <p className="mt-1 text-[11px] leading-relaxed text-stone-600 dark:text-zinc-400">
                Paste this JSON into your{' '}
                <span className="font-medium text-stone-800 dark:text-zinc-200">Claude Code</span>,{' '}
                <span className="font-medium text-stone-800 dark:text-zinc-200">Cursor</span>, or{' '}
                <span className="font-medium text-stone-800 dark:text-zinc-200">Antigravity</span>{' '}
                MCP configuration to query your local PDF library with verifiable citations.
              </p>
            </div>

            {/* Copyable JSON Block */}
            <div className="overflow-hidden rounded-xl border border-stone-200 bg-stone-950 dark:border-zinc-800">
              <div className="flex items-center justify-between border-b border-zinc-800 bg-zinc-900/90 px-3 py-1.5">
                <span className="inline-flex items-center gap-1.5 font-mono text-[10.5px] text-zinc-400">
                  <Terminal className="h-3 w-3 text-amber-400" />
                  mcp_config.json
                </span>
                <button
                  type="button"
                  onClick={() => void handleCopyMcp()}
                  className="inline-flex items-center gap-1 rounded-md bg-zinc-800 px-2 py-1 text-[10.5px] font-medium text-zinc-200 transition hover:bg-amber-500 hover:text-zinc-950"
                >
                  {copiedMcp ? (
                    <>
                      <Check className="h-3 w-3 text-emerald-400" />
                      <span>Copied!</span>
                    </>
                  ) : (
                    <>
                      <Copy className="h-3 w-3" />
                      <span>Copy Config</span>
                    </>
                  )}
                </button>
              </div>
              <div className="relative max-h-[210px] overflow-auto p-3">
                {mcpLoading ? (
                  <div className="flex items-center gap-2 py-6 text-xs text-zinc-400">
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-amber-400" />
                    <span>Loading MCP server configuration…</span>
                  </div>
                ) : (
                  <pre className="font-mono text-[11.5px] leading-relaxed text-zinc-200">
                    <code>{mcpJsonString}</code>
                  </pre>
                )}
              </div>
            </div>

            {/* Exposed MCP Tools */}
            {mcpConfig.tools && mcpConfig.tools.length > 0 && (
              <div>
                <span className="mb-1.5 block text-[10.5px] font-semibold uppercase tracking-wider text-stone-400 dark:text-zinc-500">
                  Exposed MCP Tools ({mcpConfig.tools.length})
                </span>
                <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                  {mcpConfig.tools.map((tool) => (
                    <div
                      key={tool.name}
                      className="rounded-lg border border-stone-200/80 bg-stone-50/70 px-2.5 py-1.5 dark:border-zinc-800 dark:bg-zinc-950/60"
                    >
                      <div className="font-mono text-[11px] font-semibold text-amber-700 dark:text-amber-400">
                        {tool.name}
                      </div>
                      {tool.description && (
                        <p className="mt-0.5 line-clamp-2 text-[10px] leading-snug text-stone-500 dark:text-zinc-400">
                          {tool.description}
                        </p>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Footer Actions */}
            <div className="flex items-center justify-end border-t border-stone-200 pt-3.5 dark:border-zinc-800">
              <button
                type="button"
                onClick={onClose}
                className="rounded-lg bg-stone-900 px-3.5 py-1.5 text-xs font-semibold text-stone-50 transition hover:bg-stone-800 dark:bg-zinc-100 dark:text-zinc-950 dark:hover:bg-zinc-200"
              >
                Done
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

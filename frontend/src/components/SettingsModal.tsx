import React, { useEffect, useState } from 'react';
import { X, SlidersHorizontal, Eye, EyeOff, RotateCcw, Check } from 'lucide-react';
import type { LLMSettings } from './types';
import { DEFAULT_LLM_SETTINGS } from './api';

interface SettingsModalProps {
  open: boolean;
  settings: LLMSettings;
  onClose: () => void;
  onSave: (next: LLMSettings) => void;
}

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
  const [draft, setDraft] = useState<LLMSettings>(settings);
  const [showKey, setShowKey] = useState(false);

  useEffect(() => {
    if (open) {
      setDraft(settings);
      setShowKey(false);
    }
  }, [open, settings]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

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
        <div className="flex items-center justify-between border-b border-stone-200 px-5 py-3.5 dark:border-zinc-800">
          <div className="flex items-center gap-2.5">
            <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-amber-500/15 text-amber-600 dark:text-amber-400">
              <SlidersHorizontal className="h-3.5 w-3.5" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-stone-900 dark:text-zinc-100">
                Model & Retrieval Settings
              </h3>
              <p className="text-[11px] text-stone-500 dark:text-zinc-400">
                Connect OpenAI, DeepSeek, Ollama, or local paged-infer endpoints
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
              API Key <span className="font-normal text-stone-400 dark:text-zinc-500">(stored locally in browser)</span>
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
      </div>
    </div>
  );
};

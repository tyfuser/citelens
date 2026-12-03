import React, { useEffect, useState } from 'react';
import {
  FileSpreadsheet,
  Layers,
  ListTree,
  Sparkles,
  Loader2,
  RefreshCw,
  ChevronLeft,
  ChevronRight,
  MapPin,
  RotateCw,
  AlertCircle,
} from 'lucide-react';
import type {
  DocumentInfo,
  LLMSettings,
  NormalizedBBox,
  StudioFlashcard,
  StudioMode,
  StudioOutlineResult,
  StudioSummaryResult,
} from './types';
import { generateStudioArtifact } from './api';

interface StudioPaneProps {
  document: DocumentInfo | null;
  llmSettings: LLMSettings;
  onJumpToSource: (page: number, chunkId?: number, bbox?: NormalizedBBox) => void;
}

interface StudioCache {
  summary?: StudioSummaryResult;
  flashcards?: StudioFlashcard[];
  outline?: StudioOutlineResult;
}

const MODE_CARDS: Array<{
  mode: StudioMode;
  title: string;
  subtitle: string;
  icon: React.FC<{ className?: string }>;
}> = [
  {
    mode: 'summary',
    title: 'Executive Summary',
    subtitle: 'Cited brief & takeaways',
    icon: FileSpreadsheet,
  },
  {
    mode: 'flashcards',
    title: 'Study Flashcards',
    subtitle: '3D flip deck w/ sources',
    icon: Layers,
  },
  {
    mode: 'outline',
    title: 'Structured Outline',
    subtitle: 'Section-by-section map',
    icon: ListTree,
  },
];

export const StudioPane: React.FC<StudioPaneProps> = ({
  document: activeDoc,
  llmSettings,
  onJumpToSource,
}) => {
  const [activeMode, setActiveMode] = useState<StudioMode | null>(null);
  const [cacheByDoc, setCacheByDoc] = useState<Record<string, StudioCache>>({});
  const [loadingMode, setLoadingMode] = useState<StudioMode | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Flashcard deck state
  const [cardIndex, setCardIndex] = useState(0);
  const [flipped, setFlipped] = useState(false);

  const docCache = activeDoc ? cacheByDoc[activeDoc.doc_id] ?? {} : {};

  useEffect(() => {
    setError(null);
    setCardIndex(0);
    setFlipped(false);
  }, [activeDoc?.doc_id]);

  const handleGenerate = async (mode: StudioMode, force = false) => {
    if (!activeDoc) return;
    setActiveMode(mode);
    setError(null);
    setFlipped(false);
    setCardIndex(0);

    if (!force && docCache[mode]) {
      return;
    }

    try {
      setLoadingMode(mode);
      const result = await generateStudioArtifact(activeDoc.doc_id, mode, llmSettings);
      setCacheByDoc((prev) => ({
        ...prev,
        [activeDoc.doc_id]: {
          ...(prev[activeDoc.doc_id] ?? {}),
          [mode]: result,
        },
      }));
    } catch (err) {
      setError((err as Error)?.message || 'Failed to generate study material');
    } finally {
      setLoadingMode(null);
    }
  };

  if (!activeDoc) {
    return (
      <div className="flex h-full flex-col items-center justify-center px-6 text-center">
        <Sparkles className="mb-2.5 h-6 w-6 text-amber-500/70" />
        <p className="text-xs font-medium text-stone-700 dark:text-zinc-300">
          Select a PDF to unlock Study Studio
        </p>
        <p className="mt-1 text-[11px] text-stone-400 dark:text-zinc-500">
          Generate cited executive summaries, interactive flashcards, and structured outlines.
        </p>
      </div>
    );
  }

  const summary = docCache.summary;
  const flashcards = docCache.flashcards;
  const outline = docCache.outline;

  const activeCard =
    flashcards && flashcards.length > 0
      ? flashcards[Math.min(cardIndex, flashcards.length - 1)]
      : null;

  return (
    <div className="flex h-full min-h-0 flex-col">
      {/* Top 3 1-Click Generator Cards */}
      <div className="shrink-0 border-b border-stone-200 p-3 dark:border-zinc-800/90">
        <div className="grid grid-cols-3 gap-2">
          {MODE_CARDS.map((card) => {
            const Icon = card.icon;
            const isSelected = activeMode === card.mode;
            const isLoading = loadingMode === card.mode;
            const hasCached = Boolean(docCache[card.mode]);
            return (
              <button
                key={card.mode}
                type="button"
                onClick={() => void handleGenerate(card.mode, false)}
                disabled={loadingMode !== null}
                className={`group relative flex flex-col items-start rounded-xl border p-2.5 text-left transition ${
                  isSelected
                    ? 'border-amber-500/60 bg-amber-500/10 ring-1 ring-amber-500/20'
                    : 'border-stone-200 bg-stone-50/70 hover:border-amber-500/45 hover:bg-amber-500/5 dark:border-zinc-800 dark:bg-zinc-900/60 dark:hover:border-amber-500/40'
                }`}
              >
                <div className="mb-1.5 flex w-full items-center justify-between">
                  <div
                    className={`flex h-6 w-6 items-center justify-center rounded-md ${
                      isSelected
                        ? 'bg-amber-500 text-zinc-950'
                        : 'bg-stone-200/80 text-stone-600 group-hover:bg-amber-500/20 group-hover:text-amber-600 dark:bg-zinc-800 dark:text-zinc-300 dark:group-hover:text-amber-400'
                    }`}
                  >
                    {isLoading ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Icon className="h-3.5 w-3.5" />
                    )}
                  </div>
                  {hasCached && !isLoading && (
                    <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" title="Generated" />
                  )}
                </div>
                <span className="text-[11px] font-semibold leading-tight text-stone-900 dark:text-zinc-100">
                  {card.title}
                </span>
                <span className="mt-0.5 text-[9.5px] leading-tight text-stone-500 dark:text-zinc-500">
                  {card.subtitle}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Studio Content Area */}
      <div className="flex-1 overflow-y-auto px-4 py-4">
        {!activeMode && (
          <div className="flex h-full flex-col items-center justify-center text-center">
            <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-2xl border border-stone-200 bg-stone-50 dark:border-zinc-800 dark:bg-zinc-900">
              <Sparkles className="h-5 w-5 text-amber-500" />
            </div>
            <h4 className="text-xs font-semibold text-stone-800 dark:text-zinc-200">
              One-Click Grounded Study Artifacts
            </h4>
            <p className="mt-1 max-w-xs text-[11px] leading-relaxed text-stone-500 dark:text-zinc-400">
              Choose a studio mode above to distill{' '}
              <span className="font-medium text-stone-700 dark:text-zinc-200">
                {activeDoc.title}
              </span>{' '}
              with exact page & bounding-box citations.
            </p>
          </div>
        )}

        {loadingMode && (
          <div className="flex flex-col items-center justify-center py-14 text-center">
            <Loader2 className="mb-3 h-6 w-6 animate-spin text-amber-500" />
            <p className="text-xs font-medium text-stone-700 dark:text-zinc-300">
              Synthesizing {loadingMode} with source citations…
            </p>
            <p className="mt-1 text-[11px] text-stone-400 dark:text-zinc-500">
              Mapping key passages to PDF bounding boxes
            </p>
          </div>
        )}

        {error && !loadingMode && (
          <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3.5 text-xs text-rose-600 dark:text-rose-300">
            <div className="flex items-start gap-2">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <div className="flex-1">
                <p className="font-medium">Generation failed</p>
                <p className="mt-0.5 text-[11px] opacity-90">{error}</p>
              </div>
            </div>
          </div>
        )}

        {/* EXECUTIVE SUMMARY VIEW */}
        {activeMode === 'summary' && summary && !loadingMode && (
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold tracking-tight text-stone-900 dark:text-zinc-100">
                {summary.title || 'Executive Summary'}
              </h3>
              <button
                type="button"
                onClick={() => void handleGenerate('summary', true)}
                className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-[10px] font-medium text-stone-500 transition hover:bg-stone-100 hover:text-stone-800 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-200"
              >
                <RefreshCw className="h-3 w-3" />
                Regenerate
              </button>
            </div>

            {summary.overview && (
              <div className="rounded-xl border border-stone-200 bg-stone-50/80 p-3.5 text-xs leading-relaxed text-stone-700 dark:border-zinc-800 dark:bg-zinc-900/70 dark:text-zinc-300">
                {summary.overview}
              </div>
            )}

            <div className="space-y-2">
              <span className="block text-[10px] font-semibold uppercase tracking-wider text-stone-400 dark:text-zinc-500">
                Key Takeaways ({summary.key_takeaways.length})
              </span>
              {summary.key_takeaways.map((item, idx) => (
                <div
                  key={idx}
                  className="rounded-xl border border-stone-200/90 bg-white p-3 transition hover:border-amber-500/45 dark:border-zinc-800/90 dark:bg-zinc-900/65"
                >
                  <p className="text-xs leading-relaxed text-stone-800 dark:text-zinc-200">
                    {item.text}
                  </p>
                  <div className="mt-2 flex items-center justify-end">
                    <button
                      type="button"
                      onClick={() => onJumpToSource(item.page, item.chunk_id, item.bbox)}
                      className="inline-flex items-center gap-1 rounded-md border border-amber-500/35 bg-amber-500/12 px-2 py-0.5 font-mono text-[10px] font-semibold text-amber-700 transition hover:bg-amber-500 hover:text-zinc-950 dark:text-amber-300 dark:hover:text-zinc-950"
                    >
                      <MapPin className="h-2.5 w-2.5" />
                      p.{item.page} · #{item.chunk_id}
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* STUDY FLASHCARDS VIEW */}
        {activeMode === 'flashcards' && flashcards && !loadingMode && (
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <h3 className="text-sm font-semibold tracking-tight text-stone-900 dark:text-zinc-100">
                  Study Flashcards
                </h3>
                <span className="rounded-full bg-stone-100 px-2 py-0.5 font-mono text-[10px] font-medium text-stone-600 dark:bg-zinc-800 dark:text-zinc-300">
                  {flashcards.length > 0 ? `${cardIndex + 1} / ${flashcards.length}` : '0'}
                </span>
              </div>
              <button
                type="button"
                onClick={() => void handleGenerate('flashcards', true)}
                className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-[10px] font-medium text-stone-500 transition hover:bg-stone-100 hover:text-stone-800 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-200"
              >
                <RefreshCw className="h-3 w-3" />
                Regenerate
              </button>
            </div>

            {activeCard ? (
              <>
                {/* 3D Flip Card */}
                <div
                  role="button"
                  tabIndex={0}
                  onClick={() => setFlipped((f) => !f)}
                  onKeyDown={(e) => {
                    if (e.key === ' ' || e.key === 'Enter') {
                      e.preventDefault();
                      setFlipped((f) => !f);
                    }
                  }}
                  className="perspective-1000 h-[250px] w-full cursor-pointer select-none"
                >
                  <div
                    className={`transform-style-3d relative h-full w-full transition-transform duration-500 ${
                      flipped ? 'rotate-y-180' : ''
                    }`}
                  >
                    {/* Front Face */}
                    <div className="backface-hidden absolute inset-0 flex flex-col justify-between rounded-2xl border border-stone-200 bg-gradient-to-br from-white to-stone-50 p-5 shadow-md dark:border-zinc-700/80 dark:from-zinc-900 dark:to-zinc-950">
                      <div className="flex items-center justify-between">
                        <span className="rounded-md bg-amber-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-amber-700 dark:text-amber-300">
                          {activeCard.tag || 'Question'}
                        </span>
                        <span className="inline-flex items-center gap-1 text-[10px] text-stone-400 dark:text-zinc-500">
                          <RotateCw className="h-3 w-3" />
                          Click to flip
                        </span>
                      </div>

                      <p className="my-auto text-center text-sm font-semibold leading-relaxed text-stone-900 dark:text-zinc-100">
                        {activeCard.front}
                      </p>

                      <div className="flex items-center justify-between text-[10px] text-stone-400 dark:text-zinc-500">
                        <span>Card {cardIndex + 1}</span>
                        <span className="font-mono">
                          Source: p.{activeCard.page} · #{activeCard.chunk_id}
                        </span>
                      </div>
                    </div>

                    {/* Back Face */}
                    <div className="backface-hidden rotate-y-180 absolute inset-0 flex flex-col justify-between rounded-2xl border border-emerald-500/40 bg-gradient-to-br from-emerald-500/10 via-white to-stone-50 p-5 shadow-md dark:border-emerald-500/35 dark:from-emerald-950/40 dark:via-zinc-900 dark:to-zinc-950">
                      <div className="flex items-center justify-between">
                        <span className="rounded-md bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-emerald-700 dark:text-emerald-300">
                          Answer
                        </span>
                        <span className="inline-flex items-center gap-1 text-[10px] text-stone-400 dark:text-zinc-500">
                          <RotateCw className="h-3 w-3" />
                          Click to flip back
                        </span>
                      </div>

                      <p className="my-auto overflow-y-auto text-center text-xs leading-relaxed text-stone-800 dark:text-zinc-200">
                        {activeCard.back}
                      </p>

                      <div className="flex items-center justify-center">
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onJumpToSource(activeCard.page, activeCard.chunk_id, activeCard.bbox);
                          }}
                          className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500 px-3 py-1.5 text-[11px] font-semibold text-zinc-950 shadow-xs transition hover:bg-amber-400"
                        >
                          <MapPin className="h-3 w-3" />
                          Jump to PDF source (p.{activeCard.page} · #{activeCard.chunk_id})
                        </button>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Deck Controls */}
                <div className="flex items-center justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      setFlipped(false);
                      setCardIndex((i) => Math.max(0, i - 1));
                    }}
                    disabled={cardIndex === 0}
                    className="inline-flex items-center gap-1 rounded-lg border border-stone-200 bg-white px-3 py-1.5 text-xs font-medium text-stone-700 transition hover:bg-stone-50 disabled:opacity-40 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300 dark:hover:bg-zinc-800"
                  >
                    <ChevronLeft className="h-3.5 w-3.5" />
                    Prev
                  </button>

                  <button
                    type="button"
                    onClick={() =>
                      onJumpToSource(activeCard.page, activeCard.chunk_id, activeCard.bbox)
                    }
                    className="inline-flex items-center gap-1 rounded-lg border border-amber-500/40 bg-amber-500/10 px-2.5 py-1.5 font-mono text-[11px] font-semibold text-amber-700 transition hover:bg-amber-500 hover:text-zinc-950 dark:text-amber-300 dark:hover:text-zinc-950"
                  >
                    <MapPin className="h-3 w-3" />
                    Jump to PDF source
                  </button>

                  <button
                    type="button"
                    onClick={() => {
                      setFlipped(false);
                      setCardIndex((i) => Math.min(flashcards.length - 1, i + 1));
                    }}
                    disabled={cardIndex >= flashcards.length - 1}
                    className="inline-flex items-center gap-1 rounded-lg border border-stone-200 bg-white px-3 py-1.5 text-xs font-medium text-stone-700 transition hover:bg-stone-50 disabled:opacity-40 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300 dark:hover:bg-zinc-800"
                  >
                    Next
                    <ChevronRight className="h-3.5 w-3.5" />
                  </button>
                </div>
              </>
            ) : (
              <p className="text-center text-xs text-stone-500 dark:text-zinc-400">
                No flashcards generated for this document.
              </p>
            )}
          </div>
        )}

        {/* STRUCTURED OUTLINE VIEW */}
        {activeMode === 'outline' && outline && !loadingMode && (
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold tracking-tight text-stone-900 dark:text-zinc-100">
                {outline.title || 'Structured Outline'}
              </h3>
              <button
                type="button"
                onClick={() => void handleGenerate('outline', true)}
                className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-[10px] font-medium text-stone-500 transition hover:bg-stone-100 hover:text-stone-800 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-200"
              >
                <RefreshCw className="h-3 w-3" />
                Regenerate
              </button>
            </div>

            <div className="space-y-3">
              {outline.sections.map((section, sIdx) => (
                <div
                  key={sIdx}
                  className="rounded-xl border border-stone-200 bg-white p-3 dark:border-zinc-800/90 dark:bg-zinc-900/65"
                >
                  <div className="mb-2 flex items-center justify-between gap-2">
                    <h4 className="text-xs font-semibold text-stone-900 dark:text-zinc-100">
                      {section.heading}
                    </h4>
                    <button
                      type="button"
                      onClick={() =>
                        onJumpToSource(section.page, section.chunk_id, section.bbox)
                      }
                      className="shrink-0 rounded bg-stone-100 px-1.5 py-0.5 font-mono text-[10px] font-medium text-stone-600 transition hover:bg-amber-500/20 hover:text-amber-700 dark:bg-zinc-800 dark:text-zinc-400 dark:hover:text-amber-300"
                    >
                      p.{section.page}
                    </button>
                  </div>
                  <ul className="space-y-1.5">
                    {section.bullets.map((bullet, bIdx) => (
                      <li
                        key={bIdx}
                        className="flex items-start justify-between gap-2 text-[11.5px] leading-relaxed text-stone-700 dark:text-zinc-300"
                      >
                        <span className="flex items-start gap-1.5">
                          <span className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-amber-500" />
                          <span>{bullet.text}</span>
                        </span>
                        <button
                          type="button"
                          onClick={() =>
                            onJumpToSource(bullet.page, bullet.chunk_id, bullet.bbox)
                          }
                          className="mt-0.5 shrink-0 rounded border border-amber-500/35 bg-amber-500/10 px-1.5 py-0.2 font-mono text-[9.5px] font-semibold text-amber-700 transition hover:bg-amber-500 hover:text-zinc-950 dark:text-amber-300 dark:hover:text-zinc-950"
                        >
                          p.{bullet.page} · #{bullet.chunk_id}
                        </button>
                      </li>
                    ))}
                  </ul>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

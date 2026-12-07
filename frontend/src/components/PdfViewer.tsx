import React, { useEffect, useRef, useState, useCallback } from 'react';
import * as pdfjsLib from 'pdfjs-dist';
import pdfWorkerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url';
import {
  ChevronLeft,
  ChevronRight,
  ZoomIn,
  ZoomOut,
  Maximize2,
  Sparkles,
  X,
  FileText,
  Eye,
  EyeOff,
  Loader2,
  AlertCircle,
  Upload,
} from 'lucide-react';
import type { DocumentInfo, HighlightTarget } from './types';
import { getPdfUrl } from './api';

pdfjsLib.GlobalWorkerOptions.workerSrc = pdfWorkerUrl;

interface PdfViewerProps {
  document: DocumentInfo | null;
  activeHighlight: HighlightTarget | null;
  onClearHighlight: () => void;
  onRequestUpload: () => void;
}

interface PdfPageCanvasProps {
  pdfDoc: pdfjsLib.PDFDocumentProxy;
  pageNumber: number;
  scale: number;
  shouldRender: boolean;
  defaultPageSize: { width: number; height: number };
  highlight: HighlightTarget | null;
  showHighlight: boolean;
  registerPageEl: (page: number, el: HTMLDivElement | null) => void;
}

const PdfPageCanvas: React.FC<PdfPageCanvasProps> = ({
  pdfDoc,
  pageNumber,
  scale,
  shouldRender,
  defaultPageSize,
  highlight,
  showHighlight,
  registerPageEl,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [baseDims, setBaseDims] = useState<{ width: number; height: number } | null>(null);
  const [rendering, setRendering] = useState(false);

  useEffect(() => {
    if (!shouldRender) {
      setRendering(false);
      return;
    }

    let cancelled = false;
    let renderTask: pdfjsLib.RenderTask | null = null;

    const renderPage = async () => {
      try {
        setRendering(true);
        const page = await pdfDoc.getPage(pageNumber);
        if (cancelled) return;

        const baseViewport = page.getViewport({ scale: 1 });
        setBaseDims({ width: baseViewport.width, height: baseViewport.height });

        const viewport = page.getViewport({ scale });
        const dpr = Math.min(window.devicePixelRatio || 1, 2.5);

        const canvas = canvasRef.current;
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        if (!ctx) return;

        canvas.width = Math.floor(viewport.width * dpr);
        canvas.height = Math.floor(viewport.height * dpr);
        canvas.style.width = `${viewport.width}px`;
        canvas.style.height = `${viewport.height}px`;

        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

        renderTask = page.render({
          canvasContext: ctx,
          viewport,
          canvas,
        });
        await renderTask.promise;
        if (!cancelled) setRendering(false);
      } catch (err) {
        if (!cancelled && (err as Error)?.name !== 'RenderingCancelledException') {
          setRendering(false);
        }
      }
    };

    void renderPage();

    return () => {
      cancelled = true;
      if (renderTask) {
        try {
          renderTask.cancel();
        } catch {
          // ignore
        }
      }
    };
  }, [pdfDoc, pageNumber, scale, shouldRender]);

  const effectiveBase = baseDims ?? defaultPageSize;
  const pageWidth = effectiveBase.width * scale;
  const pageHeight = effectiveBase.height * scale;

  const isHighlightedPage =
    showHighlight && highlight !== null && highlight.page === pageNumber;

  const [x0, y0, x1, y1] = isHighlightedPage ? highlight.bbox : [0, 0, 0, 0];
  const boxLeft = `${Math.max(0, x0 - 0.006) * 100}%`;
  const boxTop = `${Math.max(0, y0 - 0.005) * 100}%`;
  const boxWidth = `${Math.min(100, Math.max(4, (x1 - x0 + 0.012) * 100))}%`;
  const boxHeight = `${Math.min(100, Math.max(2.2, (y1 - y0 + 0.01) * 100))}%`;
  const placeBadgeBelow = y0 < 0.06;

  return (
    <div
      ref={(el) => registerPageEl(pageNumber, el)}
      data-page-number={pageNumber}
      className="relative mx-auto mb-5 rounded-lg bg-white shadow-[0_8px_30px_rgba(0,0,0,0.28)] dark:shadow-[0_12px_38px_rgba(0,0,0,0.65)] ring-1 ring-zinc-300/80 dark:ring-zinc-800 overflow-hidden transition-shadow"
      style={{ width: pageWidth, height: pageHeight }}
    >
      {shouldRender ? (
        <canvas ref={canvasRef} className="block" />
      ) : (
        <div className="flex h-full w-full items-center justify-center bg-stone-50/90 dark:bg-zinc-900/50">
          <span className="font-mono text-[11px] text-stone-400 dark:text-zinc-600">
            Page {pageNumber}
          </span>
        </div>
      )}

      {shouldRender && rendering && (
        <div className="absolute inset-0 flex items-center justify-center bg-zinc-100/80 dark:bg-zinc-900/70 backdrop-blur-[1px]">
          <Loader2 className="h-5 w-5 animate-spin text-amber-500" />
        </div>
      )}

      {/* Subtle page badge in bottom-right corner */}
      <div className="pointer-events-none absolute bottom-2.5 right-3 rounded-md bg-zinc-950/65 px-2 py-0.5 font-mono text-[10px] font-medium text-zinc-200 backdrop-blur-sm">
        p.{pageNumber}
      </div>

      {/* Signature Interactive Bounding-Box Highlight Overlay */}
      {isHighlightedPage && highlight && (
        <div className="pointer-events-none absolute inset-0">
          <div
            key={highlight.nonce}
            className="bbox-highlight-active absolute rounded-[4px] border-2 border-amber-400 bg-amber-400/22"
            style={{
              left: boxLeft,
              top: boxTop,
              width: boxWidth,
              height: boxHeight,
            }}
          >
            <div
              className={`absolute left-0 flex items-center gap-1 whitespace-nowrap rounded-md bg-amber-500 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-zinc-950 shadow-md ${
                placeBadgeBelow ? '-bottom-6' : '-top-6'
              }`}
            >
              <Sparkles className="h-2.5 w-2.5" />
              <span>
                {highlight.label ??
                  (highlight.chunk_id
                    ? `p.${highlight.page} · #${highlight.chunk_id}`
                    : `p.${highlight.page}`)}
              </span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export const PdfViewer: React.FC<PdfViewerProps> = ({
  document: activeDoc,
  activeHighlight,
  onClearHighlight,
  onRequestUpload,
}) => {
  const [pdfDoc, setPdfDoc] = useState<pdfjsLib.PDFDocumentProxy | null>(null);
  const [numPages, setNumPages] = useState(0);
  const [currentPage, setCurrentPage] = useState(1);
  const [scale, setScale] = useState(1.0);
  const [defaultPageSize, setDefaultPageSize] = useState<{ width: number; height: number }>({
    width: 612,
    height: 792,
  });
  const [nearPages, setNearPages] = useState<Set<number>>(() => new Set([1, 2, 3]));
  const [showHighlight, setShowHighlight] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const pageElementsRef = useRef<Map<number, HTMLDivElement>>(new Map());

  const registerPageEl = useCallback((page: number, el: HTMLDivElement | null) => {
    if (el) {
      pageElementsRef.current.set(page, el);
    } else {
      pageElementsRef.current.delete(page);
    }
  }, []);

  const computeFitWidthScale = useCallback((pageWidth: number) => {
    const container = scrollContainerRef.current;
    if (!container || !pageWidth) return 1.0;
    // Account for px-6 (48px) padding plus slight margin so there is zero horizontal overflow
    const availableWidth = Math.max(240, container.clientWidth - 56);
    const raw = availableWidth / pageWidth;
    return Math.max(0.5, Math.min(2.0, Math.floor(raw * 100) / 100));
  }, []);

  // Load PDF document via pdfjs-dist when activeDoc changes
  useEffect(() => {
    let cancelled = false;
    let loadingTask: pdfjsLib.PDFDocumentLoadingTask | null = null;
    let loadedDoc: pdfjsLib.PDFDocumentProxy | null = null;

    if (!activeDoc) {
      setPdfDoc(null);
      setNumPages(0);
      setCurrentPage(1);
      setError(null);
      return;
    }

    const load = async () => {
      try {
        setLoading(true);
        setError(null);
        setPdfDoc(null);
        pageElementsRef.current.clear();

        const url = getPdfUrl(activeDoc.doc_id);
        loadingTask = pdfjsLib.getDocument({ url, withCredentials: false });
        loadedDoc = await loadingTask.promise;
        if (cancelled) {
          void loadedDoc.destroy();
          return;
        }

        const firstPage = await loadedDoc.getPage(1);
        if (cancelled) {
          void loadedDoc.destroy();
          return;
        }
        const baseViewport = firstPage.getViewport({ scale: 1 });
        const pageSize = { width: baseViewport.width, height: baseViewport.height };

        setDefaultPageSize(pageSize);
        setScale(computeFitWidthScale(pageSize.width));
        setPdfDoc(loadedDoc);
        setNumPages(loadedDoc.numPages);
        setCurrentPage(1);
        setNearPages(new Set([1, 2, 3].filter((p) => p <= loadedDoc!.numPages)));
        setLoading(false);
      } catch (err) {
        if (!cancelled) {
          setError((err as Error)?.message || 'Failed to render PDF document');
          setLoading(false);
        }
      }
    };

    void load();

    return () => {
      cancelled = true;
      if (loadingTask) {
        void loadingTask.destroy();
      }
      if (loadedDoc) {
        void loadedDoc.destroy();
      }
    };
  }, [activeDoc, computeFitWidthScale]);

  // Track visible page on scroll
  useEffect(() => {
    const container = scrollContainerRef.current;
    if (!container || numPages === 0 || !pdfDoc) return;

    const observer = new IntersectionObserver(
      (entries) => {
        let bestPage = 0;
        let bestRatio = 0;
        for (const entry of entries) {
          if (entry.isIntersecting && entry.intersectionRatio > bestRatio) {
            const p = Number((entry.target as HTMLElement).dataset.pageNumber);
            if (p) {
              bestRatio = entry.intersectionRatio;
              bestPage = p;
            }
          }
        }
        if (bestRatio > 0 && bestPage > 0) {
          setCurrentPage(bestPage);
        }
      },
      {
        root: container,
        threshold: [0.25, 0.5, 0.75],
      },
    );

    pageElementsRef.current.forEach((el) => observer.observe(el));
    return () => observer.disconnect();
  }, [numPages, pdfDoc, scale]);

  // Lazy page rendering observer (only render pages within 600px of viewport)
  useEffect(() => {
    const container = scrollContainerRef.current;
    if (!container || numPages === 0 || !pdfDoc) return;

    const lazyObserver = new IntersectionObserver(
      (entries) => {
        setNearPages((prev) => {
          let changed = false;
          const next = new Set(prev);
          for (const entry of entries) {
            const p = Number((entry.target as HTMLElement).dataset.pageNumber);
            if (!p) continue;
            if (entry.isIntersecting) {
              if (!next.has(p)) {
                next.add(p);
                changed = true;
              }
            } else if (next.has(p)) {
              next.delete(p);
              changed = true;
            }
          }
          return changed ? next : prev;
        });
      },
      {
        root: container,
        rootMargin: '600px 0px',
        threshold: 0.01,
      },
    );

    pageElementsRef.current.forEach((el) => lazyObserver.observe(el));
    return () => lazyObserver.disconnect();
  }, [numPages, pdfDoc, scale]);

  const scrollToPage = useCallback((page: number, yFraction?: number) => {
    const clamped = Math.max(1, Math.min(numPages || 1, page));
    setCurrentPage(clamped);
    setNearPages((prev) => {
      const next = new Set(prev);
      next.add(clamped);
      if (clamped > 1) next.add(clamped - 1);
      if (clamped < numPages) next.add(clamped + 1);
      return next;
    });
    const el = pageElementsRef.current.get(clamped);
    const container = scrollContainerRef.current;
    if (!el || !container) return;

    if (typeof yFraction === 'number') {
      const targetOffsetTop = el.offsetTop + el.offsetHeight * yFraction - container.clientHeight * 0.35;
      container.scrollTo({
        top: Math.max(0, targetOffsetTop),
        behavior: 'smooth',
      });
    } else {
      el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }, [numPages]);

  // Smoothly jump to active highlight bbox when citation is clicked (re-triggers on nonce or after cross-doc PDF load)
  useEffect(() => {
    if (!activeHighlight || !activeDoc || !pdfDoc || activeHighlight.doc_id !== activeDoc.doc_id) return;
    setShowHighlight(true);
    const yMid = (activeHighlight.bbox[1] + activeHighlight.bbox[3]) / 2;
    let innerRafId = 0;
    const rafId = window.requestAnimationFrame(() => {
      innerRafId = window.requestAnimationFrame(() => {
        scrollToPage(activeHighlight.page, yMid);
      });
    });
    return () => {
      window.cancelAnimationFrame(rafId);
      if (innerRafId) window.cancelAnimationFrame(innerRafId);
    };
  }, [activeHighlight, activeHighlight?.nonce, activeDoc, pdfDoc, scrollToPage]);

  const handleZoomOut = () => setScale((s) => Math.max(0.5, Number((s - 0.15).toFixed(2))));
  const handleZoomIn = () => setScale((s) => Math.min(2.4, Number((s + 0.15).toFixed(2))));
  const handleFitWidth = useCallback(() => {
    setScale(computeFitWidthScale(defaultPageSize.width));
  }, [computeFitWidthScale, defaultPageSize.width]);

  const highlightMatchesDoc =
    activeHighlight && activeDoc && activeHighlight.doc_id === activeDoc.doc_id;

  return (
    <section className="flex h-full min-w-0 flex-1 flex-col bg-stone-100/90 dark:bg-zinc-950">
      {/* Top PDF Toolbar */}
      <header className="flex h-12 shrink-0 items-center justify-between gap-2 border-b border-stone-200 bg-white/90 px-3.5 backdrop-blur-md dark:border-zinc-800/90 dark:bg-zinc-900/75">
        <div className="flex min-w-0 items-center gap-2">
          <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-stone-100 text-stone-600 ring-1 ring-stone-200 dark:bg-zinc-800/80 dark:text-zinc-300 dark:ring-zinc-700/70">
            <FileText className="h-3.5 w-3.5" />
          </div>
          <div className="min-w-0">
            <h2 className="truncate text-[13px] font-medium text-stone-900 dark:text-zinc-100">
              {activeDoc ? activeDoc.title : 'No document selected'}
            </h2>
          </div>
        </div>

        {/* Center Page & Zoom Controls */}
        {activeDoc && numPages > 0 && (
          <div className="flex items-center gap-1.5">
            {/* Page Stepper */}
            <div className="flex items-center rounded-lg border border-stone-200 bg-stone-50 px-1 py-0.5 dark:border-zinc-800 dark:bg-zinc-950/70">
              <button
                type="button"
                onClick={() => scrollToPage(currentPage - 1)}
                disabled={currentPage <= 1}
                className="rounded p-1 text-stone-600 transition hover:bg-stone-200/70 hover:text-stone-900 disabled:opacity-35 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-100"
                title="Previous page"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
              </button>
              <span className="px-2 font-mono text-[11px] font-medium text-stone-700 dark:text-zinc-300">
                Page {currentPage} <span className="text-stone-400 dark:text-zinc-500">/ {numPages}</span>
              </span>
              <button
                type="button"
                onClick={() => scrollToPage(currentPage + 1)}
                disabled={currentPage >= numPages}
                className="rounded p-1 text-stone-600 transition hover:bg-stone-200/70 hover:text-stone-900 disabled:opacity-35 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-100"
                title="Next page"
              >
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>

            {/* Zoom Controls */}
            <div className="flex items-center rounded-lg border border-stone-200 bg-stone-50 px-1 py-0.5 dark:border-zinc-800 dark:bg-zinc-950/70">
              <button
                type="button"
                onClick={handleZoomOut}
                className="rounded p-1 text-stone-600 transition hover:bg-stone-200/70 hover:text-stone-900 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-100"
                title="Zoom out"
              >
                <ZoomOut className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={handleFitWidth}
                className="min-w-[44px] px-1.5 font-mono text-[11px] font-medium text-stone-700 transition hover:text-amber-600 dark:text-zinc-300 dark:hover:text-amber-400"
                title="Fit width"
              >
                {Math.round(scale * 100)}%
              </button>
              <button
                type="button"
                onClick={handleZoomIn}
                className="rounded p-1 text-stone-600 transition hover:bg-stone-200/70 hover:text-stone-900 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-100"
                title="Zoom in"
              >
                <ZoomIn className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={handleFitWidth}
                className="rounded p-1 text-stone-500 transition hover:bg-stone-200/70 hover:text-stone-900 dark:text-zinc-500 dark:hover:bg-zinc-800 dark:hover:text-zinc-200"
                title="Fit width"
              >
                <Maximize2 className="h-3 w-3" />
              </button>
            </div>
          </div>
        )}

        {/* Right Highlight Status Indicator */}
        <div className="flex items-center gap-1.5">
          {highlightMatchesDoc && activeHighlight ? (
            <div className="flex items-center gap-1 rounded-full border border-amber-500/40 bg-amber-500/12 px-2.5 py-1 text-[11px] font-medium text-amber-700 dark:text-amber-300">
              <Sparkles className="h-3 w-3 text-amber-500" />
              <span className="font-mono">
                {activeHighlight.label ??
                  (activeHighlight.chunk_id
                    ? `p.${activeHighlight.page} · #${activeHighlight.chunk_id}`
                    : `p.${activeHighlight.page}`)}
              </span>
              <button
                type="button"
                onClick={() => setShowHighlight((v) => !v)}
                className="ml-0.5 rounded p-0.5 hover:bg-amber-500/20"
                title={showHighlight ? 'Hide highlight overlay' : 'Show highlight overlay'}
              >
                {showHighlight ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
              </button>
              <button
                type="button"
                onClick={onClearHighlight}
                className="rounded p-0.5 hover:bg-amber-500/20"
                title="Clear highlight"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
          ) : (
            <div className="hidden items-center gap-1.5 rounded-full border border-stone-200 px-2.5 py-1 text-[11px] text-stone-500 xl:flex dark:border-zinc-800 dark:text-zinc-500">
              <span className="h-1.5 w-1.5 rounded-full bg-amber-500/60" />
              <span>Click any citation to highlight</span>
            </div>
          )}
        </div>
      </header>

      {/* Main Scrollable Canvas Area */}
      <div
        ref={scrollContainerRef}
        className="relative flex-1 overflow-auto px-6 py-6"
      >
        {!activeDoc && (
          <div className="flex h-full flex-col items-center justify-center text-center">
            <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl border border-stone-200 bg-white shadow-sm dark:border-zinc-800 dark:bg-zinc-900">
              <FileText className="h-6 w-6 text-amber-500" />
            </div>
            <h3 className="text-base font-semibold tracking-tight text-stone-900 dark:text-zinc-100">
              Open a PDF to start researching
            </h3>
            <p className="mt-1.5 max-w-sm text-xs leading-relaxed text-stone-500 dark:text-zinc-400">
              Upload a paper, report, or technical spec. CiteLens indexes every paragraph with exact
              bounding-box coordinates so every answer links back to the source.
            </p>
            <button
              type="button"
              onClick={onRequestUpload}
              className="mt-5 inline-flex items-center gap-2 rounded-lg bg-amber-500 px-3.5 py-2 text-xs font-semibold text-zinc-950 shadow-sm transition hover:bg-amber-400"
            >
              <Upload className="h-3.5 w-3.5" />
              Upload PDF Document
            </button>
          </div>
        )}

        {activeDoc && loading && (
          <div className="flex h-full flex-col items-center justify-center gap-3 text-stone-500 dark:text-zinc-400">
            <Loader2 className="h-6 w-6 animate-spin text-amber-500" />
            <p className="text-xs font-medium">Rendering high-DPI PDF pages…</p>
          </div>
        )}

        {activeDoc && error && !loading && (
          <div className="mx-auto mt-16 max-w-md rounded-xl border border-rose-500/30 bg-rose-500/8 p-5 text-center">
            <AlertCircle className="mx-auto mb-2 h-6 w-6 text-rose-400" />
            <h4 className="text-sm font-semibold text-rose-600 dark:text-rose-300">
              Unable to load PDF preview
            </h4>
            <p className="mt-1 text-xs text-stone-600 dark:text-zinc-400">{error}</p>
          </div>
        )}

        {activeDoc && pdfDoc && !loading && (
          <div className="flex flex-col items-center">
            {Array.from({ length: numPages }, (_, idx) => idx + 1).map((pageNum) => (
              <PdfPageCanvas
                key={`${activeDoc.doc_id}-p${pageNum}`}
                pdfDoc={pdfDoc}
                pageNumber={pageNum}
                scale={scale}
                shouldRender={
                  nearPages.has(pageNum) ||
                  pageNum === currentPage ||
                  Boolean(highlightMatchesDoc && activeHighlight?.page === pageNum)
                }
                defaultPageSize={defaultPageSize}
                highlight={highlightMatchesDoc ? activeHighlight : null}
                showHighlight={showHighlight}
                registerPageEl={registerPageEl}
              />
            ))}
          </div>
        )}
      </div>
    </section>
  );
};

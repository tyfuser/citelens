export type NormalizedBBox = [number, number, number, number]; // [x0, y0, x1, y1] in 0..1 page space

export interface DocumentInfo {
  doc_id: string;
  filename: string;
  title: string;
  page_count: number;
  chunk_count: number;
  created_at?: string;
  file_size?: number;
  suggested_questions?: string[];
}

export interface EvidenceChunk {
  chunk_id: number;
  page: number;
  text: string;
  bbox: NormalizedBBox;
  bm25_rank?: number;
  dense_rank?: number;
  rrf_score?: number;
  score?: number;
  section?: string;
}

export interface GroundingSentence {
  sentence: string;
  grounded: boolean;
  supported?: boolean;
  reason?: string;
  cited_chunks?: number[];
  confidence?: number;
}

export interface GroundingAudit {
  status: 'verified' | 'flagged' | 'partial';
  grounded_ratio: number; // 0..1
  total_sentences: number;
  grounded_sentences: number;
  ungrounded_sentences: number;
  sentences: GroundingSentence[];
  summary?: string;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: number;
  isStreaming?: boolean;
  evidence?: EvidenceChunk[];
  audit?: GroundingAudit;
  error?: string;
}

export interface HighlightTarget {
  doc_id: string;
  page: number;
  chunk_id?: number;
  bbox: NormalizedBBox;
  label?: string;
  snippet?: string;
  nonce: number; // forces re-scroll / re-pulse even when clicking same citation twice
}

export interface LLMSettings {
  baseUrl: string;
  model: string;
  apiKey: string;
  topK: number;
}

export type StudioMode = 'summary' | 'flashcards' | 'outline';

export interface StudioCitationItem {
  text: string;
  page: number;
  chunk_id: number;
  bbox?: NormalizedBBox;
}

export interface StudioSummaryResult {
  title?: string;
  overview: string;
  key_takeaways: StudioCitationItem[];
}

export interface StudioFlashcard {
  id: string;
  front: string;
  back: string;
  tag?: string;
  page: number;
  chunk_id: number;
  bbox?: NormalizedBBox;
}

export interface StudioOutlineSection {
  heading: string;
  page: number;
  chunk_id?: number;
  bbox?: NormalizedBBox;
  bullets: StudioCitationItem[];
}

export interface StudioOutlineResult {
  title?: string;
  sections: StudioOutlineSection[];
}

export interface SystemStatus {
  status: string;
  retrieval_engine: string;
  dense_model?: string;
  llm_mode?: string;
}

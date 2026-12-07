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

export type ChatMode = 'qa' | 'deep_research';
export type SearchScope = 'current' | 'all';

export interface ContextTelemetry {
  max_tokens: number;
  total_tokens: number;
  system_tokens: number;
  evidence_tokens: number;
  history_tokens: number;
  query_tokens: number;
  utilization_pct: number; // 0..100
  prefix_cache_status: string; // e.g. 'stable' | 'warm' | 'cold'
  context_rot_risk: 'low' | 'medium' | 'high' | string;
  evicted_chunks?: number;
  retained_chunks?: number;
  history_turns?: number;
  notes?: string;
}

export interface ResearchPlanEvent {
  query: string;
  sub_queries: string[];
  scope?: SearchScope | string;
  doc_count?: number;
  strategy?: string;
}

export interface ResearchHopEvent {
  hop_index: number; // 1-based
  sub_query: string;
  status: 'running' | 'completed' | 'failed';
  hits: number;
  latency_ms?: number;
  doc_ids?: string[];
  top_score?: number;
}

export interface McpConfigResponse {
  server_name?: string;
  transport?: string;
  command?: string;
  args?: string[];
  config: Record<string, unknown>;
  tools?: Array<{ name: string; description?: string }>;
}

export interface EvidenceChunk {
  id?: string;
  chunk_id: number;
  page: number;
  text: string;
  bbox: NormalizedBBox;
  doc_id?: string;
  doc_title?: string;
  filename?: string;
  hop_index?: number;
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
  mode?: ChatMode;
  scope?: SearchScope;
  researchPlan?: ResearchPlanEvent;
  researchHops?: ResearchHopEvent[];
  contextTelemetry?: ContextTelemetry;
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

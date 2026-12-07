export type IngestMode = "split" | "single";
export type OutputFormat = "paragraphs" | "outline";

export interface AudienceOption {
  key: string;
  label: string;
  target_grade_level: number;
  focus: string;
}

export interface ConfigResponse {
  audiences: AudienceOption[];
  default_audience: string;
  default_model: string;
  llm_base_url: string;
  api_key_configured: boolean;
  model_type: string;
}

export interface ParagraphResult {
  index: number;
  original_text: string;
  translated_text: string;
  label: "LOW" | "MED" | "HIGH" | string;
  complexity_score: number;
  simplification_level: "light" | "moderate" | "heavy" | string;
  probabilities: Record<string, number>;
  detected_jargon: string[];
  word_count: number;
  flesch_kincaid_grade: number;
  prompt_preview?: string | null;
}

export interface TranslateResponse {
  title: string;
  source_type: "text" | "pdf";
  mode: IngestMode;
  audience_key: string;
  audience_label: string;
  output_format: OutputFormat;
  overall_label: "LOW" | "MED" | "HIGH" | string;
  overall_score: number;
  overall_simplification_level: string;
  model_used: string;
  dry_run: boolean;
  llm_calls_made: number;
  paragraphs: ParagraphResult[];
  pdf_stats?: {
    num_pages: number;
    pages_kept: number;
    pages_dropped_scanned: number;
    pages_dropped_low_alpha: number;
    chars_per_page: number;
  } | null;
}

export interface TextTranslatePayload {
  text: string;
  title?: string;
  mode: IngestMode;
  audience: string;
  output_format: OutputFormat;
  model_name?: string;
  dry_run: boolean;
}

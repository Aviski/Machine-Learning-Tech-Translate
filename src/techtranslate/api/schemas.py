"""Pydantic request and response schemas for the TechTranslate FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class AudienceOption(BaseModel):
    key: str
    label: str
    target_grade_level: int
    focus: str


class ConfigResponse(BaseModel):
    audiences: list[AudienceOption]
    default_audience: str
    default_model: str
    llm_base_url: str
    api_key_configured: bool
    model_type: str


class TextTranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Technical paragraph(s) to analyze and translate.")
    title: str = Field(default="Technical Document Translation", max_length=200)
    mode: Literal["split", "single"] = "split"
    audience: str = "general_audience"
    output_format: Literal["paragraphs", "outline"] = "paragraphs"
    model_name: str | None = None
    dry_run: bool = False


class ParagraphResult(BaseModel):
    index: int
    original_text: str
    translated_text: str
    label: str
    complexity_score: float
    simplification_level: str
    probabilities: dict[str, float]
    detected_jargon: list[str]
    word_count: int
    flesch_kincaid_grade: float
    prompt_preview: str | None = None


class TranslateResponse(BaseModel):
    title: str
    source_type: Literal["text", "pdf"]
    mode: Literal["split", "single"]
    audience_key: str
    audience_label: str
    output_format: Literal["paragraphs", "outline"]
    overall_label: str
    overall_score: float
    overall_simplification_level: str
    model_used: str
    dry_run: bool
    llm_calls_made: int = 0
    paragraphs: list[ParagraphResult]
    pdf_stats: dict[str, Any] | None = None


class ExportParagraphItem(BaseModel):
    index: int
    translated_text: str
    label: str | None = None
    complexity_score: float | None = None


class ExportPdfRequest(BaseModel):
    title: str = "TechTranslate Summary"
    audience_label: str = "General Audience"
    overall_label: str = "MED"
    overall_score: float = 0.5
    paragraphs: list[ExportParagraphItem] = Field(..., min_length=1)
    include_complexity_badges: bool = True

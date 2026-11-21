"""Baseline LLM simplifier ("simplify this for a nontechnical audience")."""

from __future__ import annotations

from pathlib import Path


def build_baseline_prompt(document_text: str, template_path: Path) -> str:
    """Format the naive baseline prompt for evaluation comparisons."""
    template = template_path.read_text(encoding="utf-8")
    return template.format(document_text=document_text)

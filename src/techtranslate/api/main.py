"""FastAPI application serving the TechTranslate ML + LLM translation pipeline."""

from __future__ import annotations

import re
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import yaml
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles

from techtranslate.api.schemas import (
    AudienceOption,
    ConfigResponse,
    ExportPdfRequest,
    ParagraphResult,
    TextTranslateRequest,
    TranslateResponse,
)
from techtranslate.export.pdf_exporter import ExportParagraph, export_translation_to_pdf
from techtranslate.models.predict import DEFAULT_BUNDLE_PATH, load_model_bundle
from techtranslate.pipeline import ingest_pdf_bytes, ingest_text, translate_units
from techtranslate.rewriter.llm_client import (
    LLMClientError,
    OpenAICompatibleLLMClient,
    load_llm_settings,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MAX_PDF_BYTES = 20 * 1024 * 1024  # 20 MB


def _load_rewrite_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing rewrite config at {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _resolve_repo_path(raw_path: str | Path) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (REPO_ROOT / p)


def create_app(
    *,
    bundle_path: Path | None = None,
    llm_client_override: OpenAICompatibleLLMClient | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        resolved_bundle = bundle_path or _resolve_repo_path(DEFAULT_BUNDLE_PATH)
        rewrite_cfg = _load_rewrite_config(_resolve_repo_path("configs/llm_rewrite.yaml"))
        llm_settings = load_llm_settings(
            rewrite_config_path=_resolve_repo_path("configs/llm_rewrite.yaml"),
            env_path=_resolve_repo_path(".env"),
        )
        app.state.bundle = load_model_bundle(resolved_bundle)
        app.state.rewrite_cfg = rewrite_cfg
        app.state.llm_client = llm_client_override or OpenAICompatibleLLMClient(llm_settings)
        yield

    app = FastAPI(
        title="TechTranslate API",
        version="0.1.0",
        description="ML-guided technical complexity scoring and audience-adaptive translation.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _get_audience_cfg(request: Request, audience_key: str) -> tuple[str, dict[str, Any]]:
        audiences: dict[str, Any] = request.app.state.rewrite_cfg.get("audiences", {})
        if audience_key not in audiences:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown audience '{audience_key}'. Available: {', '.join(audiences.keys())}",
            )
        return audience_key, audiences[audience_key]

    def _get_template_paths(
        request: Request, output_format: Literal["paragraphs", "outline"]
    ) -> tuple[Path, Path | None]:
        prompts_cfg: dict[str, str] = request.app.state.rewrite_cfg.get("prompts", {})
        if output_format == "outline":
            raw = prompts_cfg.get("guided_template", "prompts/guided_outline.txt")
            return _resolve_repo_path(raw), None
        raw = prompts_cfg.get("translate_template", "prompts/guided_translate.txt")
        raw_batch = prompts_cfg.get("batch_translate_template", "prompts/guided_batch_translate.txt")
        return _resolve_repo_path(raw), _resolve_repo_path(raw_batch)

    @app.get("/api/health")
    async def health(request: Request) -> dict[str, Any]:
        bundle = request.app.state.bundle
        return {
            "status": "ok",
            "model_type": bundle.get("model_type", "unknown"),
            "classes": list(bundle.get("class_names", [])),
        }

    @app.get("/api/config", response_model=ConfigResponse)
    async def get_config(request: Request) -> ConfigResponse:
        audiences_map: dict[str, Any] = request.app.state.rewrite_cfg.get("audiences", {})
        audiences = [
            AudienceOption(
                key=key,
                label=str(cfg["label"]),
                target_grade_level=int(cfg["target_grade_level"]),
                focus=str(cfg["focus"]),
            )
            for key, cfg in audiences_map.items()
        ]
        default_audience = (
            "general_audience" if "general_audience" in audiences_map else audiences[0].key
        )
        llm_client: OpenAICompatibleLLMClient = request.app.state.llm_client
        bundle = request.app.state.bundle
        return ConfigResponse(
            audiences=audiences,
            default_audience=default_audience,
            default_model=llm_client.settings.default_model,
            llm_base_url=llm_client.settings.base_url,
            api_key_configured=llm_client.is_configured,
            model_type=str(bundle.get("model_type", "ordinal")),
        )

    @app.post("/api/translate/text", response_model=TranslateResponse)
    async def translate_text_endpoint(
        payload: TextTranslateRequest,
        request: Request,
    ) -> TranslateResponse:
        units = ingest_text(payload.text, mode=payload.mode)
        if not units:
            raise HTTPException(status_code=400, detail="Input text is empty after cleaning.")

        audience_key, audience_cfg = _get_audience_cfg(request, payload.audience)
        template_path, batch_template_path = _get_template_paths(request, payload.output_format)

        try:
            output = await translate_units(
                units,
                title=payload.title.strip() or "Technical Document Translation",
                source_type="text",
                mode=payload.mode,
                bundle=request.app.state.bundle,
                audience_key=audience_key,
                audience_cfg=audience_cfg,
                output_format=payload.output_format,
                template_path=template_path,
                batch_template_path=batch_template_path,
                llm_client=request.app.state.llm_client,
                model_name=payload.model_name,
                dry_run=payload.dry_run,
            )
        except LLMClientError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return TranslateResponse(
            **{
                **asdict(output),
                "paragraphs": [ParagraphResult(**asdict(p)) for p in output.paragraphs],
            }
        )

    @app.post("/api/translate/pdf", response_model=TranslateResponse)
    async def translate_pdf_endpoint(
        request: Request,
        file: UploadFile = File(...),
        mode: Literal["split", "single"] = Form("split"),
        audience: str = Form("general_audience"),
        output_format: Literal["paragraphs", "outline"] = Form("paragraphs"),
        model_name: str | None = Form(None),
        dry_run: bool = Form(False),
    ) -> TranslateResponse:
        filename = file.filename or "uploaded.pdf"
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

        pdf_bytes = await file.read()
        if not pdf_bytes:
            raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")
        if len(pdf_bytes) > MAX_PDF_BYTES:
            raise HTTPException(status_code=413, detail="PDF exceeds maximum size of 20 MB.")

        try:
            units, pdf_stats = ingest_pdf_bytes(pdf_bytes, filename=filename, mode=mode)
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Could not extract text from PDF: {exc}"
            ) from exc

        if not units:
            raise HTTPException(
                status_code=422,
                detail="No extractable text was found in this PDF (it may be scanned or image-only).",
            )

        audience_key, audience_cfg = _get_audience_cfg(request, audience)
        template_path, batch_template_path = _get_template_paths(request, output_format)
        clean_title = Path(filename).stem.replace("_", " ").replace("-", " ").strip() or "PDF Translation"

        try:
            output = await translate_units(
                units,
                title=clean_title,
                source_type="pdf",
                mode=mode,
                bundle=request.app.state.bundle,
                audience_key=audience_key,
                audience_cfg=audience_cfg,
                output_format=output_format,
                template_path=template_path,
                batch_template_path=batch_template_path,
                llm_client=request.app.state.llm_client,
                model_name=model_name or None,
                dry_run=dry_run,
                pdf_stats=pdf_stats,
            )
        except LLMClientError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return TranslateResponse(
            **{
                **asdict(output),
                "paragraphs": [ParagraphResult(**asdict(p)) for p in output.paragraphs],
            }
        )

    @app.post("/api/export/pdf")
    async def export_pdf_endpoint(payload: ExportPdfRequest) -> Response:
        pdf_bytes = export_translation_to_pdf(
            title=payload.title,
            audience_label=payload.audience_label,
            overall_label=payload.overall_label,
            overall_score=payload.overall_score,
            paragraphs=[
                ExportParagraph(
                    index=p.index,
                    translated_text=p.translated_text,
                    label=p.label,
                    complexity_score=p.complexity_score,
                )
                for p in payload.paragraphs
            ],
            include_complexity_badges=payload.include_complexity_badges,
        )
        safe_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", payload.title.strip()).strip("_") or "techtranslate"
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{safe_slug[:60]}_translated.pdf"'
            },
        )

    dist_dir = REPO_ROOT / "frontend" / "dist"
    if dist_dir.exists():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="frontend")

    return app


app = create_app()

import { useState } from "react";
import { downloadTranslatedPdf } from "../api";
import type { TranslateResponse } from "../types";
import { ComplexityBadge } from "./ComplexityBadge";

interface ResultsPanelProps {
  result: TranslateResponse;
}

export function ResultsPanel({ result }: ResultsPanelProps) {
  const [viewMode, setViewMode] = useState<"translated" | "side-by-side">(
    "translated"
  );
  const [downloadingPdf, setDownloadingPdf] = useState(false);
  const [copied, setCopied] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);

  const combinedText = result.paragraphs
    .map((p) => p.translated_text)
    .join("\n\n");

  const handleDownloadPdf = async () => {
    setDownloadingPdf(true);
    setExportError(null);
    try {
      await downloadTranslatedPdf(result, true);
    } catch (err) {
      setExportError(
        err instanceof Error ? err.message : "Failed to generate PDF."
      );
    } finally {
      setDownloadingPdf(false);
    }
  };

  const handleDownloadTxt = () => {
    const header = [
      result.title,
      `Audience: ${result.audience_label}`,
      `Overall Source Complexity: ${result.overall_label} (${result.overall_score.toFixed(
        2
      )})`,
      "",
      "---",
      "",
    ].join("\n");
    const blob = new Blob([header + combinedText + "\n"], {
      type: "text/plain;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const slug =
      result.title
        .replace(/[^A-Za-z0-9_-]+/g, "_")
        .replace(/^_+|_+$/g, "")
        .slice(0, 60) || "techtranslate";
    a.href = url;
    a.download = `${slug}_translated.txt`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const handleCopy = async () => {
    await navigator.clipboard.writeText(combinedText);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  return (
    <section className="space-y-4">
      {/* Summary & Export Bar */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="flex flex-wrap items-center gap-2.5">
              <h2 className="text-lg font-semibold text-slate-900">
                {result.title}
              </h2>
              <ComplexityBadge
                label={result.overall_label}
                score={result.overall_score}
                simplificationLevel={result.overall_simplification_level}
                size="md"
              />
            </div>
            <p className="mt-1.5 text-xs text-slate-500">
              Audience: <span className="font-medium text-slate-700">{result.audience_label}</span>
              {" · "}
              {result.paragraphs.length}{" "}
              {result.paragraphs.length === 1 ? "block" : "paragraphs"}
              {" · "}
              Model: <span className="font-medium text-slate-700">{result.model_used}</span>
              {result.dry_run
                ? " (Dry-Run)"
                : ` · ${result.llm_calls_made} LLM ${
                    result.llm_calls_made === 1 ? "call" : "calls"
                  }`}
              {result.pdf_stats &&
                ` · PDF: ${result.pdf_stats.pages_kept}/${result.pdf_stats.num_pages} pages`}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleCopy}
              className="rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
            >
              {copied ? "Copied!" : "Copy Text"}
            </button>
            <button
              type="button"
              onClick={handleDownloadTxt}
              className="rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
            >
              Download .txt
            </button>
            <button
              type="button"
              onClick={handleDownloadPdf}
              disabled={downloadingPdf}
              className="rounded-xl bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-slate-800 disabled:opacity-50"
            >
              {downloadingPdf ? "Exporting PDF..." : "Download PDF"}
            </button>
          </div>
        </div>

        {exportError && (
          <p className="mt-3 rounded-lg bg-rose-50 px-3 py-2 text-xs text-rose-700">
            {exportError}
          </p>
        )}

        {/* View Toggle */}
        <div className="mt-4 flex items-center justify-between border-t border-slate-100 pt-3">
          <span className="text-xs font-medium text-slate-500">
            Display Mode
          </span>
          <div className="inline-flex rounded-xl bg-slate-100 p-1 text-xs font-medium">
            <button
              type="button"
              onClick={() => setViewMode("translated")}
              className={`rounded-lg px-3 py-1 transition ${
                viewMode === "translated"
                  ? "bg-white text-slate-900 shadow-xs"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Translated
            </button>
            <button
              type="button"
              onClick={() => setViewMode("side-by-side")}
              className={`rounded-lg px-3 py-1 transition ${
                viewMode === "side-by-side"
                  ? "bg-white text-slate-900 shadow-xs"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Side-by-Side
            </button>
          </div>
        </div>
      </div>

      {/* Paragraph Cards */}
      <div className="space-y-3">
        {result.paragraphs.map((p) => (
          <article
            key={p.index}
            className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs"
          >
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                {result.paragraphs.length > 1 && (
                  <span className="text-xs font-semibold text-slate-500">
                    Paragraph {p.index}
                  </span>
                )}
                <ComplexityBadge
                  label={p.label}
                  score={p.complexity_score}
                  simplificationLevel={p.simplification_level}
                  probabilities={p.probabilities}
                />
                <span className="text-xs text-slate-400">
                  {p.word_count} words · FK Grade {p.flesch_kincaid_grade}
                </span>
              </div>

              {p.detected_jargon.length > 0 && (
                <div className="flex flex-wrap items-center gap-1">
                  {p.detected_jargon.slice(0, 6).map((term) => (
                    <span
                      key={term}
                      className="rounded-md bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600"
                    >
                      {term}
                    </span>
                  ))}
                </div>
              )}
            </div>

            {viewMode === "side-by-side" ? (
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div className="rounded-xl bg-slate-50 p-3.5">
                  <p className="mb-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-400">
                    Original Technical Text
                  </p>
                  <p className="whitespace-pre-wrap text-sm leading-relaxed text-slate-600">
                    {p.original_text}
                  </p>
                </div>
                <div className="rounded-xl bg-indigo-50/40 p-3.5">
                  <p className="mb-1.5 text-[11px] font-semibold uppercase tracking-wide text-indigo-500">
                    Translated ({result.audience_label})
                  </p>
                  <p className="whitespace-pre-wrap text-sm leading-relaxed text-slate-900">
                    {p.translated_text}
                  </p>
                </div>
              </div>
            ) : (
              <p className="whitespace-pre-wrap text-sm leading-relaxed text-slate-800">
                {p.translated_text}
              </p>
            )}

            {p.prompt_preview && (
              <details className="mt-3 rounded-xl border border-slate-200 bg-slate-50 p-3">
                <summary className="cursor-pointer text-xs font-medium text-slate-600">
                  View generated dynamic prompt
                </summary>
                <pre className="mt-2 max-h-64 overflow-auto whitespace-pre-wrap text-[11px] leading-relaxed text-slate-600">
                  {p.prompt_preview}
                </pre>
              </details>
            )}
          </article>
        ))}
      </div>
    </section>
  );
}

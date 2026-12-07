import { useRef, useState } from "react";
import type { AudienceOption, IngestMode, OutputFormat } from "../types";

interface InputPanelProps {
  audiences: AudienceOption[];
  defaultAudience: string;
  defaultModel: string;
  apiKeyConfigured: boolean;
  isLoading: boolean;
  onSubmitText: (params: {
    text: string;
    title: string;
    mode: IngestMode;
    audience: string;
    outputFormat: OutputFormat;
    modelName: string;
    dryRun: boolean;
  }) => void;
  onSubmitPdf: (params: {
    file: File;
    mode: IngestMode;
    audience: string;
    outputFormat: OutputFormat;
    modelName: string;
    dryRun: boolean;
  }) => void;
}

const SAMPLE_TEXT = `HTTP lets a web browser request pages and images from a server over the internet. When you click a link, your browser sends a short request and receives the page in return.

The QUIC transport protocol (RFC 9000) multiplexes encrypted, independent streams over UDP using integrated TLS 1.3 handshakes to eliminate TCP head-of-line blocking, support connection migration across NAT rebindings via opaque CIDs, and enable 0-RTT session resumption under lossy WAN conditions.`;

export function InputPanel({
  audiences,
  defaultAudience,
  defaultModel,
  apiKeyConfigured,
  isLoading,
  onSubmitText,
  onSubmitPdf,
}: InputPanelProps) {
  const [inputTab, setInputTab] = useState<"text" | "pdf">("text");
  const [title, setTitle] = useState("Technical Document Translation");
  const [text, setText] = useState("");
  const [pdfFile, setPdfFile] = useState<File | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const [mode, setMode] = useState<IngestMode>("split");
  const [audience, setAudience] = useState(defaultAudience);
  const [outputFormat, setOutputFormat] = useState<OutputFormat>("paragraphs");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [modelName, setModelName] = useState(defaultModel);
  const [dryRun, setDryRun] = useState(!apiKeyConfigured);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const activeAudience =
    audiences.find((a) => a.key === audience) ?? audiences[0];

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (inputTab === "text") {
      if (!text.trim()) return;
      onSubmitText({
        text,
        title: title.trim() || "Technical Document Translation",
        mode,
        audience: activeAudience?.key ?? defaultAudience,
        outputFormat,
        modelName: modelName.trim() || defaultModel,
        dryRun,
      });
    } else {
      if (!pdfFile) return;
      onSubmitPdf({
        file: pdfFile,
        mode,
        audience: activeAudience?.key ?? defaultAudience,
        outputFormat,
        modelName: modelName.trim() || defaultModel,
        dryRun,
      });
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file && file.name.toLowerCase().endsWith(".pdf")) {
      setPdfFile(file);
    }
  };

  const canSubmit =
    !isLoading && (inputTab === "text" ? text.trim().length > 0 : pdfFile !== null);

  return (
    <form
      onSubmit={handleSubmit}
      className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm"
    >
      {/* Source Type Tabs */}
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
        <div className="inline-flex rounded-xl bg-slate-100 p-1">
          <button
            type="button"
            onClick={() => setInputTab("text")}
            className={`rounded-lg px-4 py-1.5 text-sm font-medium transition ${
              inputTab === "text"
                ? "bg-white text-slate-900 shadow-xs"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Paste Paragraphs
          </button>
          <button
            type="button"
            onClick={() => setInputTab("pdf")}
            className={`rounded-lg px-4 py-1.5 text-sm font-medium transition ${
              inputTab === "pdf"
                ? "bg-white text-slate-900 shadow-xs"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Upload PDF
          </button>
        </div>

        {inputTab === "text" && (
          <button
            type="button"
            onClick={() => {
              setText(SAMPLE_TEXT);
              setTitle("HTTP & QUIC Transport Overview");
            }}
            className="text-xs font-medium text-indigo-600 hover:text-indigo-700"
          >
            Load sample paragraphs
          </button>
        )}
      </div>

      {/* Text or PDF Input */}
      {inputTab === "text" ? (
        <div className="space-y-3">
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-600">
              Document Title (used for PDF export)
            </label>
            <input
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="Technical Document Translation"
              className="w-full rounded-xl border border-slate-200 px-3.5 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 focus:outline-none"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-600">
              Technical Paragraphs
            </label>
            <textarea
              rows={8}
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="Paste one or more technical paragraphs here (separate paragraphs with a blank line)..."
              className="w-full resize-y rounded-xl border border-slate-200 p-3.5 text-sm leading-relaxed text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 focus:outline-none"
            />
          </div>
        </div>
      ) : (
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-10 text-center transition ${
            isDragging
              ? "border-indigo-500 bg-indigo-50/50"
              : "border-slate-300 bg-slate-50/60 hover:border-indigo-400 hover:bg-slate-50"
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,application/pdf"
            className="hidden"
            onChange={(e) => setPdfFile(e.target.files?.[0] ?? null)}
          />
          <div className="mb-2 flex h-11 w-11 items-center justify-center rounded-full bg-indigo-100 text-indigo-600">
            <svg
              className="h-5 w-5"
              fill="none"
              viewBox="0 0 24 24"
              strokeWidth={1.8}
              stroke="currentColor"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                d="M19.5 14.25v-2.625a3.375 3.375 0 0 0-3.375-3.375h-1.5A1.125 1.125 0 0 1 13.5 7.125v-1.5a3.375 3.375 0 0 0-3.375-3.375H8.25m6.75 12-3-3m0 0-3 3m3-3v6m-1.5-15H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 0 0-9-9Z"
              />
            </svg>
          </div>
          {pdfFile ? (
            <>
              <p className="text-sm font-semibold text-slate-900">
                {pdfFile.name}
              </p>
              <p className="mt-1 text-xs text-slate-500">
                {(pdfFile.size / 1024).toFixed(1)} KB · Click or drop to replace
              </p>
            </>
          ) : (
            <>
              <p className="text-sm font-medium text-slate-800">
                Drop a technical PDF here, or{" "}
                <span className="text-indigo-600 underline">browse</span>
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Native-text PDFs up to 20 MB · Layout & indentation aware
              </p>
            </>
          )}
        </div>
      )}

      {/* Controls Grid */}
      <div className="mt-5 grid grid-cols-1 gap-4 sm:grid-cols-3">
        {/* Ingestion Mode */}
        <div>
          <label className="mb-1.5 block text-xs font-medium text-slate-600">
            Paragraph Ingestion
          </label>
          <div className="grid grid-cols-2 rounded-xl bg-slate-100 p-1 text-xs font-medium">
            <button
              type="button"
              onClick={() => setMode("split")}
              className={`rounded-lg py-1.5 transition ${
                mode === "split"
                  ? "bg-white text-slate-900 shadow-xs"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Separate
            </button>
            <button
              type="button"
              onClick={() => setMode("single")}
              className={`rounded-lg py-1.5 transition ${
                mode === "single"
                  ? "bg-white text-slate-900 shadow-xs"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              One Block
            </button>
          </div>
        </div>

        {/* Target Audience */}
        <div>
          <label className="mb-1.5 block text-xs font-medium text-slate-600">
            Target Audience
          </label>
          <select
            value={activeAudience?.key ?? defaultAudience}
            onChange={(e) => setAudience(e.target.value)}
            className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-800 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 focus:outline-none"
          >
            {audiences.map((a) => (
              <option key={a.key} value={a.key}>
                {a.label} (Grade {a.target_grade_level})
              </option>
            ))}
          </select>
        </div>

        {/* Output Style */}
        <div>
          <label className="mb-1.5 block text-xs font-medium text-slate-600">
            Output Format
          </label>
          <div className="grid grid-cols-2 rounded-xl bg-slate-100 p-1 text-xs font-medium">
            <button
              type="button"
              onClick={() => setOutputFormat("paragraphs")}
              className={`rounded-lg py-1.5 transition ${
                outputFormat === "paragraphs"
                  ? "bg-white text-slate-900 shadow-xs"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Paragraphs
            </button>
            <button
              type="button"
              onClick={() => setOutputFormat("outline")}
              className={`rounded-lg py-1.5 transition ${
                outputFormat === "outline"
                  ? "bg-white text-slate-900 shadow-xs"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Outline
            </button>
          </div>
        </div>
      </div>

      {/* Advanced Settings */}
      <div className="mt-4 border-t border-slate-100 pt-3">
        <button
          type="button"
          onClick={() => setShowAdvanced((s) => !s)}
          className="text-xs font-medium text-slate-500 hover:text-slate-800"
        >
          {showAdvanced ? "Hide" : "Show"} LLM settings ({modelName || defaultModel}
          {dryRun ? " · Dry-Run" : ""})
        </button>

        {showAdvanced && (
          <div className="mt-3 grid grid-cols-1 gap-3 rounded-xl bg-slate-50 p-3.5 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-600">
                VT ARC Model Name
              </label>
              <input
                type="text"
                value={modelName}
                onChange={(e) => setModelName(e.target.value)}
                placeholder={defaultModel}
                className="w-full rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-900 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div className="flex items-center justify-between rounded-lg border border-slate-200 bg-white px-3 py-2">
              <div>
                <p className="text-xs font-medium text-slate-800">
                  Dry-Run Preview
                </p>
                <p className="text-[11px] text-slate-500">
                  Score complexity & preview prompt without calling LLM
                </p>
              </div>
              <input
                type="checkbox"
                checked={dryRun}
                onChange={(e) => setDryRun(e.target.checked)}
                className="h-4 w-4 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
              />
            </div>
          </div>
        )}
      </div>

      {/* Submit CTA */}
      <div className="mt-5 flex items-center justify-between gap-4">
        <p className="text-xs text-slate-500">
          {activeAudience ? `Focus: ${activeAudience.focus}` : ""}
        </p>
        <button
          type="submit"
          disabled={!canSubmit}
          className="inline-flex shrink-0 items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {isLoading ? (
            <>
              <span className="h-4 w-4 animate-spin rounded-full border-2 border-white/30 border-t-white" />
              Analyzing & Translating...
            </>
          ) : (
            <>Analyze & Translate</>
          )}
        </button>
      </div>
    </form>
  );
}

import { useEffect, useState } from "react";
import { fetchConfig, translatePdf, translateText } from "./api";
import { InputPanel } from "./components/InputPanel";
import { ResultsPanel } from "./components/ResultsPanel";
import type { ConfigResponse, TranslateResponse } from "./types";

const FALLBACK_CONFIG: ConfigResponse = {
  audiences: [
    {
      key: "general_audience",
      label: "General Audience",
      target_grade_level: 8,
      focus:
        "Plain-language explanation with everyday analogies, clear definitions of technical terms, and zero unnecessary jargon",
    },
  ],
  default_audience: "general_audience",
  default_model: "gpt-oss-120b",
  llm_base_url: "https://llm-api.arc.vt.edu/api/v1",
  api_key_configured: false,
  model_type: "ordinal",
};

export default function App() {
  const [config, setConfig] = useState<ConfigResponse | null>(null);
  const [configError, setConfigError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<TranslateResponse | null>(null);

  useEffect(() => {
    fetchConfig()
      .then((cfg) => {
        setConfig(cfg);
        setConfigError(null);
      })
      .catch((err) => {
        setConfig(FALLBACK_CONFIG);
        setConfigError(
          err instanceof Error
            ? `Could not connect to FastAPI backend (${err.message}). Make sure uvicorn is running on port 8000.`
            : "Could not connect to FastAPI backend."
        );
      });
  }, []);

  const activeConfig = config ?? FALLBACK_CONFIG;

  const handleSubmitText = async (params: {
    text: string;
    title: string;
    mode: "split" | "single";
    audience: string;
    outputFormat: "paragraphs" | "outline";
    modelName: string;
    dryRun: boolean;
  }) => {
    setIsLoading(true);
    setError(null);
    try {
      const data = await translateText({
        text: params.text,
        title: params.title,
        mode: params.mode,
        audience: params.audience,
        output_format: params.outputFormat,
        model_name: params.modelName,
        dry_run: params.dryRun,
      });
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Translation failed.");
    } finally {
      setIsLoading(false);
    }
  };

  const handleSubmitPdf = async (params: {
    file: File;
    mode: "split" | "single";
    audience: string;
    outputFormat: "paragraphs" | "outline";
    modelName: string;
    dryRun: boolean;
  }) => {
    setIsLoading(true);
    setError(null);
    try {
      const data = await translatePdf({
        file: params.file,
        mode: params.mode,
        audience: params.audience,
        output_format: params.outputFormat,
        model_name: params.modelName,
        dry_run: params.dryRun,
      });
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "PDF translation failed.");
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-50">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-5xl items-center justify-between px-4 py-4 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 text-sm font-bold text-white shadow-xs">
              TT
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-slate-900">
                TechTranslate
              </h1>
              <p className="text-xs text-slate-500">
                ML Complexity Scoring ({activeConfig.model_type}) → Dynamic
                Audience Translation
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 text-xs">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 font-medium ${
                configError
                  ? "bg-rose-50 text-rose-700"
                  : activeConfig.api_key_configured
                    ? "bg-emerald-50 text-emerald-700"
                    : "bg-amber-50 text-amber-700"
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  configError
                    ? "bg-rose-500"
                    : activeConfig.api_key_configured
                      ? "bg-emerald-500"
                      : "bg-amber-500"
                }`}
              />
              {configError
                ? "Backend Offline"
                : activeConfig.api_key_configured
                  ? `API Ready · ${activeConfig.default_model}`
                  : "Dry-Run Only (No API_KEY)"}
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-5xl space-y-6 px-4 py-8 sm:px-6">
        {configError && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
            {configError}
          </div>
        )}

        {config && (
          <InputPanel
            audiences={activeConfig.audiences}
            defaultAudience={activeConfig.default_audience}
            defaultModel={activeConfig.default_model}
            apiKeyConfigured={activeConfig.api_key_configured}
            isLoading={isLoading}
            onSubmitText={handleSubmitText}
            onSubmitPdf={handleSubmitPdf}
          />
        )}

        {error && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
            <span className="font-semibold">Error: </span>
            {error}
          </div>
        )}

        {result && <ResultsPanel result={result} />}
      </main>
    </div>
  );
}

import type {
  ConfigResponse,
  IngestMode,
  OutputFormat,
  TextTranslatePayload,
  TranslateResponse,
} from "./types";

async function parseError(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === "string") return data.detail;
  } catch {
    // ignore JSON parse errors
  }
  return `Request failed with status ${res.status}`;
}

export async function fetchConfig(): Promise<ConfigResponse> {
  const res = await fetch("/api/config");
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function translateText(
  payload: TextTranslatePayload
): Promise<TranslateResponse> {
  const res = await fetch("/api/translate/text", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function translatePdf(params: {
  file: File;
  mode: IngestMode;
  audience: string;
  output_format: OutputFormat;
  model_name?: string;
  dry_run: boolean;
}): Promise<TranslateResponse> {
  const form = new FormData();
  form.append("file", params.file);
  form.append("mode", params.mode);
  form.append("audience", params.audience);
  form.append("output_format", params.output_format);
  if (params.model_name?.trim()) {
    form.append("model_name", params.model_name.trim());
  }
  form.append("dry_run", String(params.dry_run));

  const res = await fetch("/api/translate/pdf", {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function downloadTranslatedPdf(
  result: TranslateResponse,
  includeComplexityBadges = true
): Promise<void> {
  const res = await fetch("/api/export/pdf", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      title: result.title,
      audience_label: result.audience_label,
      overall_label: result.overall_label,
      overall_score: result.overall_score,
      include_complexity_badges: includeComplexityBadges,
      paragraphs: result.paragraphs.map((p) => ({
        index: p.index,
        translated_text: p.translated_text,
        label: p.label,
        complexity_score: p.complexity_score,
      })),
    }),
  });
  if (!res.ok) throw new Error(await parseError(res));

  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  const slug =
    result.title
      .replace(/[^A-Za-z0-9_-]+/g, "_")
      .replace(/^_+|_+$/g, "")
      .slice(0, 60) || "techtranslate";
  a.href = url;
  a.download = `${slug}_translated.pdf`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

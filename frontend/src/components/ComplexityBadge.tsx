interface ComplexityBadgeProps {
  label: string;
  score: number;
  simplificationLevel?: string;
  probabilities?: Record<string, number>;
  size?: "sm" | "md";
}

const STYLE_MAP: Record<string, { pill: string; dot: string }> = {
  LOW: {
    pill: "bg-emerald-50 text-emerald-800 ring-emerald-600/20",
    dot: "bg-emerald-500",
  },
  MED: {
    pill: "bg-amber-50 text-amber-800 ring-amber-600/20",
    dot: "bg-amber-500",
  },
  HIGH: {
    pill: "bg-rose-50 text-rose-800 ring-rose-600/20",
    dot: "bg-rose-500",
  },
};

export function ComplexityBadge({
  label,
  score,
  simplificationLevel,
  probabilities,
  size = "sm",
}: ComplexityBadgeProps) {
  const upper = label.toUpperCase();
  const styles = STYLE_MAP[upper] ?? {
    pill: "bg-slate-100 text-slate-700 ring-slate-500/20",
    dot: "bg-slate-400",
  };

  const tooltip = probabilities
    ? `P(LOW)=${((probabilities.LOW ?? 0) * 100).toFixed(1)}% · P(MED)=${(
        (probabilities.MED ?? 0) * 100
      ).toFixed(1)}% · P(HIGH)=${((probabilities.HIGH ?? 0) * 100).toFixed(1)}%`
    : undefined;

  return (
    <span
      title={tooltip}
      className={`inline-flex items-center gap-1.5 rounded-full font-medium ring-1 ring-inset ${
        styles.pill
      } ${size === "md" ? "px-3 py-1 text-sm" : "px-2.5 py-0.5 text-xs"}`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${styles.dot}`} />
      <span className="font-semibold">{upper}</span>
      <span className="opacity-75">({score.toFixed(2)})</span>
      {simplificationLevel && (
        <span className="opacity-70">· {simplificationLevel}</span>
      )}
    </span>
  );
}

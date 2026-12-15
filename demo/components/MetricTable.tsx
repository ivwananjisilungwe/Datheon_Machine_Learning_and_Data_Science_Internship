import type { MetricRow } from "@/lib/types";

type Column = { key: keyof MetricRow; label: string; digits?: number; unit?: string };

type Props = {
  rows: MetricRow[];
  columns: Column[];
  caption?: string;
  highlight?: { key: keyof MetricRow; direction: "min" | "max" };
};

function format(value: unknown, digits = 4, unit = ""): string {
  if (value === null || value === undefined) return "—";
  if (typeof value !== "number") return String(value);
  const text = Math.abs(value) >= 1000
    ? value.toLocaleString("en-US", { maximumFractionDigits: 0 })
    : value.toFixed(digits);
  return `${text}${unit ? ` ${unit}` : ""}`;
}

/** Accessible metrics table; the best row is marked with a caption, not colour alone. */
export default function MetricTable({ rows, columns, caption, highlight }: Props) {
  const values = highlight
    ? rows.map((r) => r[highlight.key]).filter((v): v is number => typeof v === "number")
    : [];
  const best = values.length
    ? (highlight!.direction === "min" ? Math.min(...values) : Math.max(...values))
    : null;

  return (
    <div>
      <table className="metrics">
        {caption ? <caption className="section-label">{caption}</caption> : null}
        <thead>
          <tr>
            {columns.map((c) => (
              <th key={String(c.key)} scope="col" className={c.key === "model" ? "" : "num"}>
                {c.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const isBest =
              highlight && best !== null && row[highlight.key] === best;
            return (
              <tr key={row.model} className={isBest ? "best" : undefined}>
                {columns.map((c) => (
                  <td key={String(c.key)} className={c.key === "model" ? "" : "num"}>
                    {format(row[c.key], c.digits ?? 4, c.unit)}
                    {isBest && c.key === highlight!.key ? " ★" : ""}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
      {highlight ? (
        <p className="section-label">★ marks the best row for {highlight.key.replace("_", " ")}.</p>
      ) : null}
    </div>
  );
}

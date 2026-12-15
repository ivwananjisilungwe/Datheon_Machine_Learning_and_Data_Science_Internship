type Bar = { label: string; value: number; suffix?: string };

type Props = {
  bars: Bar[];
  title: string;
  caption: string;
  width?: number;
  height?: number;
  maxValue?: number;
};

/** Minimal dependency-free SVG bar chart with accessible text labels. */
export default function BarChart({
  bars,
  title,
  caption,
  width = 640,
  height = 240,
  maxValue,
}: Props) {
  const padding = { top: 16, right: 12, bottom: 34, left: 64 };
  const innerW = width - padding.left - padding.right;
  const innerH = height - padding.top - padding.bottom;
  const max = maxValue ?? Math.max(...bars.map((b) => b.value), 0.0001);
  const barWidth = innerW / bars.length;

  return (
    <figure className="figure">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`${title}. ${bars.map((b) => `${b.label}: ${b.value}`).join(", ")}`}
      >
        <title>{title}</title>
        {[0, 0.25, 0.5, 0.75, 1].map((fraction) => {
          const y = padding.top + innerH * (1 - fraction);
          return (
            <g key={fraction}>
              <line x1={padding.left} x2={width - padding.right} y1={y} y2={y}
                    stroke="#2e405f" strokeWidth={1} />
              <text x={padding.left - 8} y={y + 4} textAnchor="end" fontSize={11} fill="#9aabc4">
                {(max * fraction).toFixed(max < 1 ? 2 : 0)}
              </text>
            </g>
          );
        })}
        {bars.map((bar, i) => {
          const h = (bar.value / max) * innerH;
          const x = padding.left + i * barWidth + barWidth * 0.18;
          const y = padding.top + innerH - h;
          return (
            <g key={bar.label}>
              <rect x={x} y={y} width={barWidth * 0.64} height={Math.max(h, 1)}
                    rx={4} fill="#4cc38a" />
              <text x={x + barWidth * 0.32} y={y - 5} textAnchor="middle" fontSize={11} fill="#e6ecf5">
                {bar.value.toFixed(2)}{bar.suffix ?? ""}
              </text>
              <text x={x + barWidth * 0.32} y={height - 12} textAnchor="middle" fontSize={11} fill="#9aabc4">
                {bar.label}
              </text>
            </g>
          );
        })}
      </svg>
      <figcaption>{caption}</figcaption>
    </figure>
  );
}

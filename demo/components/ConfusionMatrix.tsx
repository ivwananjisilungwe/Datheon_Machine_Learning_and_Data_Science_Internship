type Props = {
  matrix: number[][];
  labels: string[];
  title: string;
};

/** Confusion matrix rendered as an accessible table with value-scaled shading. */
export default function ConfusionMatrix({ matrix, labels, title }: Props) {
  const max = Math.max(...matrix.flat(), 1);
  return (
    <figure className="figure">
      <table className="metrics" style={{ display: "table" }}>
        <caption className="section-label">
          {title} (rows = actual, columns = predicted)
        </caption>
        <thead>
          <tr>
            <th scope="col">actual \ predicted</th>
            {labels.map((l) => (
              <th key={l} scope="col" className="num">{l}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={labels[i]}>
              <th scope="row">{labels[i]}</th>
              {row.map((value, j) => (
                <td
                  key={`${i}-${j}`}
                  className="num"
                  style={{
                    background: `rgba(76, 195, 138, ${(value / max) * 0.45})`,
                    color: i === j ? "var(--accent)" : undefined,
                    fontWeight: i === j ? 600 : undefined,
                  }}
                >
                  {value}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </figure>
  );
}

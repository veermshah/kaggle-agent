import type { ReactNode } from "react";
import { formatScore, scoreDigits } from "@/lib/format";
import type { Direction } from "@/lib/snapshot";

export type DotRow = { key: string; label: ReactNode; detail?: ReactNode; value: number; strong?: boolean };

/** One dot per row on a shared, zoomed-in scale. Right is always better. The exact value is printed beside every row. */
export function DotPlot({ rows, direction }: { rows: DotRow[]; direction: Direction }) {
  const values = rows.map((r) => r.value);
  const min = Math.min(...values);
  const span = Math.max(...values) - min;
  const digits = Math.min(...values.map(scoreDigits));
  const x = (v: number) => {
    const share = (v - min) / span;
    return span ? 6 + (direction === "maximize" ? share : 1 - share) * 88 : 50;
  };
  return (
    <div className="dotplot">
      <ul>
        {rows.map((row) => (
          <li key={row.key} data-strong={row.strong || undefined}>
            <span className="dot-label">
              {row.label}
              {row.detail && <span className="quiet">{row.detail}</span>}
            </span>
            <span className="dot-track" aria-hidden="true">
              <span style={{ left: `${x(row.value)}%` }} />
            </span>
            <span className="dot-value">{formatScore(row.value, digits)}</span>
          </li>
        ))}
      </ul>
      {span > 0 && (
        <p className="dot-axis">
          <span aria-hidden="true" />
          <span className="better">Better →</span>
          <span aria-hidden="true" />
        </p>
      )}
    </div>
  );
}

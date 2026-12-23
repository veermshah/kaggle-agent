import type { ReactNode } from "react";
import { formatScore, scoreDigits } from "@/lib/format";
import type { Direction } from "@/lib/snapshot";

export type DotRow = { key: string; label: ReactNode; detail?: ReactNode; value: number; strong?: boolean };

/** One dot per row on a shared, zoomed-in scale. The exact value is printed beside every row. */
export function DotPlot({ rows, direction }: { rows: DotRow[]; direction: Direction }) {
  const values = rows.map((r) => r.value);
  const min = Math.min(...values);
  const span = Math.max(...values) - min;
  const digits = Math.min(...values.map(scoreDigits));
  const x = (v: number) => (span ? 6 + ((v - min) / span) * 88 : 50);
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
        <p className="dot-axis" data-direction={direction}>
          <span aria-hidden="true" />
          <span className="better">{direction === "maximize" ? "Better →" : "← Better"}</span>
          <span aria-hidden="true" />
        </p>
      )}
    </div>
  );
}

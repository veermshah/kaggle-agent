"use client";

import { useState, type KeyboardEvent, type PointerEvent } from "react";
import { formatDate, formatDateTime, formatScore, niceTicks, scoreDigits } from "@/lib/format";
import type { Competition } from "@/lib/snapshot";
import { useTimeZone } from "./clock";
import { tooltipPosition } from "./Sparkline";

/**
 * Best practice score so far, as a step line: it holds level until an experiment beats it.
 * Up is always better: when lower scores win, the scale is flipped.
 * Lines live in a stretched SVG and all text is HTML, so the chart fits any width without measuring it.
 */
export function StepChart({ competition, end }: { competition: Competition; end: number }) {
  const [active, setActive] = useState<number | null>(null);
  const timeZone = useTimeZone();
  const { progress, metric } = competition;

  if (progress.length === 0) {
    return <p className="empty">No finished experiments yet. The first score will start this chart.</p>;
  }

  const scores = progress.map((p) => p.score);
  const low = Math.min(...scores);
  const high = Math.max(...scores);
  const pad = (high - low || Math.abs(high) * 0.01 || 1) * 0.12;
  const domain = [low - pad, high + pad] as const;
  const { ticks, digits: tickDigits } = niceTicks(domain[0], domain[1]);
  const digits = Math.max(scoreDigits(high), tickDigits);

  const times = progress.map((p) => Date.parse(p.t));
  const start = times[0];
  const stop = Math.max(end, times[times.length - 1], start + 60_000);
  const x = (t: number) => ((t - start) / (stop - start)) * 100;
  const y = (score: number) => {
    const height = ((score - domain[0]) / (domain[1] - domain[0])) * 100;
    return metric.direction === "maximize" ? 100 - height : height;
  };

  const path = progress.reduce(
    (d, p, i) => (i === 0 ? `M${x(times[0])},${y(p.score)}` : `${d}H${x(times[i])}V${y(p.score)}`),
    "",
  );

  const last = progress.length - 1;
  const shown = active === null ? null : Math.min(active, last);
  const point = shown === null ? null : progress[shown];
  const gain = shown ? progress[shown].score - progress[shown - 1].score : null;
  const showTime = stop - start < 36 * 3_600_000;
  const xTicks = [0, 1 / 3, 2 / 3, 1].map((f) => new Date(start + f * (stop - start)).toISOString());

  function onPointer(event: PointerEvent<HTMLDivElement>) {
    const box = event.currentTarget.getBoundingClientRect();
    const target = start + ((event.clientX - box.left) / box.width) * (stop - start);
    setActive(times.reduce((best, t, i) => (Math.abs(t - target) < Math.abs(times[best] - target) ? i : best), 0));
  }

  function onKey(event: KeyboardEvent) {
    const from = shown ?? last;
    const next = { ArrowLeft: shown === null ? last : from - 1, ArrowRight: from + 1, Home: 0, End: last }[event.key];
    if (next !== undefined) {
      event.preventDefault();
      setActive(Math.min(last, Math.max(0, next)));
    } else if (event.key === "Escape") setActive(null);
  }

  return (
    <div className="stepchart">
      <div className="chart-body">
        <div className="y-axis" aria-hidden="true">
          {/* Invisible copy of the widest label: it sizes the column. */}
          <span className="sizer">{formatScore(high, tickDigits)}</span>
          {ticks.map((tick) => (
            <span key={tick} style={{ top: `${y(tick)}%` }}>
              {formatScore(tick, tickDigits)}
            </span>
          ))}
        </div>
        <div
          className="plot"
          tabIndex={0}
          role="group"
          aria-label={`Best practice score over time, ${progress.length} ${progress.length === 1 ? "record" : "records"}, now ${formatScore(progress[last].score, digits)}. Use the left and right arrow keys to read each one.`}
          onPointerMove={onPointer}
          onPointerDown={onPointer}
          onPointerLeave={(event) => event.pointerType === "mouse" && setActive(null)}
          onKeyDown={onKey}
          onBlur={() => setActive(null)}
        >
          <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
            {ticks.map((tick) => (
              <path className="grid" d={`M0,${y(tick)}H100`} key={tick} />
            ))}
            <path className="area" d={`${path}H100V100H0Z`} />
            <path className="line gpu" d={`${path}H100`} />
            {shown !== null && <path className="crosshair" d={`M${x(times[shown])},0V100`} />}
          </svg>
          {progress.map((p, i) => (
            <span
              className="marker"
              data-active={i === shown || undefined}
              data-latest={i === last || undefined}
              style={{ left: `${x(times[i])}%`, top: `${y(p.score)}%` }}
              aria-hidden="true"
              key={`${p.t}-${i}`}
            />
          ))}
          {point && shown !== null && (
            <div className="tooltip" style={tooltipPosition(x(times[shown]))}>
              <strong>{formatScore(point.score, digits)}</strong>
              {point.model_label && <span>{point.model_label}</span>}
              {gain !== null && <span>{formatScore(Math.abs(gain), digits)} better than before</span>}
              <span className="quiet">{formatDateTime(point.t, timeZone)}</span>
            </div>
          )}
        </div>
        <div className="x-axis" aria-hidden="true">
          {xTicks.map((iso, i) => (
            <span key={i}>
              {showTime && i === 0 && `${formatDate(iso, timeZone)}, `}
              {showTime
                ? new Intl.DateTimeFormat("en-GB", { hour: "2-digit", minute: "2-digit", timeZone }).format(new Date(iso))
                : formatDate(iso, timeZone)}
            </span>
          ))}
        </div>
      </div>
      <span className="visually-hidden" aria-live="polite">
        {point && `${formatScore(point.score, digits)}, ${point.model_label ?? ""}, ${formatDateTime(point.t, timeZone)}`}
      </span>
      <p className="chart-note">
        Up is better, and each dot is an experiment that set a new best.
        {metric.direction === "minimize" && " Lower scores win here, so the scale runs from high to low."} It is zoomed in,
        because the gains are small.
      </p>
      <details className="as-table">
        <summary>Show these scores as a table</summary>
        <table>
          <thead>
            <tr>
              <th scope="col">When</th>
              <th scope="col">Model</th>
              <th scope="col" className="number">
                Practice score
              </th>
            </tr>
          </thead>
          <tbody>
            {progress.toReversed().map((p, i) => (
              <tr key={`${p.t}-${i}`}>
                <td>{formatDateTime(p.t, timeZone)}</td>
                <td>{p.model_label ?? "–"}</td>
                <td className="number">{formatScore(p.score, digits)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  );
}

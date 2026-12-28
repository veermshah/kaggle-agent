"use client";

import { useState, type KeyboardEvent, type PointerEvent } from "react";
import { formatDateTime } from "@/lib/format";
import type { Machine } from "@/lib/snapshot";
import { useTimeZone } from "./clock";

type Point = Machine["history"][number];

const percent = (v: number | null) => (v === null ? "–" : `${Math.round(v)}%`);

/** GPU and CPU load over the last stretch. GPU is the story, so CPU stays in a neutral ink. */
export function Sparkline({ history, name }: { history: Point[]; name: string }) {
  const [active, setActive] = useState<number | null>(null);
  const timeZone = useTimeZone();
  if (history.length < 2) return <p className="spark quiet">The load chart starts after a few readings.</p>;

  const times = history.map((p) => Date.parse(p.t));
  const start = times[0];
  const span = times[times.length - 1] - start || 1;
  const x = (i: number) => ((times[i] - start) / span) * 100;
  const y = (v: number) => 100 - Math.min(100, Math.max(0, v));

  // A missing reading breaks the line instead of being drawn as zero.
  const line = (key: "gpu" | "cpu") =>
    history.reduce(
      (path, p, i) =>
        p[key] === null ? path : `${path}${i > 0 && history[i - 1][key] !== null ? "L" : "M"}${x(i)},${y(p[key])}`,
      "",
    );

  const hasGpu = history.some((p) => p.gpu !== null);
  const minutes = Math.max(1, Math.round(span / 60_000));
  const point = active === null ? null : history[Math.min(active, history.length - 1)];

  function onPointer(event: PointerEvent<HTMLDivElement>) {
    const box = event.currentTarget.getBoundingClientRect();
    const target = start + ((event.clientX - box.left) / box.width) * span;
    setActive(times.reduce((best, t, i) => (Math.abs(t - target) < Math.abs(times[best] - target) ? i : best), 0));
  }

  function onKey(event: KeyboardEvent) {
    const last = history.length - 1;
    const from = active ?? last;
    const next = { ArrowLeft: from - 1, ArrowRight: from + 1, Home: 0, End: last }[event.key];
    if (next !== undefined) {
      event.preventDefault();
      setActive(Math.min(last, Math.max(0, next)));
    } else if (event.key === "Escape") setActive(null);
  }

  return (
    <figure className="spark">
      <figcaption>
        <span>
          Load over the last {minutes} min
        </span>
        <span className="legend">
          {hasGpu && <span data-series="gpu">Graphics card</span>}
          <span data-series="cpu">Processor</span>
        </span>
      </figcaption>
      <div
        className="spark-plot"
        tabIndex={0}
        role="group"
        aria-label={`Load chart for ${name}. Use the left and right arrow keys to read values.`}
        onPointerMove={onPointer}
        onPointerDown={onPointer}
        // After a tap the reading stays up until the chart loses focus.
        onPointerLeave={(event) => event.pointerType === "mouse" && setActive(null)}
        onKeyDown={onKey}
        onBlur={() => setActive(null)}
      >
        <span className="spark-scale" aria-hidden="true">
          <span>100%</span>
          <span>0%</span>
        </span>
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          <path className="grid" d="M0,0H100M0,50H100M0,100H100" />
          <path className="line cpu" d={line("cpu")} />
          {hasGpu && <path className="line gpu" d={line("gpu")} />}
          {point && <path className="crosshair" d={`M${x(history.indexOf(point))},0V100`} />}
        </svg>
        {point && (
          <div className="tooltip" style={tooltipPosition(x(history.indexOf(point)))}>
            {hasGpu && (
              <span>
                <strong>{percent(point.gpu)}</strong> graphics card
              </span>
            )}
            <span>
              <strong>{percent(point.cpu)}</strong> processor
            </span>
            <span className="quiet">{formatDateTime(point.t, timeZone)}</span>
          </div>
        )}
        <span className="visually-hidden" aria-live="polite">
          {point && `Graphics card ${percent(point.gpu)}, processor ${percent(point.cpu)}`}
        </span>
      </div>
    </figure>
  );
}

/** Keeps a tooltip inside its chart by hanging it off whichever side has room. */
export const tooltipPosition = (x: number) => (x > 55 ? { right: `calc(${100 - x}% + 10px)` } : { left: `calc(${x}% + 10px)` });

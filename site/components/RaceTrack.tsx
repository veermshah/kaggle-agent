"use client";

import { useEffect, useRef, useState, type PointerEvent } from "react";
import { formatInt, ordinal } from "@/lib/format";
import { makeTrack, nearest, pointOn, positionOf, rankAt, type Track } from "@/lib/track";

/** Outside lane first. The same six colours are the --lane-* tokens in globals.css. */
const LANES = ["#ee6a2c", "#f5a11d", "#6db33f", "#1fa07a", "#2c8bd4", "#1c4e9e"];
const MAX_DOTS = 6000;
const PACK_MS = 2600;
const AGENT_MS = 3600;

type Tag = { left: number; top: number; side: "below" | "above" | "left" };

/** Steady pseudo-random numbers, so every redraw puts each team in the same spot. */
const noise = (n: number) => {
  const x = Math.sin(n * 127.1) * 43758.5453;
  return x - Math.floor(x);
};
const ease = (t: number) => 1 - (1 - Math.min(1, Math.max(0, t))) ** 3;

function drawLanes(ctx: CanvasRenderingContext2D, track: Track) {
  const { width, height, margin, radius, band, finish } = track;
  const lane = band / LANES.length;
  const line = (offset: number) => {
    ctx.beginPath();
    ctx.moveTo(-20, height - margin - offset);
    ctx.arcTo(width - margin - offset, height - margin - offset, width - margin - offset, height / 2, radius - offset);
    ctx.arcTo(width - margin - offset, margin + offset, 0, margin + offset, radius - offset);
    ctx.lineTo(-20, margin + offset);
    ctx.stroke();
  };
  LANES.forEach((color, i) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = lane + 0.5;
    line(lane * (i + 0.5));
  });
  ctx.strokeStyle = "rgb(255 255 255 / 0.85)";
  ctx.lineWidth = 1.25;
  for (let i = 0; i <= LANES.length; i++) line(lane * i);

  const square = lane / 2;
  for (let row = 0; row < LANES.length * 2; row++) {
    for (let col = 0; col < 2; col++) {
      ctx.fillStyle = (row + col) % 2 ? "#0e2a47" : "#ffffff";
      ctx.fillRect(finish - (col + 1) * square, margin + row * square, square, square);
    }
  }
}

/** Every team on the leaderboard as a dot, seen from above, with the agent at its real rank. */
export function RaceTrack({ rank, teams }: { rank: number | null; teams: number | null }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const shape = useRef<Track | null>(null);
  const shown = useRef(0);
  const [tag, setTag] = useState<Tag | null>(null);
  const [hover, setHover] = useState<{ x: number; y: number; rank: number } | null>(null);

  useEffect(() => {
    const element = canvas.current;
    const ctx = element?.getContext("2d");
    if (!element || !ctx) return;

    const count = rank && teams ? Math.min(teams, MAX_DOTS) : 0;
    const target = rank && teams ? positionOf(rank, teams) : 0;
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    // Only a page load runs the whole race. A new rank later moves the agent alone.
    const from = shown.current;
    const packRuns = from === 0;
    let frame = 0;
    let begun = 0;

    const draw = (ms: number) => {
      const track = shape.current;
      if (!track) return;
      const scale = window.devicePixelRatio || 1;
      ctx.setTransform(scale, 0, 0, scale, 0, 0);
      ctx.clearRect(0, 0, track.width, track.height);
      drawLanes(ctx, track);
      if (!count || !rank || !teams) return;

      const lane = track.band / LANES.length;
      const length = 2 * track.width + track.height;
      const dot = Math.min(2.7, Math.max(1, Math.sqrt((length * track.band) / count) * 0.23));
      for (const ahead of [false, true]) {
        ctx.fillStyle = ahead ? "#ffffff" : "rgb(14 42 71 / 0.55)";
        ctx.beginPath();
        for (let i = 0; i < count; i++) {
          const place = 1 + (i * (teams - 1)) / Math.max(1, count - 1);
          if (place < rank !== ahead) continue;
          const run = packRuns ? ease((ms - noise(i + 7) * 700) / (PACK_MS - 700)) : 1;
          const offset = lane * (Math.floor(noise(i) * LANES.length) + 0.2 + noise(i + 0.5) * 0.6);
          const p = pointOn(track, offset, positionOf(place, teams) * run);
          ctx.moveTo(p.x + dot, p.y);
          ctx.arc(p.x, p.y, dot, 0, 7);
        }
        ctx.fill();
      }

      shown.current = from + (target - from) * ease(ms / AGENT_MS);
      const me = pointOn(track, track.band / 2, shown.current);
      const size = Math.max(8, lane * 0.72);
      ctx.beginPath();
      ctx.arc(me.x, me.y, size + 4, 0, 7);
      ctx.fillStyle = "#0e2a47";
      ctx.fill();
      ctx.beginPath();
      ctx.arc(me.x, me.y, size, 0, 7);
      ctx.fillStyle = "#ffd21f";
      ctx.fill();
    };

    const placeTag = () => {
      const track = shape.current;
      if (!track || !count) return;
      const p = pointOn(track, track.band, target);
      const flat = track.width - track.margin - track.radius;
      const side = p.x > flat ? "left" : p.y < track.height / 2 ? "below" : "above";
      // Kept on the screen when the agent is right at the start or the finish.
      setTag({ left: side === "left" ? p.x : Math.max(56, p.x), top: p.y, side });
    };

    const step = (now: number) => {
      begun ||= now;
      draw(now - begun);
      if (now - begun < AGENT_MS) frame = requestAnimationFrame(step);
      else placeTag();
    };

    const resize = new ResizeObserver(() => {
      const { clientWidth: width, clientHeight: height } = element;
      const scale = window.devicePixelRatio || 1;
      element.width = Math.round(width * scale);
      element.height = Math.round(height * scale);
      const first = !shape.current || (!frame && !begun);
      shape.current = makeTrack(width, height, LANES.length);
      if (first && count && !still && from !== target) frame = requestAnimationFrame(step);
      else if (!begun || still || performance.now() - begun >= AGENT_MS) {
        draw(AGENT_MS);
        placeTag();
      }
    });
    resize.observe(element);
    return () => {
      resize.disconnect();
      cancelAnimationFrame(frame);
    };
  }, [rank, teams]);

  function onPointer(event: PointerEvent<HTMLDivElement>) {
    if (!shape.current || !teams || !rank) return;
    const box = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - box.left;
    const y = event.clientY - box.top;
    const position = nearest(shape.current, x, y);
    setHover(position === null ? null : { x, y, rank: rankAt(position, teams) });
  }

  return (
    <div className="track" onPointerMove={onPointer} onPointerLeave={() => setHover(null)} aria-hidden="true">
      <canvas ref={canvas} />
      {tag && (
        <span className="track-tag" data-side={tag.side} style={{ left: tag.left, top: tag.top }}>
          The agent
        </span>
      )}
      {hover && (
        <span className="track-hover" style={{ left: hover.x, top: hover.y }} data-flip={hover.x > 200 || undefined}>
          {ordinal(hover.rank)} of {formatInt(teams ?? 0)}
        </span>
      )}
    </div>
  );
}

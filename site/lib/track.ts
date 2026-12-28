/**
 * The running track around the headline: along the bottom edge, round the right side and back along the top.
 * A position is a fraction from 0 (last place, bottom left) to 1 (the finish line, top left).
 */
export type Track = { width: number; height: number; margin: number; band: number; radius: number; start: number; finish: number };

export function makeTrack(width: number, height: number, lanes: number): Track {
  const margin = width < 700 ? 8 : 16;
  const lane = Math.min(22, Math.max(9, width / 70));
  const band = lane * lanes;
  const radius = Math.max(band + 16, Math.min((height - 2 * margin) / 2, width * 0.36));
  return { width, height, margin, band, radius, start: width * 0.03, finish: Math.max(24, width * 0.035) };
}

/** The point at `position` on the line running `offset` px inside the track's outer edge. */
export function pointOn(track: Track, offset: number, position: number): { x: number; y: number } {
  const { width, height, margin, radius } = track;
  const cx = width - margin - radius;
  const r = radius - offset;
  const arc = (Math.PI / 2) * r;
  const side = Math.max(0, height - 2 * margin - 2 * radius);
  const out = cx - track.start;
  const back = cx - track.finish;
  let d = position * (out + arc + side + arc + back);

  if (d <= out) return { x: track.start + d, y: height - margin - offset };
  d -= out;
  if (d <= arc) return { x: cx + r * Math.sin(d / r), y: height - margin - radius + r * Math.cos(d / r) };
  d -= arc;
  if (d <= side) return { x: width - margin - offset, y: height - margin - radius - d };
  d -= side;
  if (d <= arc) return { x: cx + r * Math.cos(d / r), y: margin + radius - r * Math.sin(d / r) };
  return { x: cx - (d - arc), y: margin + offset };
}

/** First place stands on the finish line and last place at the start, with everyone else evenly between. */
export const positionOf = (rank: number, teams: number) => (teams > 1 ? 1 - (rank - 1) / (teams - 1) : 1);

export const rankAt = (position: number, teams: number) =>
  Math.min(teams, Math.max(1, Math.round((1 - position) * (teams - 1)) + 1));

/** The position nearest to a point, or null when the point is off the track. */
export function nearest(track: Track, x: number, y: number): number | null {
  const steps = 600;
  let best = 0;
  let distance = Infinity;
  for (let i = 0; i <= steps; i++) {
    const p = pointOn(track, track.band / 2, i / steps);
    const d = Math.hypot(p.x - x, p.y - y);
    if (d < distance) [best, distance] = [i / steps, d];
  }
  return distance <= track.band / 2 + 4 ? best : null;
}

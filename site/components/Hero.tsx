"use client";

import type { ReactNode } from "react";
import { formatInt, topPercent } from "@/lib/format";
import type { Competition, Snapshot } from "@/lib/snapshot";
import { RaceTrack } from "./RaceTrack";

type Race = Competition & { rank: number; teams: number };

/** Races with a standing. Open competitions come first, then whichever the agent is doing best in. */
function races(snapshot: Snapshot | null): Race[] {
  return (snapshot?.competitions ?? [])
    .flatMap((c) => (c.rank && c.teams ? [{ ...c, rank: c.rank, teams: c.teams }] : []))
    .sort((a, b) => Number(b.status === "live") - Number(a.status === "live") || a.rank / a.teams - b.rank / b.teams);
}

const shortTitle = (title: string) => title.split(" - ")[0];

export function Hero({
  snapshot,
  selected,
  onSelect,
  intro,
}: {
  snapshot: Snapshot | null;
  selected: string | null;
  onSelect: (slug: string) => void;
  intro: ReactNode;
}) {
  const all = races(snapshot);
  const race = all.find((c) => c.slug === selected) ?? all[0];
  return (
    <div className="hero">
      <RaceTrack key={race?.slug ?? "none"} rank={race?.rank ?? null} teams={race?.teams ?? null} />
      <div className="hero-field">
        <div className="intro">
          {intro}
          {snapshot && <Totals totals={snapshot.agent.totals} />}
        </div>
        <div className="standing-now">
          <Bib race={race} />
          {all.length > 1 && (
            <div className="race-picker" role="group" aria-label="Show the race for">
              {all.map((c) => (
                <button type="button" aria-pressed={c === race} onClick={() => onSelect(c.slug)} key={c.slug}>
                  {shortTitle(c.title)}
                </button>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

/** The race number pinned to a runner's shirt. Here the number is the agent's rank. */
function Bib({ race }: { race: Race | undefined }) {
  return (
    <div className="bib">
      <span className="bib-lanes" aria-hidden="true" />
      {race ? (
        <>
          <p className="bib-number" data-long={race.rank > 999 || undefined}>
            <span className="visually-hidden">Rank </span>
            {formatInt(race.rank)}
          </p>
          <p>
            of {formatInt(race.teams)} teams in <strong>{shortTitle(race.title)}</strong>
          </p>
          <p className="bib-note">
            {race.status === "practice" ? "Practice competition, " : race.status === "live" ? "Open now, " : "Finished, "}
            top {topPercent(race.rank, race.teams)}%
          </p>
        </>
      ) : (
        <>
          <p className="bib-number">?</p>
          <p>No rank yet. Kaggle gives the agent one after its first submission.</p>
        </>
      )}
    </div>
  );
}

function Totals({ totals }: { totals: Snapshot["agent"]["totals"] }) {
  const some = (n: number, one: string) => `${formatInt(n)} ${one}${n === 1 ? "" : "s"}`;
  const hours = Math.round(totals.compute_hours);
  return (
    <p>
      So far: <strong>{some(totals.experiments, "experiment")}</strong>
      {hours > 0 && (
        <>
          , <strong>{some(hours, "hour")}</strong> of computing
        </>
      )}{" "}
      and <strong>{some(totals.submissions, "submission")}</strong> to Kaggle.
    </p>
  );
}

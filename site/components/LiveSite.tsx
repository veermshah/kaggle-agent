"use client";

import { useState, type ReactNode } from "react";
import { formatInt, ordinal } from "@/lib/format";
import type { Snapshot } from "@/lib/snapshot";
import { ActivityFeed } from "./ActivityFeed";
import { AnswerSheet } from "./AnswerSheet";
import { ClockProvider } from "./clock";
import { Competitions } from "./CompetitionPanel";
import { ExperimentLog } from "./ExperimentLog";
import { MachinePanel } from "./MachinePanel";
import { useLive } from "./useLive";

type Props = {
  initial: Snapshot | null;
  serverNow: number;
  initialCompetition: string | null;
  intro: ReactNode;
  explainer: ReactNode;
};

export function LiveSite({ initial, serverNow, initialCompetition, intro, explainer }: Props) {
  const { snapshot, unreachable } = useLive(initial, serverNow);
  const [selected, setSelected] = useState(initialCompetition);

  function select(slug: string) {
    setSelected(slug);
    const url = new URL(window.location.href);
    url.searchParams.set("competition", slug);
    window.history.replaceState(null, "", url);
  }

  return (
    <ClockProvider serverNow={serverNow}>
      <div className="hero">
        <div className="intro">{intro}</div>
        <AnswerSheet snapshot={snapshot} unreachable={unreachable} />
        {snapshot && <Summary snapshot={snapshot} />}
      </div>
      {snapshot && (
        <>
          <MachinePanel machine={snapshot.machine} generatedAt={snapshot.generated_at} />
          <Competitions snapshot={snapshot} selected={selected} onSelect={select} />
        </>
      )}
      <div className={snapshot ? "split" : undefined}>
        {snapshot && <ActivityFeed snapshot={snapshot} />}
        {explainer}
      </div>
      {snapshot && <ExperimentLog snapshot={snapshot} />}
    </ClockProvider>
  );
}

/** The short answer to "is it any good?": its best rank in an open competition, then how much work that took. */
function Summary({ snapshot }: { snapshot: Snapshot }) {
  const { totals } = snapshot.agent;
  const [best] = snapshot.competitions
    .flatMap((c) => (c.status === "live" && c.rank && c.teams ? [{ ...c, rank: c.rank, teams: c.teams }] : []))
    .sort((a, b) => a.rank / a.teams - b.rank / b.teams);
  const some = (n: number, one: string, many = `${one}s`) => `${formatInt(n)} ${n === 1 ? one : many}`;
  const hours = Math.round(totals.compute_hours);
  return (
    <div className="summary">
      {best && (
        <p className="summary-rank">
          It ranks{" "}
          <strong>
            {ordinal(best.rank)} of {formatInt(best.teams)} teams
          </strong>{" "}
          in {best.title}.
        </p>
      )}
      <p>
        So far it has run <strong>{some(totals.experiments, "experiment")}</strong>
        {hours > 0 && (
          <>
            {" "}
            over <strong>{some(hours, "hour")}</strong> of computing
          </>
        )}{" "}
        and sent <strong>{some(totals.submissions, "submission")}</strong> across{" "}
        <strong>{some(totals.competitions, "competition")}</strong>.
      </p>
    </div>
  );
}

"use client";

import { useState, type ReactNode } from "react";
import type { Snapshot } from "@/lib/snapshot";
import { ActivityFeed } from "./ActivityFeed";
import { ClockProvider } from "./clock";
import { Competitions } from "./CompetitionPanel";
import { ExperimentLog } from "./ExperimentLog";
import { Hero } from "./Hero";
import { MachinePanel } from "./MachinePanel";
import { Training } from "./Training";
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
      <Hero snapshot={snapshot} selected={selected} onSelect={select} intro={intro} />
      <Training snapshot={snapshot} unreachable={unreachable} />
      {snapshot && (
        <>
          <MachinePanel machine={snapshot.machine} generatedAt={snapshot.generated_at} />
          <Competitions snapshot={snapshot} selected={selected} onSelect={select} />
        </>
      )}
      <div className={snapshot ? "split" : "single"}>
        {snapshot && <ActivityFeed snapshot={snapshot} />}
        {explainer}
      </div>
      {snapshot && <ExperimentLog snapshot={snapshot} />}
    </ClockProvider>
  );
}

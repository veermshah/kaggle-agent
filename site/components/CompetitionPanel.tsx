"use client";

import { useRef, type KeyboardEvent } from "react";
import { formatDate, formatInt, formatScore, formatSpan, isBetter, ordinal, topPercent } from "@/lib/format";
import type { Competition, Snapshot, Submission } from "@/lib/snapshot";
import { byStanding } from "@/lib/status";
import { TimeAgo, useClock, useTimeZone } from "./clock";
import { DotPlot, type DotRow } from "./DotPlot";
import { StepChart } from "./StepChart";
import { Term } from "./Term";

const statusLabel = { live: "Open", practice: "Practice", finished: "Finished" } as const;

/** An open competition with nothing done in it yet has only just been joined. */
const tabLabel = (c: Competition) =>
  c.status === "live" && c.experiments === 0 && c.submissions === 0 ? "Just joined" : statusLabel[c.status];

const taskText = {
  binary: "The task: answer yes or no for every row of a table.",
  multiclass: "The task: put every row of a table into one of several categories.",
  regression: "The task: predict a number for every row of a table.",
} as const;

export function Competitions({
  snapshot,
  selected,
  onSelect,
}: {
  snapshot: Snapshot;
  selected: string | null;
  onSelect: (slug: string) => void;
}) {
  const tabs = useRef<HTMLDivElement>(null);
  const competitions = [...snapshot.competitions].sort(byStanding);
  const current = competitions.find((c) => c.slug === selected) ?? competitions[0];

  function onKey(event: KeyboardEvent) {
    const index = competitions.indexOf(current);
    const last = competitions.length - 1;
    const next = {
      ArrowLeft: index ? index - 1 : last,
      ArrowRight: index < last ? index + 1 : 0,
      Home: 0,
      End: last,
    }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    onSelect(competitions[next].slug);
    tabs.current?.querySelectorAll("button")[next]?.focus();
  }

  return (
    <section id="competitions" aria-labelledby="competitions-title">
      <h2 id="competitions-title">Its races</h2>
      {!current ? (
        <p className="empty">The agent hasn’t entered a competition yet.</p>
      ) : (
        <>
          {competitions.length > 1 && (
            <div className="tabs" role="tablist" aria-label="Competitions" ref={tabs} onKeyDown={onKey}>
              {competitions.map((c) => (
                <button
                  type="button"
                  role="tab"
                  id={`tab-${c.slug}`}
                  aria-selected={c === current}
                  aria-controls="competition"
                  tabIndex={c === current ? 0 : -1}
                  onClick={() => onSelect(c.slug)}
                  key={c.slug}
                >
                  <span>{c.title}</span>
                  <span className="quiet">{tabLabel(c)}</span>
                </button>
              ))}
            </div>
          )}
          <div
            id="competition"
            {...(competitions.length > 1 && { role: "tabpanel", "aria-labelledby": `tab-${current.slug}` })}
          >
            <CompetitionPanel
              // Remounting resets chart state when switching.
              key={current.slug}
              competition={current}
              submissions={snapshot.submissions.filter((s) => s.competition === current.slug)}
              chartEnd={chartEnd(current, snapshot)}
            />
          </div>
        </>
      )}
    </section>
  );
}

/**
 * An open competition's chart runs up to now. Otherwise it stops at the last experiment, so days in which the
 * agent was working on something else don't squash the part worth seeing.
 */
function chartEnd(c: Competition, snapshot: Snapshot): number {
  if (c.status === "live") return Date.parse(snapshot.generated_at);
  return Math.max(
    0,
    ...snapshot.experiments.flatMap((e) => (e.competition === c.slug && e.finished_at ? [Date.parse(e.finished_at)] : [])),
  );
}

function CompetitionPanel({
  competition: c,
  submissions,
  chartEnd,
}: {
  competition: Competition;
  submissions: Submission[];
  chartEnd: number;
}) {
  if (c.format === "judged") return <JudgedPanel competition={c} />;
  const started = c.experiments > 0 || c.submissions > 0;
  return (
    <>
      <div className="competition-intro">
        <h3>{c.title}</h3>
        <p>
          <Deadline competition={c} /> {c.about ? `The task: ${c.about[0].toLowerCase()}${c.about.slice(1)}` : c.task && taskText[c.task]}
        </p>
        <p>
          Scored by <strong>{c.metric.label}</strong>. {c.metric.explain}
          {!/(higher|lower) is better/i.test(c.metric.explain ?? "") &&
            (c.metric.direction === "maximize" ? " Higher is better." : " Lower is better.")}
        </p>
        <p>
          <a href={c.url}>See this competition on Kaggle</a>
        </p>
      </div>

      <div className="standing">
        <Rank competition={c} />
        <Scores competition={c} />
      </div>

      {started ? (
        <>
          <div className="block">
            <h4>Best practice score over time</h4>
            <StepChart competition={c} end={chartEnd} />
          </div>

          <div className="two-up">
            <div className="block">
              <h4>Best score from each kind of model</h4>
              <Models competition={c} />
            </div>
            <div className="block">
              <h4>Sent to Kaggle</h4>
              <Submissions competition={c} submissions={submissions} />
            </div>
          </div>
        </>
      ) : (
        <p className="empty">The agent has only just joined. Its first scores will show up here.</p>
      )}
    </>
  );
}

/** People grade these, so there is no leaderboard, practice score or rank to draw. */
function JudgedPanel({ competition: c }: { competition: Competition }) {
  return (
    <div className="competition-intro">
      <h3>{c.title}</h3>
      <p>
        <Deadline competition={c} /> {c.about && `The task: ${c.about[0].toLowerCase()}${c.about.slice(1)}`}
      </p>
      <p>
        <strong>Judged by people, not by a leaderboard.</strong> {c.metric.explain}
      </p>
      <p>
        <a href={c.url}>See this competition on Kaggle</a>
      </p>
    </div>
  );
}

function Deadline({ competition: c }: { competition: Competition }) {
  const timeZone = useTimeZone();
  const left = useClock((now) => {
    const ms = c.deadline ? Date.parse(c.deadline) - now : 0;
    return ms > 0 ? formatSpan(ms) : null;
  });
  if (c.status === "practice") return <>A practice competition with no end date.</>;
  if (c.status === "finished") return <>Finished{c.deadline && ` on ${formatDate(c.deadline, timeZone)}`}.</>;
  if (!c.deadline) return <>Open now.</>;
  const date = formatDate(c.deadline, timeZone);
  return left ? (
    <>
      Open now, with <strong>{left} left</strong> (closes {date}).
    </>
  ) : (
    <>Closed on {date}. Final results are pending.</>
  );
}

function Rank({ competition: c }: { competition: Competition }) {
  const top = topPercent(c.rank, c.teams);
  if (!c.rank) {
    return (
      <div className="rank">
        <h4>Rank</h4>
        <p className="figure-text">Not ranked</p>
        <p>
          {c.submissions === 0
            ? "The agent hasn’t sent anything to this competition yet."
            : "Kaggle hasn’t reported a rank for this competition."}
          {c.teams ? ` ${formatInt(c.teams)} teams are taking part.` : ""}
        </p>
      </div>
    );
  }
  return (
    <div className="rank">
      <h4>{c.status === "finished" ? "Rank" : "Current rank"}</h4>
      <p>
        <span className="figure">{ordinal(c.rank)}</span>
        {c.teams ? <> of {formatInt(c.teams)} teams</> : null}
      </p>
      {top !== null && c.teams ? (
        <>
          <div className="field" aria-hidden="true">
            <span style={{ left: `${c.teams > 1 ? ((c.teams - c.rank) / (c.teams - 1)) * 100 : 100}%` }} />
          </div>
          <div className="field-ends quiet" aria-hidden="true">
            <span>Last</span>
            <span>1st</span>
          </div>
          <p>
            That is in the <strong>top {top}%</strong>.
          </p>
        </>
      ) : null}
    </div>
  );
}

function Scores({ competition: c }: { competition: Competition }) {
  const rows: DotRow[] = [];
  if (c.best_cv !== null) {
    rows.push({ key: "cv", label: <Term name="practice">Practice score</Term>, detail: "graded by itself", value: c.best_cv, strong: true });
  }
  if (c.best_public !== null) {
    rows.push({ key: "public", label: <Term name="public">Public score</Term>, detail: "graded by Kaggle", value: c.best_public, strong: true });
  }
  if (c.best_private !== null) {
    rows.push({ key: "private", label: <Term name="private">Final score</Term>, detail: "graded by Kaggle", value: c.best_private, strong: true });
  }
  if (c.leader_score !== null) {
    rows.push({ key: "leader", label: "First place", detail: c.status === "finished" ? undefined : "at the moment", value: c.leader_score });
  }
  // Once a competition ends, the leader's score and the agent's may come from different leaderboards.
  const mine = c.status === "finished" ? null : c.best_public;
  return (
    <div className="scores">
      <h4>Best scores</h4>
      {rows.length ? (
        <>
          <DotPlot rows={rows} direction={c.metric.direction} />
          {mine !== null && c.leader_score !== null && (
            <p>
              {isBetter(c.leader_score, mine, c.metric.direction)
                ? `The agent is ${formatScore(Math.abs(c.leader_score - mine))} behind first place.`
                : "The agent has the best score."}
              {c.status === "practice" && c.leader_score === (c.metric.direction === "minimize" ? 0 : 1) &&
                " A perfect score here almost always means looking up the answers, which are public."}
            </p>
          )}
        </>
      ) : (
        <p className="empty">No scores yet.</p>
      )}
    </div>
  );
}

function Models({ competition: c }: { competition: Competition }) {
  const scored = c.models.flatMap((m) => (m.best_cv === null ? [] : [{ ...m, best_cv: m.best_cv }]));
  if (!scored.length) return <p className="empty">No model has finished yet.</p>;
  const hasEnsemble = scored.some((m) => m.model === "ensemble");
  return (
    <>
      <DotPlot
        direction={c.metric.direction}
        rows={scored.map((m, i) => ({
          key: m.model,
          label: m.label,
          detail: m.runs === 1 ? "1 run" : `${formatInt(m.runs)} runs`,
          value: m.best_cv,
          strong: i === 0,
        }))}
      />
      {hasEnsemble && (
        <p>
          An <Term name="ensemble">ensemble</Term> is several models combined.
        </p>
      )}
    </>
  );
}

function Submissions({ competition: c, submissions }: { competition: Competition; submissions: Submission[] }) {
  if (!submissions.length) {
    return (
      <p className="empty">
        Nothing sent yet. The agent submits only when a new model beats the best one it has already sent.
      </p>
    );
  }
  const showFinal = submissions.some((s) => s.private !== null);
  return (
    <table className="submissions">
      <thead>
        <tr>
          <th scope="col">Submission</th>
          <th scope="col" className="number">
            Practice
          </th>
          <th scope="col" className="number">
            {showFinal ? "Final" : "Public"}
          </th>
        </tr>
      </thead>
      <tbody>
        {submissions.map((s) => {
          const score = showFinal ? (s.private ?? s.public) : s.public;
          return (
            <tr key={s.id}>
              <td>
                {s.model_label ?? "Model"}
                <span className="meta">
                  {s.submitted_at && <TimeAgo at={s.submitted_at} />}
                  {s.by === "human" && <span>Sent by hand</span>}
                </span>
              </td>
              <td className="number">{formatScore(s.cv)}</td>
              <td className="number">
                {s.status === "error" ? (
                  <span className="bad">Rejected</span>
                ) : score === null ? (
                  <span className="quiet">Being graded</span>
                ) : (
                  <span className={score === (showFinal ? c.best_private : c.best_public) ? "highlight" : undefined}>
                    {formatScore(score)}
                  </span>
                )}
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

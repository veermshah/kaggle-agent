"use client";

import { useState } from "react";
import { formatDuration, formatInt, formatScore } from "@/lib/format";
import type { Experiment, Snapshot } from "@/lib/snapshot";
import { bubbleRole } from "@/lib/status";
import { TimeAgo } from "./clock";

const PAGE = 15;

const filters = {
  all: { label: "All", test: () => true },
  best: { label: "New bests", test: (e: Experiment) => e.new_best },
  done: { label: "Finished", test: (e: Experiment) => e.status === "succeeded" },
  failed: { label: "Failed", test: (e: Experiment) => e.status === "failed" || e.status === "timeout" },
} as const;

type Filter = keyof typeof filters;

const statusText: Record<Experiment["status"], string> = {
  queued: "Queued",
  running: "Running",
  succeeded: "Finished",
  failed: "Failed",
  timeout: "Ran out of time",
};

export function ExperimentLog({ snapshot }: { snapshot: Snapshot }) {
  const [slug, setSlug] = useState("");
  const [filter, setFilter] = useState<Filter>("all");
  const [limit, setLimit] = useState(PAGE);
  const titles = new Map(snapshot.competitions.map((c) => [c.slug, c.title]));
  const { totals } = snapshot.agent;

  const inScope = snapshot.experiments.filter((e) => !slug || e.competition === slug);
  const rows = inScope.filter(filters[filter].test);
  const visible = rows.slice(0, limit);
  const mixed = new Set(visible.map((e) => e.competition)).size > 1;

  return (
    <section id="experiments" aria-labelledby="experiments-title">
      <h2 id="experiments-title">Every experiment</h2>
      <p className="lead">
        Most ideas don’t help. The agent tries them anyway, keeps what works and remembers what didn’t.
        {totals.experiments > snapshot.experiments.length &&
          ` These are the latest ${formatInt(snapshot.experiments.length)} of ${formatInt(totals.experiments)}.`}
      </p>

      <div className="filters">
        {snapshot.competitions.length > 1 && (
          <label>
            Competition
            <select
              name="competition"
              value={slug}
              onChange={(event) => {
                setSlug(event.target.value);
                setLimit(PAGE);
              }}
            >
              <option value="">All competitions</option>
              {snapshot.competitions.map((c) => (
                <option value={c.slug} key={c.slug}>
                  {c.title}
                </option>
              ))}
            </select>
          </label>
        )}
        <div className="segments" role="group" aria-label="Show">
          {(Object.keys(filters) as Filter[]).map((key) => (
            <button
              type="button"
              aria-pressed={filter === key}
              onClick={() => {
                setFilter(key);
                setLimit(PAGE);
              }}
              key={key}
            >
              {filters[key].label} <span className="tabular">{inScope.filter(filters[key].test).length}</span>
            </button>
          ))}
        </div>
      </div>

      {rows.length === 0 ? (
        <p className="empty">
          {snapshot.experiments.length === 0 ? "No experiments yet." : "No experiments match these filters."}
        </p>
      ) : (
        <table className="experiments">
          <thead>
            <tr>
              <th scope="col">Experiment</th>
              <th scope="col" className="wide">
                Model
              </th>
              <th scope="col" className="wide number">
                Took
              </th>
              <th scope="col" className="number">
                Practice score
              </th>
            </tr>
          </thead>
          <tbody>
            {visible.map((e) => {
              const at = e.finished_at ?? e.created_at;
              return (
                <tr key={e.id} data-status={e.status} data-best={e.new_best || undefined}>
                  <td>
                    <span className="bubble small" data-role={bubbleRole(e)} aria-hidden="true" />
                    <div>
                      <p>{e.plain ?? `${e.model_label ?? "Model"} experiment`}</p>
                      {e.note && <p className="note">The idea: {e.note}</p>}
                      <p className="meta">
                        {e.seconds !== null && <span className="narrow">Took {formatDuration(e.seconds)}</span>}
                        {at && <TimeAgo at={at} />}
                        {mixed && <span>{titles.get(e.competition) ?? e.competition}</span>}
                      </p>
                    </div>
                  </td>
                  <td className="wide">{e.model_label ?? "–"}</td>
                  <td className="wide number">{formatDuration(e.seconds)}</td>
                  <td className="number">
                    {e.status === "succeeded" ? (
                      <>
                        <span className={e.new_best ? "highlight" : undefined}>{formatScore(e.cv)}</span>
                        {e.new_best && <span className="meta">New best</span>}
                      </>
                    ) : (
                      <span className={e.status === "failed" || e.status === "timeout" ? "bad" : "quiet"}>
                        {statusText[e.status]}
                      </span>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
      {rows.length > limit && (
        <button type="button" className="button" onClick={() => setLimit(limit + 30)}>
          Show {Math.min(30, rows.length - limit)} more
        </button>
      )}
    </section>
  );
}

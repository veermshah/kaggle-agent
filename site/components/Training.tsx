"use client";

import { formatClock, formatDuration, formatInt, formatScore } from "@/lib/format";
import type { Experiment, RunningJob, Snapshot } from "@/lib/snapshot";
import { bubbleRole, liveState, progressForm, secondsLeft, stateLabel } from "@/lib/status";
import { TimeAgo, useClock } from "./clock";
import { Term } from "./Term";

/**
 * The agent's current work, drawn as running lanes. Each round of cross-validation is a lane, split into the parts
 * of the data. The part the model is tested on is the gap in its lane.
 */
export function Training({ snapshot, unreachable }: { snapshot: Snapshot | null; unreachable: boolean }) {
  const state = useClock((now) => (snapshot ? liveState(snapshot, now) : null));

  if (!snapshot || !state) {
    return (
      <section className="training" aria-labelledby="now">
        <h2 id="now">
          Waiting for the agent’s first update
        </h2>
        <p>
          {unreachable
            ? "This page can’t reach its data right now. It tries again every 10 seconds."
            : "Nothing has been sent yet, so there is nothing to show. This page checks every 10 seconds and will fill in by itself."}
        </p>
      </section>
    );
  }

  // The agent sends the job its headline names first.
  const [main, ...others] = snapshot.running;
  const offline = state === "offline";

  return (
    <section className="training" aria-labelledby="now" data-state={state}>
      <div className="training-status">
        <span className="status">
          <span className="status-dot" aria-hidden="true" />
          {stateLabel[state]}
        </span>
        <span className="quiet">
          {offline ? "Last seen " : "Updated "}
          <TimeAgo at={snapshot.generated_at} />
        </span>
      </div>

      <div aria-live="polite">
        <h2 id="now">
          {offline ? "The agent isn’t running right now" : snapshot.agent.headline}
        </h2>
      </div>

      {offline ? (
        <p>
          Its computer may be off, busy or disconnected. Everything on this page is from its last update, which said:
          “{snapshot.agent.headline}”.
        </p>
      ) : main ? (
        <Job job={main} generatedAt={snapshot.generated_at} />
      ) : (
        <p>
          {state === "idle"
            ? "No model is training. The agent starts again when there is new work in its queue."
            : "No model is training at this moment. The agent is reading its past results to pick the next experiment."}
        </p>
      )}

      {(offline || !main) && <Recent experiments={snapshot.experiments} />}

      {!offline && others.length > 0 && (
        <ul className="other-jobs">
          {others.map((job) => (
            <li key={job.id}>
              <span>
                Also running: <strong>{job.model_label ?? "a model"}</strong>
                {job.resource && ` on the ${job.resource.toUpperCase()}`}
              </span>
              {job.folds_total && progressForm(job) === "rounds" ? (
                <Laps done={job.folds_done ?? 0} total={job.folds_total} />
              ) : (
                <span className="quiet">
                  {job.folds_total ? `${job.folds_done ?? 0} of ${job.folds_total} steps done` : "In progress"}
                </span>
              )}
            </li>
          ))}
        </ul>
      )}

      {unreachable && (
        <p className="notice" role="status">
          Can’t reach the server. Showing the last update and trying again every 10 seconds.
        </p>
      )}
    </section>
  );
}

function Job({ job, generatedAt }: { job: RunningJob; generatedAt: string }) {
  const form = progressForm(job);
  const total = job.folds_total ?? 0;
  const done = Math.min(job.folds_done ?? 0, total);
  return (
    <>
      {form === "rounds" && <Rounds done={done} total={total} />}
      {form === "steps" && <Steps done={done} total={total} />}
      {form === "rounds" ? (
        <p className="caption">
          Before racing, a model runs {total} practice rounds. Each one hides a different part of the data, trains on the
          rest, then tests the model on the hidden part. The average is its <Term name="practice">practice score</Term>.
        </p>
      ) : (
        job.plain && <p className="caption">{job.plain}</p>
      )}
      <Timing job={job} generatedAt={generatedAt} />
    </>
  );
}

const testLabel = { graded: "Tested", testing: "Hidden", waiting: "Hidden" } as const;

function Rounds({ done, total }: { done: number; total: number }) {
  const indexes = Array.from({ length: total }, (_, i) => i);
  return (
    <div className="lanes" role="img" aria-label={`${done} of ${total} rounds finished`}>
      {indexes.map((round) => {
        const status = round < done ? "graded" : round === done ? "testing" : "waiting";
        return (
          <div className="lane" data-status={status} key={round}>
            <span className="lane-name">
              <strong>Round {round + 1}</strong>
              <span>{{ graded: "Finished", testing: "Running now", waiting: "Up next" }[status]}</span>
            </span>
            <span className="lane-parts">
              {indexes.map((part) => (
                <span data-role={part === round ? "test" : "study"} key={part}>
                  {part === round && testLabel[status]}
                </span>
              ))}
            </span>
          </div>
        );
      })}
    </div>
  );
}

function Laps({ done, total }: { done: number; total: number }) {
  return (
    <span className="laps">
      <span aria-hidden="true">
        {Array.from({ length: total }, (_, i) => (
          <span data-done={i < done || undefined} key={i} />
        ))}
      </span>
      <span className="quiet">
        {done} of {total} rounds
      </span>
    </span>
  );
}

/** With nothing training, the sheet shows how the latest experiments went instead. */
function Recent({ experiments }: { experiments: Experiment[] }) {
  const recent = experiments.filter((e) => e.status !== "queued" && e.status !== "running").slice(0, 20);
  if (!recent.length) return null;
  const best = recent.filter((e) => e.new_best).length;
  const failed = recent.filter((e) => e.status !== "succeeded").length;
  const [latest] = recent;
  return (
    <div className="recent">
      <h3>{recent.length === 1 ? "Its latest experiment" : `Its latest ${recent.length} experiments`}</h3>
      <div className="recent-bubbles" aria-hidden="true">
        {recent.toReversed().map((e) => (
          <span className="bubble" data-role={bubbleRole(e)} key={e.id} />
        ))}
      </div>
      <ul className="key">
        <li>
          <span className="bubble small" data-role="best" aria-hidden="true" /> {best} new best{best === 1 ? "" : "s"}
        </li>
        <li>
          <span className="bubble small" data-role="done" aria-hidden="true" /> {recent.length - best - failed} no better
        </li>
        {failed > 0 && (
          <li>
            <span className="bubble small" data-role="failed" aria-hidden="true" /> {failed} failed
          </li>
        )}
      </ul>
      <p>
        The most recent: {latest.plain ?? latest.model_label ?? "an experiment"}
        {latest.cv !== null && (
          <>
            {" "}
            It scored <strong>{formatScore(latest.cv)}</strong>.
          </>
        )}
      </p>
    </div>
  );
}

function Steps({ done, total }: { done: number; total: number }) {
  return (
    <div className="steps">
      {total <= 60 && (
        <div className="bubbles steps-bubbles" aria-hidden="true">
          {Array.from({ length: total }, (_, i) => (
            <span className="bubble small" data-role={i < done ? "done" : i === done ? "now" : "todo"} key={i} />
          ))}
        </div>
      )}
      <p>
        <strong>
          {formatInt(done)} of {formatInt(total)}
        </strong>{" "}
        steps done
      </p>
    </div>
  );
}

function Timing({ job, generatedAt }: { job: RunningJob; generatedAt: string }) {
  const elapsed = useClock((now) => (job.started_at ? formatClock((now - Date.parse(job.started_at)) / 1000) : null));
  const left = useClock((now) => {
    const seconds = secondsLeft(job, generatedAt, now);
    if (seconds === null) return null;
    if (seconds < 60) return "Less than a minute";
    return `About ${formatDuration(Math.ceil(seconds / 60) * 60)}`;
  });
  return (
    <dl className="timing">
      {job.model_label && (
        <div>
          <dt>Model</dt>
          <dd>{job.model_label}</dd>
        </div>
      )}
      {elapsed && (
        <div>
          <dt>Running for</dt>
          <dd className="tabular">{elapsed}</dd>
        </div>
      )}
      {left && (
        <div>
          <dt>Time left</dt>
          <dd>{left}</dd>
        </div>
      )}
      {job.resource && (
        <div>
          <dt>Runs on</dt>
          <dd>{job.resource === "gpu" ? "Graphics card" : "Processor"}</dd>
        </div>
      )}
    </dl>
  );
}

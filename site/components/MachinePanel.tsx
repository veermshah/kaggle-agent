"use client";

import type { Machine, OtherMachine } from "@/lib/snapshot";
import { isOffline } from "@/lib/status";
import { TimeAgo, useClock } from "./clock";
import { Sparkline } from "./Sparkline";

const gb = (mb: number) => (mb / 1024).toFixed(1);
const shortName = (name: string) => name.replace(/^NVIDIA (GeForce )?/, "");

type Load = Pick<Machine, "gpu" | "cpu_pct" | "ram_pct" | "history">;

/** Every computer the agent runs on, one row each. */
export function MachinePanel({ machine, generatedAt }: { machine: Machine; generatedAt: string }) {
  const stale = useClock((now) => isOffline(generatedAt, now));
  const { gpu } = machine;
  return (
    <section className="machine" aria-label="The computers">
      <Computer
        id="machine"
        name={gpu ? shortName(gpu.name) : "The computer"}
        note={gpu ? "The graphics card doing the running" : "The machine doing the running"}
        load={machine}
        stale={stale}
      />
      {machine.others.map((other, i) => (
        <OtherComputer key={other.name} id={`machine-${i + 2}`} machine={other} stale={stale} />
      ))}
    </section>
  );
}

function OtherComputer({ id, machine, stale }: { id: string; machine: OtherMachine; stale: boolean }) {
  const name = shortName(machine.name);
  if (!machine.online) {
    return (
      <div className="computer">
        <div className="machine-load">
          <h2 id={id}>{name}</h2>
          <p>A second computer, for the long jobs</p>
          <p>
            Out of reach right now.
            {machine.read_at && (
              <>
                {" "}
                Last heard from <TimeAgo at={machine.read_at} />.
              </>
            )}
          </p>
        </div>
      </div>
    );
  }
  const working = machine.agent_busy
    ? "Running a long job for the agent"
    : (machine.gpu?.util_pct ?? machine.cpu_pct ?? 0) >= 10
      ? "Busy with other work"
      : "Free for the next long job";
  return <Computer id={id} name={name} note={working} load={machine} stale={stale} />;
}

function Computer({ id, name, note, load, stale }: { id: string; name: string; note: string; load: Load; stale: boolean }) {
  const { gpu } = load;
  const main = gpu ? gpu.util_pct : load.cpu_pct;
  const facts: [string, string | null][] = [
    [
      "Graphics memory",
      gpu && gpu.mem_used_mb !== null && gpu.mem_total_mb !== null
        ? `${gb(gpu.mem_used_mb)} of ${gb(gpu.mem_total_mb)} GB`
        : null,
    ],
    ["Temperature", gpu && gpu.temp_c !== null ? `${Math.round(gpu.temp_c)} °C` : null],
    ["Power draw", gpu && gpu.power_w !== null ? `${Math.round(gpu.power_w)} W` : null],
    ["Processor", gpu && load.cpu_pct !== null ? `${Math.round(load.cpu_pct)}% busy` : null],
    ["System memory", load.ram_pct !== null ? `${Math.round(load.ram_pct)}% full` : null],
  ];

  return (
    <div className="computer">
      <div className="machine-load">
        <h2 id={id}>{name}</h2>
        <p>{note}</p>
        {main === null ? (
          <p className="quiet">No load reading in the last update.</p>
        ) : (
          <>
            <p>
              <span className="figure">{Math.round(main)}%</span> {stale ? "busy at the last update" : "busy"}
            </p>
            <div
              className="meter"
              role="meter"
              aria-label={`${name}: ${gpu ? "graphics card" : "processor"} load`}
              aria-valuenow={Math.round(main)}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <span style={{ width: `${Math.min(100, Math.max(0, main))}%` }} />
            </div>
          </>
        )}
      </div>
      <Sparkline history={load.history} name={name} />
      <dl className="facts">
        {facts.map(
          ([label, value]) =>
            value && (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{value}</dd>
              </div>
            ),
        )}
      </dl>
    </div>
  );
}

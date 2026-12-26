"use client";

import type { Machine } from "@/lib/snapshot";
import { isOffline } from "@/lib/status";
import { useClock } from "./clock";
import { Sparkline } from "./Sparkline";

const gb = (mb: number) => (mb / 1024).toFixed(1);

export function MachinePanel({ machine, generatedAt }: { machine: Machine; generatedAt: string }) {
  const stale = useClock((now) => isOffline(generatedAt, now));
  const { gpu } = machine;
  const main = gpu ? gpu.util_pct : machine.cpu_pct;
  const facts: [string, string | null][] = [
    [
      "Graphics memory",
      gpu && gpu.mem_used_mb !== null && gpu.mem_total_mb !== null
        ? `${gb(gpu.mem_used_mb)} of ${gb(gpu.mem_total_mb)} GB`
        : null,
    ],
    ["Temperature", gpu && gpu.temp_c !== null ? `${Math.round(gpu.temp_c)} °C` : null],
    ["Power draw", gpu && gpu.power_w !== null ? `${Math.round(gpu.power_w)} W` : null],
    ["Processor", gpu && machine.cpu_pct !== null ? `${Math.round(machine.cpu_pct)}% busy` : null],
    ["System memory", machine.ram_pct !== null ? `${Math.round(machine.ram_pct)}% full` : null],
  ];

  return (
    <section className="machine" aria-labelledby="machine">
      <div className="machine-load">
        <h2 id="machine">{gpu ? gpu.name.replace(/^NVIDIA GeForce /, "") : "The computer"}</h2>
        <p>{gpu ? "The graphics card doing the running" : "The machine doing the running"}</p>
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
              aria-label={gpu ? "Graphics card load" : "Processor load"}
              aria-valuenow={Math.round(main)}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <span style={{ width: `${Math.min(100, Math.max(0, main))}%` }} />
            </div>
          </>
        )}
      </div>
      <Sparkline history={machine.history} />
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
    </section>
  );
}

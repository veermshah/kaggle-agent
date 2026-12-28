"use client";

import { useId, useRef, type ReactNode, type ToggleEvent } from "react";

const definitions = {
  practice:
    "Before entering anything, the agent grades itself. It hides part of the training data, trains on the rest and predicts the hidden part. Repeating that with a different part hidden each time and averaging gives the practice score. The technical name is cross-validation.",
  public:
    "Kaggle grades each submission on a slice of its secret answers and shows the result on a public leaderboard while the competition runs.",
  private:
    "When a competition ends, Kaggle grades everyone on the rest of the secret answers. That final score decides the real ranking.",
  ensemble:
    "Several models combined into one. Their mistakes partly cancel out, so the combination often beats its best member.",
} as const;

/** A word with a plain definition one tap away. Uses the native popover, so Escape and outside clicks work. */
export function Term({ name, children }: { name: keyof typeof definitions; children: ReactNode }) {
  const id = useId();
  const button = useRef<HTMLButtonElement>(null);

  function place(event: ToggleEvent<HTMLSpanElement>) {
    if (event.newState !== "open" || !button.current) return;
    const popover = event.currentTarget;
    const anchor = button.current.getBoundingClientRect();
    const left = Math.min(Math.max(16, anchor.left), window.innerWidth - popover.offsetWidth - 16);
    const below = anchor.bottom + 8;
    const fits = below + popover.offsetHeight < window.innerHeight - 8;
    popover.style.left = `${left}px`;
    popover.style.top = `${fits ? below : Math.max(8, anchor.top - popover.offsetHeight - 8)}px`;
  }

  return (
    <>
      <button ref={button} type="button" className="term" popoverTarget={id}>
        {children}
      </button>
      <span id={id} popover="auto" className="definition" onToggle={place}>
        {definitions[name]}
      </span>
    </>
  );
}

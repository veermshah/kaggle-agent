# How to write the next variant

1. **Read before you change anything.** `memory.md`, then `history.md`, `failures.md` and the parent's experiments. Fill
   in the result of the last entry in `memory.md`: did the change do what was expected, and if not, why?
2. **Find where score is lost.** Compare the scores at 25%, 50% and 100% of the budget. Low early means the first
   experiments are poorly chosen or too slow. Flat later means time goes to ideas that do not help. Count the seconds
   each kind of experiment took and what it gained.
3. **State one hypothesis**: the cause, the change, and which numbers should move. Prefer a cause seen on several tasks.
4. **Change one thing.** With one change the result tells you something. Combine changes only after each has worked.
5. **Prefer general rules.** Decide from what any competition has (rows, columns, task type, time used, results so far),
   never from a task's name or from constants tuned to one table. If a rule helps one task only, it is probably luck.
6. **Mind the generations left.** Many left: try a bold idea, a failure still teaches. Three or fewer: small, safe steps
   on what has already worked.
7. **Check the code by reading it again.** You cannot run it, and a policy that crashes wastes the generation. Handle the
   first round (no experiments yet), failed experiments and missing values.
8. **Write it down.** Add an entry to `memory.md`: the hypothesis, the change, the expected effect. Keep it short, and
   merge old entries into lessons when the file grows past about 100 lines.

If this procedure itself wasted effort or missed something, improve it here. The next editor follows your version.

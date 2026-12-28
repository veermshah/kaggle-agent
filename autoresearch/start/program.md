# Research program

This file belongs to the person who runs the competition. The agent reads it before every attempt and cannot change it.

- Make one clear change per attempt, so that its result teaches something. Say what you expect and why.
- First look for what the current model cannot see: interactions, encodings, a target transform, structure in how the
  data was made. Tuning comes later.
- When three attempts of one kind have failed, change the kind: another model family, another view of the data.
- A model that makes different errors is worth more in the final blend than a slightly better copy of what we have.
- Simpler is better at an equal score. Removing code that does nothing is progress.
- Anything fitted to labels (target encoding, feature selection, stacking) needs folds inside data.X.

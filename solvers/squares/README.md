# squares: packings for Kaggle's "Squares in Squares"

For every n from 1 to 1,000, pack n unit squares into the smallest square. The score is the sum of
`side / sqrt(n) - 1`. This crate searches for packings; `verify.py` scores a submission file independently.

    cargo build --release
    ./target/release/squares                     # lists the commands
    ./target/release/squares force --state DIR --threads 6 --max-seconds 3600
    ./target/release/squares score --state DIR
    ./target/release/squares export --state DIR --csv submission.csv
    python -c "from solvers.squares.verify import verify; print(verify('submission.csv'))"   # from the repo root

A state is a directory with the best packing per n (`n/0457.txt`), gadgets, the ribbon library and unfinished
layouts (`pool/`). Files are only replaced by certified better ones, so any run can be stopped and started again,
and `merge --state A --from B` combines two machines. Do not run two processes on one state at the same time.

## How it searches

Write n = K² + D and side = K + f. The good packings are a plain lattice with one or two ribbons of tilted squares.

1. `strip.rs`, `library.rs`: ribbons for a w x h box, with an exact staircase programme on both sides, and a search over
   angle and phase for the smallest f per shape and surplus (`grow`, then `gadgets` for the LP).
2. `compose.rs`: chains ribbons along a staircase and picks the best chain for every n (`compose`).
3. `force.rs`: the part that finds the records. It takes the packing of a neighbouring box, repeats (or removes) a strip
   of height 1 in both directions, and squeezes the result into a side slightly below the best one. Overlap is an
   energy, minimised by L-BFGS with local moves. This carries over designs, such as two ribbons that interlock
   at a corner, to sizes that do not have them yet. Every record opens new starts for the next sizes.
4. `slp.rs`: sequential linear programming brings a layout that fits to its exact optimum.
5. `verify.rs`: a packing is stored only if the text that would be submitted passes the metric's test in double-double
   arithmetic. Contacts that cannot be proved are refused, as the metric does.

## Credits

The fault-line composition follows Chris Deotte's public description, the force-guided search and starting from n + 1 follow
Ross Wade's public notes, inflation of ribbons is discussed in the public notebook "Growing packings: shared fractions
and bands". The code here is written from those descriptions; none of it is copied.

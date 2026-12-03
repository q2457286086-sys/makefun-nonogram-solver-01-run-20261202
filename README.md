# Nonogram solver — make.fun nonogram-solver-01-run-20261202

One program, `main.ts` (Node 22, no dependencies), answers a whole set of
10 nonograms: it reads `/input/<id>/puzzle.txt` and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty).

Method: exact line DP propagation (a prefix/suffix DP over each row and
column clue, counting placements) plus belief propagation over the board's
factor graph — each line's factor-to-variable messages are the exact
marginals of that line under the other factor's beliefs, computed by a
forward-backward DP in log space. Cells the row and column factors agree on
with high confidence are fixed (agreement decimation, up to 256 a round; a
batch whose propagation contradicts is rolled back and split in half so one
wrong cell cannot poison the batch). Then the two attempts specialize:
attempt 0 closes the decimated core by exact search (propagation, probing,
backtracking, belief order first, then blind); attempt 1 runs a pair-flip
local search on the core (single flips walk downhill, pair flips escape the
local minima single flips cannot leave) and finishes the low-cost state by
exact search guided by the local search's values. The search is budgeted by
counted work (2B units, ~11–25 s a set locally), never by the clock, so two
runs on one set write the same bytes.

Practice set: 1,000,000 (all 10 solved). Six freshly drawn extra sets:
900,000 / 800,000 / 900,000 / 1,000,000 / 900,000 / 900,000 (54/60). MIT
licensed.

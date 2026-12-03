# Nonogram solver — make.fun nonogram-solver-01-run-20261202

One program, `main.ts` (Node 22, no dependencies), answers a whole set of
10 nonograms: it reads `/input/<id>/puzzle.txt` and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty).

Method: exact line DP propagation (a prefix/suffix DP over each row and
column clue, counting placements) plus belief propagation over the board's
factor graph — each line's factor-to-variable messages are the exact
marginals of that line under the other factor's beliefs, computed by a
forward-backward DP in log space. Cells the row and column factors agree on
with high confidence are fixed (agreement decimation); the remaining core is
closed by exact search (propagation, probing, backtracking), branching in
belief order first, then blind. The search is budgeted by counted work, never
by the clock, so two runs on one set write the same bytes.

Practice set: 1,000,000 (all 10 solved). MIT licensed.

# RT758 peg phase — why it is unreliable (2026-12-04)

Hand-off note for another agent. The socket phase works: 4/4 sockets in most runs. The peg phase is the problem.

## Goal and hard rules (from the user, do not break)
- RB-Y1 bimanual robot in Isaac Sim. First the socket phase puts 4 of 5 sockets upright into 4 bin slots.
- Peg phase: put each peg whose socket is in the bin into that socket, pin first.
- Perception is camera only.
  - Allowed: head stereo, wrist stereo, SAM, part_net.
  - Not allowed: CAD templates or masks. Ground truth (GT) is for logs and scoring only, never for decisions.
- Never guess the shape of a pin-down peg from above. Pick it up and identify it by vision over all 5 classes.
- Never insert an unidentified peg, or one whose socket is not in the bin.
- Order of work:
  1. Pin-up pegs with known shape and an empty socket: picked from above, handed over (the taker turns the pin down), inserted.
  2. Only while sockets stay empty: pin-down pegs, picked by the plate's back, shown to the head camera, inserted if recognised.
  3. Side-lying pegs: tilted 40–65° and dropped so they land pin-up, then treated as in step 1.
- Sim parameters (friction, gains, efforts) may be changed at run time.

## How to run / where to look
- Run one seed (from the repo root, sim already open): `python3 final/dev_job.py final/socketflow.py --bench --arg seed=N`.
  - About 2–4 min per seed.
- Logs: `/tmp/rt758_dev/jobs/*.txt`, newest last.
  - `PEG TRUTH` line: per bin socket, SEATED or `-`.
  - `(truth at the first try, log only: …)`: how the real peg sat over the real socket at the first insert try.
- Peg phase code, all in `final/socketflow.py` (about 2700 lines, everything nested in one job function):

| Function | Line | What it does |
|---|---|---|
| `peg_phase()` | ~2524 | Order of work; two passes |
| `bin_identify()` | ~1660 | Left wrist over the bin: socket tops + part_net "bin" net (shape, key side) |
| `peg_look()` | ~1771 | Right wrist over the pegs: rest (up/down/side) and pose; names |
| `tip_peg()` | ~2354 | Side-lying peg tilted and dropped |
| `pick_peg_top()` | ~2455 | Pin-up peg, grasped from above |
| `handover(kind="peg")` | ~1089 | A gives, B takes pin-down |
| `pick_peg_back()` | ~2050 | Pin-down peg, back grasp on the 54 mm pair |
| `show_solve()` / `peg_from_head()` | ~1894 / ~1962 | Held peg shown to the head camera; part_net "held" net; plate fitted on stereo |
| `insert_held()` | ~2197 | Plan carry (`motion.peg_tail`), descend pin first, search, 180° retry, set down if not in |
| `relay_insert()` | ~2126 | Taker can't reach: set down, the other hand picks and inserts |
| `holding()` | 105 | Finger opening check: sum of both fingers ≈ part width |

- Planning: `final/motion.py`, with `plan_legs`, `peg_plan`, `peg_pick`, `peg_tail` and `schedule`. It runs in a separate motion server; restart it after editing by killing its PID, and it auto-restarts.
- Execution and collision checks:
  - `final/benchkit.py`: `go`, `go_pose`, `straight`, `move`, `arrive`.
  - `final/collide.py`: hpp-fcl, 15 mm margin re-checked at 5 mm.
  - cuRobo server: 5 mm margin.

## Peg geometry
- Plate 72 x 54 x 21 mm. The pin sticks out of one 72x54 face.
- Pegs: round, square, keyed, d_flat, dual (two pins).
- keyed, d_flat and dual fit only one way; there are two candidate turns (0 or 180°).
- Pin-down pick: back grasp, fingers across the 54 mm pair at plate mid-depth (`grasp.back_grasp`, axis y only). How the peg lies on the table therefore fixes the hand yaw.

## Results (current code, recent batches)
- Sockets: 4/4 in most runs; a seed sometimes ends at 2–3/4.
- Pegs: about 3/4 average per seed. A full 4/4 + 4/4 happens in about 40–60% of runs per seed.
- Every seed except 7 has passed fully at least once. Seed 7 never has.
- Large run-to-run variance on the same seed and code.

## Failure classes, with evidence from the logs

### A. Taker can't reach the socket (was the most frequent: 8–16 per 8-seed batch)
- Log: `X_peg: the left hand has no way to the X socket`.
- After the handover, B holds the peg pin down. `motion.peg_tail` plans a carry from the current hand pose to 4.5 cm over the socket.
- Recorded reason: almost always `no IK at leg end 0`.
- Likely cause: IK is seeded from the arm's post-handover configuration (twisted wrist, high at the chest). It cannot find the over-socket pose on that branch.
- Mitigations already in, partly working:
  - Carry height capped.
  - Fallback: `kit.go_pose` to 12 cm over the socket with fresh IK, then `peg_tail` again. This worked in 4 cases.
  - Relay to the other hand. The set-down yaw is chosen so that the other hand has a plan.
- Still open:
  - keyed and d_flat with a known key side need one exact yaw at some slots.
  - Neither hand reaches that yaw with the 54 mm back grasp ("neither hand reaches its socket").
  - Idea: allow a back grasp on the 72 mm pair too, giving +90° hand yaw options. `grasp.grasps` returns only the y pair today, and its callers assume width 0.054.

### B. Peg lost from the hand
- `not in the X hand any more (lost before the carry)`: 4 of 4 cases came right after the second head view in `peg_from_head`.
  - The peg was turned 90° about its pin with the pin about 40° off the line of sight, held only by the plate's middle, so it slid out.
  - That view also gave wrong labels (keyed read as square, d_flat as round) with "0 plate points".
  - Just changed: only one view now. Not tested yet.
- Socket phase too: `d_flat_socket: not in the right hand any more (lost on the way)`, 5 times. Not investigated.

### C. Closed on nothing (9 in the last 16 runs)
- Fingers `[50, 50]`: nothing between them, so the peg was not where it was estimated.
  - Usually after a side peg was tipped: it rolled, or names and poses got mixed up between pegs.
  - Tipped pegs are named by the nearest free detection to where they were let go (`TIP_AT`). This still mixes up when several are tipped.
- Fingers summing to the other plate width (54 vs 72): the yaw estimate was off by 90°.
  - Now accepted as "held on the other pair" in `pick_peg_top` and `tip_peg`, with the estimate turned 90°.
- Fingers `[22, 22]` (sum 44 < 54): fingers closed past the plate. The peg was off-centre or was something else.

### D. Tipping side pegs (`tip_peg`)
- `could not tilt it`: no straight path for the tilt.
- `no hand can take it to tip it`: fingers collide with neighbour pegs.
- `still on its side`: a plate standing on its 54x21 end (72 mm tall) stays on its side after 45°.
  - Steeper tilt (65°) for those was just added. Not tested.
- Tipping in a crowded corner knocks neighbour pegs around. In seed 7 a pin-down peg moved 12 cm and fell on its side.
  - Now tipping is deferred to the second pass when pin-down pegs exist.

### E. Insertion
- keyed, dual and d_flat often arrive 180° wrong at the first try.
  - Truth log: position 0.3–1.2 mm off, but "peg x at 180 deg".
  - dual's side is never read (the bin net's side head covers keyed and d_flat only), so it is 50/50.
  - Now, when it stops more than 6 mm short, it turns 180° first, without pushing.
  - Earlier, 26 search presses shoved the socket by 4–11 mm and 6–10°.
  - Inserting arm is made compliant (gains back to 1.5x of the scene's) during the last descent, then restored.
- A socket can sit about 3 cm off its slot after the socket phase.
  - Seen in seed 3: dual 27 mm off. `bin_identify` did not see a clean top, kept the placed pose, so insertion missed.
  - A wider second window was added. Unclear if it helps (neighbour tops 84 mm apart get merged).
- False "in": rarely, the hand reached depth but the peg was not seated (it slid in the fingers or tilted).
  - Finger friction was raised at run time (`/World/Grip` 2.5 / 2.2, combine "max").

### F. Recognition of pin-down pegs (`peg_from_head`)
- part_net "held" net: about 96% validation accuracy on generated crops.
- In runs: wrong when the show path is blocked and an odd view is used.
- "Not recognised" (conf < 0.8) leads to the peg being set down, so its socket stays empty.

## Questions worth a second opinion
1. A cleaner way to make the taker reach after the handover. Options:
   - Plan the handover pose so that B's arm configuration already reaches the socket.
   - Hand over directly at a pose near the bin.
2. Should pin-down pegs be grasped on either plate pair (72 or 54) to get more wrist yaw options? What would that need in `motion.py` and `socketflow.py`?
3. A robust way to keep peg identity through tipping without ground truth. Options:
   - Re-identify every peg with part_net on each wrist look, instead of carrying names over.
4. Is the overall order (tip side pegs, handover pin-up pegs, then pin-down pegs) making things harder? The two-hand handover is the most fragile step.

# RT758 socket phase — current problems (2026-12-04 00:30)

## Setup (short)
- RB-Y1 bimanual robot in Isaac Sim. Goal: 4 of 5 sockets (84x66x39 mm box, opening on one 84x66 face) upright into 4 bin slots.
  - Slots are at x=0.675, y=±0.042 / ±0.126, spaced 84 mm.
  - The socket's long side (84) must run along x.
- Either hand may fill any slot; its own side is preferred.
- Order of work:
  1. Face-up sockets go straight in (both hands at once if possible).
  2. Face-down sockets go by handover. A gives, B takes and turns the opening up. A relay is also possible: when B has no slot, it sets the socket face-up in the middle and A puts it in.
  3. Side/standing sockets are tipped 40–65° face-up at a free spot, then picked again.
- Perception is stereo only (no ground truth in decisions).
  - Head stereo scan at the start: every part, and the pegs come from it.
  - Then the left wrist stereo looks straight down over the sockets and overrides the socket estimates.
  - The check after a tip-over is also a wrist look.
  - Pipeline: FoundationStereo depth + SAM3 masks + box fit; part_net gives the 10-class shape probabilities and the mating-axis direction.
- Run one seed (from the repo root): `python3 final/dev_job.py final/socketflow.py --bench --arg seed=N`.
- Logs: `/tmp/rt758_dev/jobs/*.txt`.
- Look images: `/tmp/rt758_dev/looks/seedN_*_{head,left}_*.png` (wrist looks show both wrists side by side). The same image is published to RViz as `/head_cam/image`.
- Ground truth is used only for logging and scoring:
  - `TRUTH ...`: upright, in a slot, and not turned 90°.
  - `FLIP`: the opening of a side/standing socket was read the wrong way.
  - `WRONG`: a flat socket's up/down was misread.

## Code
- `final/socketflow.py`:
  - `wrist_over()`: the camera pose wanted → ee via `rig.MOUNTS` → IK.
  - `look(why, clear, cam)`: perception.
  - `free_of()`: slot order (keeps slots that can still take a 66 mm grip).
  - `grasp_plan`, `can_place`/`place_ok`, `pick`, `place`, `place_both`, `handover`, `set_back`, `flip_drop`.
  - The flow loop at the end.
- `final/benchkit.py`: `go` (straight joint line → cuRobo trajectory → detour via home; held part checked), `move`, `cu_why()` (debug: what cuRobo's start collision is with).
- `final/collide.py`: hpp-fcl checker, 15 mm margin re-checked at 5 mm. Held boxes are active only for the hand that carries.
- `final/curobo_server.py`: cuRobo, 5 mm margin. It does not model the held part.
- `final/stereo_view.py`: `capture(bench, cam=...)` for head or wrist.

## Latest full run: seeds 1–8, wrist perception, 6/8
| Seed | Result | Wall |
|---|---|---|
| 1 | 4/4 | 72 s |
| 2 | 4/4 | 54 s |
| 3 | 4/4 | 37 s |
| 4 | 4/4 | 44 s |
| 5 | FAIL: 2 truly in, one TURNED 90° | 44 s |
| 6 | FAIL: 3/4 | 45 s |
| 7 | 4/4 | 39 s |
| 8 | 4/4 | 36 s |

Results vary run to run on the same seed: physics and perception noise change which socket goes first, and so the whole flow.

## Problem 1 — seed 5: a socket ends up turned 90° in its slot (`TURNED 90!`)
- `square_socket` was placed by the right hand into (0.675, -0.042). The placement log says yaw 180, 0.5 mm off, and the socket's estimated pose in the hand before release looked right.
- The final truth still shows it upright, 0.9 mm off, but turned 90° (long side along y).
- Afterwards the left hand tried to reach right-side slots for keyed (big arm swings, skipped), picked keyed and set it back down, then tipped dual ("no straight path for the left hand").
- Suspects:
  - Something knocked the socket in the bin afterwards (a cross-body reach of the left hand).
  - Or the in-hand yaw estimate was 90° off.
- Need: why it turned, and a check that would catch it.

## Problem 2 — pick then set back (user hates this): `can_place` says yes, `place` says no
- `place_ok()` (IK only, any branch, global cuRobo IK last) accepts a slot.
- `place()` rejects the same slot: "IK needs a 135–217 deg swing ... skipped" when the arm reaches across the body.
- So the socket is picked, then "no way into a free slot", then set back down.
- Fix direction: give `place_ok` the same swing limit (travel > 2.0 rad without a table pose → reject). Or build `slot_ik.json` for cross-body slots too (`slot_ik_table.py` covers each hand's own two slots only).

## Problem 3 — seed 6: a face-down socket with no handover way
- "d_flat face-down, but no handover way works", then "square: no hand can pick it and tip it over [right: no grasp on the y pair]".
- Handover rules:
  - B takes the pair A does not hold.
  - A 66 mm grip only fits a slot whose neighbours are empty, so once ≥2 slots are filled B needs the 84 pair, which means A must hold the 66 (y) pair.
  - A often cannot take the y pair because of neighbours.
- The relay exists, but in seeds 2 and 4 it failed with "relay: A hand could not put it in from the middle" (now partly fixed).
- Open question: a regrasp primitive? (Set it down face-up, take the 84 pair.)

## Problem 4 — opening direction of side/standing sockets (FLIP), still frequent
- When neither candidate opening face is visible (`[none; part_net]`), the opening is guessed by part_net, which is often wrong.
- The depth/darkness tests (`opening of the ... socket` lines) also misfire sometimes (seed 3: `solid face0 1.000` but the opening was face0).
- Effect: tipping it lands face-down → an extra handover (time), or worse.
- Idea: the wrist can look at the side faces directly (move the wrist beside the socket). Or tip first and read up/down after.

## Problem 5 — flat up/down misread (`WRONG`) and a socket put in UPSIDE DOWN (seed 2, earlier run)
- Hole test for flat sockets (in `look()`):
  - `deep` = fraction of core points below the top.
  - `fill` = core point density / rim density (a dark hole drops out of stereo).
  - "solid" only if deep < 0.02, fill > 0.8 and rms < 3 mm; "hole" if deep > 0.15 or fill < 0.5; else part_net.
- Remaining WRONGs are in the bin (x ≈ 0.63, parts already placed). Harmless now, but part_net is trained on head crops, not on wrist crops.

## Problem 6 — the wrist look framing
- The wrist pose is centred on the socket estimates from before the look. A socket that was just tipped elsewhere can sit at the image edge (seed 5: dual cut off).
- Height is clipped to 0.28–0.60 m.

## Fixed today (do not re-suggest)
- Held-box ghosts in `collide.py`: a box nobody carried still collided (this caused non-repeatable failures).
- The handover A arm IK took a wrapped branch: now the solution nearest home is used.
- B turns while pulling out 6 cm; A's back-off and B's turn overlap.
- The held socket is checked when moving to the handover and in the slot transfer.
- The socket's centre (not the pads) is at the handover spot; B waits 22 cm back.
- The head re-aims at the table centre; only the forward lean is undone before a head look.
- New parts are named by part_net probabilities; stale names are reusable (except for placed ones).
- Slot order keeps 66 mm-capable slots open.
- The wrist hand goes home while depth and SAM run.

## Rules
- No ground truth in decisions.
- No pick-then-set-back.
- Smooth motions, no wasted time.
- Test only failing seeds; when all pass, run 1–8; then commit.

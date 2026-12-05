# Round 14 release (`astra/round14`)

Socket-phase code as measured in round 14 on 2026-12-05. The defaults in
`tools/session.py` and `final/socketflow.py` are the round-14 settings; no flags
are needed to get them.

## What is in round 14

Round 13 plus:

- **Pre-grasp GPU placement check** (`curobo_client.valid_in_scene`,
  `motion.placement_preview`): a grasp is chosen only if the cuRobo scene also
  accepts a bin placement for it, and the checked endpoint seeds the later slot
  search.
- **Wrist rescan skipped when the head scan is good** (`final/initial_head_quality.py`):
  if all five head-camera sockets pass the point/fit/silhouette/axis gates, the
  initial left-wrist scan is skipped (calibration RGB frames are still reused by
  the CNN). Both arms are then sent home, which the wrist scan used to do.
  Measured motor velocity caps are applied from the start of the run.
  The old behaviour is the job option `initial_wrist=always`
  (`final/dev_job.py ... --arg initial_wrist=always`; `tools/session.py` does not expose it).

Tried in round 14 and **not** included: per-segment path retiming
(`joint_path_clock`). It shortened approaches (1.63 s → 1.15 s) but joints lagged
up to 10.8° and the hand stopped 78 mm above the grasp.

## Measured (12 seeds, encoder noise + calibration, sockets only)

| | round 13 | round 14 |
|---|---|---|
| sockets in bin | 53/60 | 54/60 |
| seeds with 5/5 | 8 | 8 |
| mean wall time | 79.6 s | 78.2 s |
| first socket in bin (median) | 19.9 s | 18.8 s |
| sockets in bin within 70 s | 44/60 | 43/60 |

Each seed was run once; per-seed results vary by ±2 sockets between runs of the
same code, so the success numbers above are not separable from round 13.

Command used for the measurement (socket phase only):

```bash
python3 tools/session.py run --seed 0 --box 0 --side 0 --no-pegs
```

Full task with the default socket→peg switch (`--box 4 --side 2`):

```bash
python3 tools/session.py run --seed 0
```

## Not in git: needed on the machine

A fresh clone also needs these local folders (see "로컬 준비" in `README_ASTRA.md`):

| path | size | contents |
|---|---|---|
| `models/` | ~3.9 GB | SAM3, FoundationStereo, FoundationPose, EfficientViT weights |
| `final/models/` | ~150 MB | part_net / hand_net weights |
| `third_party/` | ~330 MB | vendored model code |
| `runtime/` | ~110 MB | course sim runtime |
| `.venv_motion`, `.venv_perception`, `.venv_ffs` | | Python environments (`.venv_ffs` is a link to `rby1_fast_astra/.venv_ffs`) |
| Isaac Sim 6.0 | | `~/isaacsim-6.0.0` |

After editing any `final/*.py` while the simulator is running, delete the
matching `final/__pycache__/*.pyc` (or restart with `tools/session.py stop-sim`)
so the dev server does not keep running stale bytecode.

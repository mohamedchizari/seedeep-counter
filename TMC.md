# Turning-movement counts (experimental)

Scripts that count the vehicles at one intersection from a fixed camera, by approach (NB, SB, EB, WB) and movement (left, through, right; U-turns are not counted), in 15-minute bins: the layout of a turning-movement count. They sit beside the counter as `counter/tmc*.py`, with tools in `eval/` and `tools/` and camera settings in `configs/`. They have their own requirements (`counter/requirements-tmc.txt`), and `tests/` does not cover them.

**Status: experimental, not a validated count.** On the one intersection held out from development, the pass bar set before the run was not met over any of the five stretches of time compared (see Results). The side-street approaches were far off every time, the northbound total was off by more than 5% over three of the five stretches, the southbound total and the intersection total by more than 5% over one, and most left and right turns were missed. The intersection total was within 6% of the NGSIM ground truth on every stretch, and the per-movement error ran from 6.6% to 12.5%. The three other intersections were used to set the rules, so their numbers are not tests.

## How it works

Two stages. Stage 1 finds the vehicles in every frame and writes them to a gzip CSV: a first line that is a comment holding `fps=<frames a second>`, then one row per detection with the columns frame, t_s, group, cls, score, x, y, w, h (full-frame pixels). Stage 2 tracks them and counts.

**Stage 1**, one of:

- `counter/tmc_detect_rfdetr.py`: the RF-DETR detector (`--size nano` by default; nano, small, medium or large). It sees stopped and queued vehicles. Looking straight down it found few: at NGSIM Lankershim intersection 2, the count built on it alone was 192 against 915.
- `counter/tmc_motion.py`: OpenCV MOG2 background subtraction inside the config's `road` polygon, with no model. It sees moving vehicles from straight above, loses stopped ones, and blobs merge and split in shadows.
- `counter/tmc_fuse.py`: the detector's boxes plus every motion blob that no detector box explains. The results below use this route.
- `counter/tmc_detect.py`: EfficientDet-Lite0, the counter's own model, on overlapping tiles (it runs in the counter's own environment from `counter/requirements.txt`, not in the one below, and needs `--model`, the model file). From about 30 floors up it found 3 of about 20 vehicles in a frame, so the results below do not use it.

The detector and motion scripts write to `OUT.csv.gz.part` and rename it when they finish, so a stopped run leaves a `.part` file.

**Stage 2**, `counter/tmc.py DETECTIONS.csv.gz CONFIG.json OUT_DIR`:

- It tracks with a greedy nearest-centre tracker (`--tracker greedy`, the default) or with ByteTrack, OC-SORT, C-BIoU or SORT from the `trackers` package. `--tracker auto` counts the vehicle rows inside `--t0` and `--t1` and takes ByteTrack when detector boxes are at least half of them, and the greedy tracker otherwise.
- It joins fragments of one vehicle (lost under a tree, stopped at a red light), unless `--no-stitch` is given.
- A vehicle's approach is the first leg polygon its centre is seen in, and its exit the last other leg. The movement follows from the two legs: from the north leg, leaving by the west leg is a right turn, by the south leg through, by the east leg a left turn. A vehicle that leaves by the leg it came in by is not counted as a U-turn; it goes to `unresolved.csv`.
- A vehicle from one of the legs in an `occluders` polygon's `from` list that is lost inside that polygon is given the polygon's `exit` leg. `--infer` guesses the missing leg of a vehicle that was lost in the box, or first seen in it, from its heading; with `--turn-infer` as well, a guess from the turn between its first and last heading is kept when its motion points towards that leg.
- It writes `movements.csv` (one row per counted vehicle), `unresolved.csv` (tracks that touched one leg only), `tmc.csv` (bin by approach by movement), `tmc.xlsx` when `openpyxl` is installed, and `summary.json`.

**The config** is a JSON file per camera view, in full-frame pixels: `legs` (one polygon each for `N`, `E`, `S` and `W`, covering that leg's road just outside the intersection), `box` (the intersection itself), `road` (where the motion route looks), `occluders` (optional; each has `poly`, `exit` and `from`), `max_gap_frames`, `min_hits`, `min_leg_points`, and the motion route's `min_area`, `max_area`, `var_threshold`, `history` and `warmup_s`. The docstrings of `counter/tmc.py` and `counter/tmc_motion.py` describe the keys. The leg names are compass directions, so whoever draws the legs has to set north, from a map; the scripts do not check it. At one site the first reading of the view was wrong, and northbound and southbound came out swapped.

Three drawing tools help set a config up: `eval/det_heatmap.py` draws where stage 1 saw vehicles over a frame of the video, with a 40-pixel grid, to draw the polygons by; `eval/diag_tracks.py` (greedy tracker only) draws where tracks that touched one leg only begin and end, and `eval/diag_leg.py` draws, for one entry leg, where its single-leg tracks end and the paths of its counted tracks; both show where vehicles are lost (under a tree, say). Both use settings of their own (no occluders and no `--infer`, among others), so their counts can differ from `tmc.py`'s.

## Running it

```sh
python3 -m venv .venv-tmc && . .venv-tmc/bin/activate
pip install -r counter/requirements-tmc.txt     # Python 3.12 or later; tried with Python 3.14 on macOS, Apple silicon, only
python counter/tmc_detect_rfdetr.py VIDEO det.csv.gz
python counter/tmc_motion.py VIDEO motion.csv.gz --config CONFIG.json
python counter/tmc_fuse.py det.csv.gz motion.csv.gz fused.csv.gz
python counter/tmc.py fused.csv.gz CONFIG.json out/ --start-clock 08:30:00 --tracker auto --infer --turn-infer
```

`--start-clock` is the video's start time (HH:MM:SS), which the 15-minute bins are labelled from. The `rfdetr` package downloads the model weights into its cache folder the first time it runs.

## Testing against NGSIM

**Data.** The tests use the FHWA's Next Generation Simulation (NGSIM) data on data.transportation.gov: the Peachtree Street videos (dataset mupt-aksf) and the Lankershim Boulevard videos (uv3e-y54k), both CC BY-SA 4.0, and the vehicle trajectories (8ect-6jqj), CC BY-SA 3.0. None of it is in this repository; citations are in `NOTICE.md`. The videos come in large zip files: `python tools/remote_zip.py list URL` lists one (for example `https://data.transportation.gov/download/mupt-aksf/application%2Fzip`, the Peachtree videos), and `python tools/remote_zip.py get URL MEMBER OUT_PATH` reads one member out of it by HTTP Range requests, with its CRC checked, without downloading the whole archive.

**Ground truth.** A vehicle's movement comes from its origin and destination zones in the trajectory file (`O_Zone`, `D_Zone`), mapped to the intersection's legs from Figure 4 of each site's NGSIM data analysis report. At these intersections the study area cuts the side streets, so the Direction and Movement fields, and the vehicle's own heading, do not give its turn. The trajectory table holds every NGSIM site, told apart by its `Location` column.

- Peachtree intersection 1 (Peachtree Street and 10th Street): `python eval/ngsim_truth_zones.py TRAJECTORIES.csv OUT_DIR`. It keeps the rows whose `Location` is `peachtree`. The Peachtree rows hold the 12:45 pm and 4:00 pm periods, whose `Global_Time` values overlap, so the script tells them apart by row order: it needs the rows of one period, then the other, each in vehicle order, and splits where the vehicle numbers start again. It stops if they start again more than once, but other orders (rows sorted by vehicle number across both periods, say) are not caught and give a wrong truth. It writes `truthzones_blockA_int1.csv` and `truthzones_blockB_int1.csv`; in the file used here, block A was 12:45 pm and block B 4:00 pm.
- Lankershim Boulevard: `python eval/ngsim_truth_zonemap.py TRAJECTORIES.csv configs/zonemap_lankershim_intN.json OUT.csv --location lankershim --int-id N --from-ms MS --to-ms MS`. Seconds in the output count from `--from-ms`, a `Global_Time` value in the trajectory file. Without `--location`, the script stops if the file holds more than one site.

**Comparing.** `python eval/compare_ngsim.py out/movements.csv TRUTH.csv --lo -300 --hi 300 --skip S --window W` first finds the clock offset between the video and the trajectories: it compares the per-10-second counts of each movement at every offset from `--lo` to `--hi` seconds and takes the best. It then scores truth seconds S to W with that offset: counts per movement, per approach and per 5 minutes, and the per-movement error, the sum over all movements of |ours − truth| divided by the truth total. The offset is chosen by the same comparison that is then scored, so it is fitted to the truth being scored; on the held-out site it came out at 4 to 6 seconds on every stretch.

**Pass bar,** set before the held-out run: the total within ±5% per 15 minutes, every approach within ±5%, and a per-movement error of 10% or less. `compare_ngsim.py` prints 5-minute bins, not 15-minute ones; below, the total over each stretch (14 to 17 minutes) stands in for it.

## Results

**Held out: NGSIM Lankershim Boulevard intersection 3 (Main Street and the MTA driveway), camera 3, 16 June 2005.** The video is the archive's file `lankershim-camera3-0830am-0845am.avi`, which runs past 15 minutes; `--start-clock 08:30:00` labels the bins from that name; by the trajectory file's clock the video starts at about 8:28 am. The truth came from `python eval/ngsim_truth_zonemap.py TRAJECTORIES.csv configs/zonemap_lankershim_int3.json truth.csv --location lankershim --int-id 3 --from-ms 1118935680000 --to-ms 1118936760000` (truth seconds 0 to 1080 are 8:28 to 8:46 am; without `--to-ms`, the file's later rows change the result) and the comparison from `python eval/compare_ngsim.py out/movements.csv truth.csv --lo -300 --hi 300 --skip 180 --window 1020`; the other stretches below change `--skip` and `--window`. The code and `configs/ngsim_lankershim_cam3_int3.json` were fixed before the run; one leg polygon was moved, from the detection heat map, before any count. The command was the one under "Running it"; `--tracker auto` chose ByteTrack (detector share 0.60). Which stretch of the truth to score was not fixed before the run; the stretch recorded at the time was truth seconds 180 to 1020:

| Movement | Truth | Ours |
|---|---|---|
| NB through | 282 | 292 |
| NB right | 12 | 15 |
| NB left | 8 | 0 |
| SB through | 493 | 497 |
| SB right | 20 | 0 |
| SB left | 10 | 6 |
| EB right | 3 | 1 |
| EB left | 5 | 0 |
| WB right | 5 | 1 |
| WB left | 7 | 3 |
| **Total** | **845** | **815 (−4%)** |

Per-movement error 7.6%. Through traffic is 92% of the truth here, which flatters that figure. Left turns were counted 9 times against 30 in the truth, right turns 17 times against 40; northbound right turns were over-counted (15 against 12), so at most 14 of the 17 can be right turns that happened.

The same run over five stretches, truth against ours:

| Truth seconds | Total | NB | SB | EB | WB | Per-movement error |
|---|---|---|---|---|---|---|
| 0 to 900 | 829 / 845 (+2%) | 280 / 321 | 530 / 518 | 7 / 1 | 12 / 5 | 12.5% |
| 60 to 900 | 792 / 789 (0%) | 274 / 300 | 499 / 483 | 7 / 1 | 12 / 5 | 10.5% |
| 60 to 1020 | 921 / 910 (−1%) | 335 / 355 | 564 / 549 | 8 / 1 | 14 / 5 | 9.2% |
| 180 to 1020 | 845 / 815 (−4%) | 302 / 307 | 523 / 503 | 8 / 1 | 12 / 4 | 7.6% |
| 60 to 1080 (the truth file's end) | 1006 / 948 (−6%) | 368 / 362 | 615 / 579 | 8 / 1 | 15 / 6 | 6.6% |

On every stretch EB and WB, the side streets, miss the ±5% approach bar by far, so the bar is not met on any of them.

**Development sites**, where the rules and thresholds were set, so not tests (each over the stretch of its recorded run, with the same code):

| Site | Tracker chosen | Total | Per-movement error |
|---|---|---|---|
| Peachtree intersection 1, camera 1, 12:45 pm, 8 November 2006 | ByteTrack | −2% | 12.6% |
| Lankershim intersection 4, camera 5 | ByteTrack | −1% | 5.5% |
| Lankershim intersection 2, camera 2 (straight down, many turns) | greedy | +1% | 11.0% |

## Known limits

- Side-street approaches, left turns and right turns are mostly missed (see the held-out tables). Side streets are small in these views.
- One held-out intersection is too few to rely on; its result moves with the stretch scored, and the clock offset is fitted to the truth it is scored on.
- The NGSIM cameras sit on tall buildings. Pole-mounted cameras, where vehicles are larger but hide each other, have not been tried.
- U-turns are not counted: a vehicle that leaves by the leg it came in by goes to `unresolved.csv`. The truth's U-turns at Peachtree are short track fragments inside the intersection, not U-turns.
- North is set by hand when the legs are drawn.
- The thresholds in `counter/tmc.py` are in pixels and frames, and were set on NGSIM video at 640 by 480 pixels and 10 frames a second.
- The scripts check few of their inputs: a missing or unreadable input, an empty file, a file with no vehicle rows, a config without a `box`, `--every 0` or a clock without seconds can stop them with a Python error rather than a message.

The code is under the MIT License, like the rest of this repository; third-party parts and the NGSIM citations are in `NOTICE.md`.

---
venue: ICRA
year: 2021
repo: NVlabs__DOPE-Uncertainty
url: https://github.com/NVlabs/DOPE-Uncertainty
commit: 184807c
paper: "Fast Uncertainty Quantification for Deep Object Pose Estimation"
languages: Python (PyTorch)
ros: none
upstream_docker: none
replication_files: "Dockerfile, docker/ (fetch_weights.sh, run_demo.sh, check.py, cpu/visii.py, cpu/sitecustomize.py, run_hope.sh, prepare_hope.py, analyse_hope.py)"
base_image: "python:3.8-slim-bookworm"
gpu_required: "optional (upstream needs CUDA and OptiX; CPU=1 uses a small stand-in for visii)"
data: "bundled (21 rendered images with ground truth and the authors' results) + downloaded (three released Corn networks 600 MB, torchvision VGG19 575 MB; extra: HOPE-Image validation set 50 MB)"
demo: "authors' run.py and run_realworld.py, unchanged, on the 21 demo images with the released Corn networks; ADD, correlations and frame selection recomputed with own code and compared with the tracked results"
run_command: "bash docker/fetch_weights.sh <weights> && docker build -t osrr/nvlabs__dope-uncertainty:demo . && docker run --rm --init --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -v /usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin:ro --network none -v <weights>:/weights:ro osrr/nvlabs__dope-uncertainty:demo"
result: partial
result_detail: "40 of 42 poses equal the authors' within 0.5 micrometres and all judged frame selections agree; [demo] FAIL because EPnP is unstable in two frames with 4 and 5 keypoints, which moves the ensemble Pearson value (GPU 0.978 / 0.295, authors 0.997 / 0.533). Spearman of the ADD disagreement: Corn 0.90 (authors' files 0.90, paper mean over 28 objects on real photos 0.55), Corn_full 0.20 (0.22, paper mean 0.50), there below both baselines. One object of 28, 21 frames"
fixes: "placeholder weights -> authors' public Google Drive files; visii 0.1.0a6 pinned (cleanup() was removed in 0.1.0a7); nvoptix.bin mounted or visii hangs; VGG19 file supplied offline; OpenCV 4 (EPnP) as the authors; Xvfb for cv2.imshow; numpy 1.23 for ragged arrays; CPU stand-in for visii and .cuda()"
image_size: 5.4 GB
build_minutes: 14
work_minutes: 148
date: "2026-12-25"
---

## Summary

The paper estimates how uncertain an object pose is from the disagreement (average distance, ADD) between two or
three different DOPE networks on the same image. The repository ships the code, 21 rendered test images and the
authors' results for them. The weights in the repository are 19-byte placeholders, but the README's public Google
Drive folder still serves the three networks for the Corn object.

I ran both example scripts unchanged. 40 of the 42 poses agree with the authors' files to within 0.5 micrometres, and
the frames selected by confidence, disagreement and oracle are the same. The two other poses (network `Corn`, frames
00000 and 00100, with 4 and 5 keypoints) are numerically unstable in the PnP step: they differ by 45 and 4 cm on the
GPU, although the keypoints agree to 1e-5 pixels. They shift the Pearson correlation that the authors' summary file
reports, so my check of that file fails and the demo ends with `FAIL`.

For `Corn` the disagreement predicts the error well (Spearman 0.90), as the paper claims. For `Corn_full` it does not:
Spearman 0.20 (0.22 in the authors' files), below the confidence baseline and GUAPO, and the selected frame is
worse than theirs. The tracked summary hides this, because it gives Pearson for the ensemble and Spearman for the
baselines.

The result is `partial`: the paper's own benchmarks (28 objects on the real HOPE images, 125 rendered sequences, a
robot) cannot be run with one released object, and one of the pre-written checks fails.

## Repository

- `uncertainty_quantification/run.py`, `run_realworld.py`: call `inference.py` (poses, ADD error) and
  `post_inference.py` (disagreement, frame selection, correlations), with and without ground truth.
- `src/dope/inference/detector.py`: the DOPE network and the "full" (hourglass) network, peak search, and the
  sampling baseline GUAPO. `cuboid_pnp_solver.py`: PnP.
- `add_simple.py`: ADD through the `visii` renderer, used only for vertices and transforms; nothing is rendered.
- The ensemble differs as in the paper: `Corn` = NDDS DOPE, `Corn_full` = other architecture, `Corn_visii` = DOPE
  trained on NViSII images. The two scripts use only the first two. The three files have different hashes.
- Not in the repository: the learned disagreement metric, the other 27 objects, the 125 sequences, training code.

## Steps

1. **Weights.** `content/dope_network*/*.pth` contain only "it is a proxy file". The Drive folder needs no login:
   Corn.pth 201 MB, Corn_full.pth 198 MB, Corn_visii.pth 201 MB (hashes in `docker/fetch_weights.sh`).
2. **Pass criterion**, written before the first network run: (A) both scripts finish and
   detect the object in 21 of 21 frames with both networks; (B) at least 40 of the 42 poses within 0.01 in score,
   5 mm in position and 5 mm in ADD of the tracked `raw_data.json`; (C) `correlation_summary.json`: ensemble within
   0.01 and score within 0.03; (D) same selected frame for score, ensemble and oracle; (E) own evaluator reproduces
   the authors' stored numbers (ADD within 0.1 mm). GUAPO is random without a seed, so it is reported, not judged.
   The criterion was not changed.
3. **Evaluator first.** My ADD from the `.obj` vertices was up to 1.2 mm off the authors' stored values. visii keeps
   one vertex per distinct position/texture/normal triple (2888, not 853); with that set the largest gap over the
   42 stored values is 6e-8 m, and both summary files are reproduced from `raw_data.json`.
4. **PnP version.** The code uses EPnP with OpenCV 4 and the iterative method with OpenCV 3. Replaying the authors'
   stored keypoints with OpenCV 4.5.1 EPnP gives their 42 stored positions with zero difference.
5. **Build.** Debian bullseye's security packages return 404 -> bookworm. The PyTorch index alone cannot supply
   `typing-extensions` -> PyPI plus the cu118 index.
6. **Run problems.**
   - `detector.py:274` downloads the ImageNet VGG19 to build the "full" network (the authors' weights then replace
     it). The file is supplied with the weights, so that the run needs no network.
   - visii 0.1.0a13 hangs in `initialize_headless()`: `Could not open optix denoiser weights file
     /usr/share/nvidia/nvoptix.bin`. Mounting the host's driver file fixes it.
   - With visii 0.1.0a13: `AttributeError: module 'visii' has no attribute 'cleanup'`. Release 0.1.0a6 is the last
     one that has it (0.1.0a7 has `deinitialize`).
   - `run.py` ignores the exit code of its two steps, so a crash still ends with code 0; `run_demo.sh` checks the
     files that were written.
7. **CPU path.** `CPU=1` replaces visii by `docker/cpu/visii.py` (own code) and ignores `.cuda()`. The real visii
   cannot even be imported without the NVIDIA driver (`libcuda.so.1`).

## Result

Final image, Quadro P3000, two runs (the second is the documented command with the image's own user). Both give the same judged numbers:

```
[check] own ADD against the authors' 42 stored values: largest gap 5.72e-08 m
  run.py outside: 00000.png Corn score 0.0000, position 0.4525 m, ADD 0.4522 m
  run.py outside: 00100.png Corn score 0.0000, position 0.0377 m, ADD 0.0376 m
[check] run.py: 40 of 42 within limits; largest difference: score 0.00000, position 0.452483 m, ADD 0.452225 m
[check] authors' script, correlation_summary.json (this run / tracked)
  Corn       Corn, Corn_full  0.9782 / 0.9972
  Corn       score            0.0961 / 0.1130
  Corn       GUAPO (loc)      0.5753 / 0.4571  (random, not judged)
  Corn_full  Corn, Corn_full  0.2953 / 0.5330
  Corn_full  score            0.4091 / 0.4091
  Corn_full  GUAPO (loc)      0.5662 / 0.4130  (random, not judged)
[check] E own evaluator              ok
[check] A detections                 ok
[check] B run.py poses               ok
[check] B run_realworld.py poses     ok
[check] C correlations               FAILED
[check] D frame selection            ok
[demo] RESULT: FAIL
```

Check C on the CPU (two runs, same judged values): 0.9948 for `Corn` (within the limit) and 0.4884 for `Corn_full`
(outside). Check B passes exactly at its limit of 40; the two exceptions are the same frames on GPU and CPU. The
other 40 poses differ by at most 0.5 micrometres in position and ADD. Without those two frames the correlations are
identical to the authors' to four decimals (looked at after the runs, not part of the criterion).

### What the numbers say about the paper's claims

Only the direction can be compared: the paper's Table I gives means over 28 objects on real photos (HOPE dataset), and Table III means
over 28 objects and 125 rendered sequences of 45 images. Here there is one object and 21 rendered frames.
Spearman correlation with the ADD error (the paper's metric):

| Uncertainty measure | Corn (DOPE), authors' files | Corn, this run | Paper Table I, DOPE | Corn_full, authors' files | Corn_full, this run | Paper Table I, DOPE full |
| --- | --- | --- | --- | --- | --- | --- |
| Confidence | 0.11 | 0.10 | 0.26 ± 0.14 | 0.41 | 0.41 | 0.40 ± 0.16 |
| GUAPO (random; 2 GPU runs) | 0.46 | 0.58, 0.38 | 0.45 ± 0.18 | 0.41 | 0.57, 0.35 | 0.44 ± 0.15 |
| ADD disagreement | **0.90** | **0.90** | 0.55 ± 0.11 | **0.22** | **0.20** | 0.50 ± 0.12 |

ADD error (cm) of the frame that each measure selects:

| Selected by | Corn, authors' files | Corn, this run | Paper Table III, DOPE | Corn_full, authors' files | Corn_full, this run | Paper Table III, DOPE full |
| --- | --- | --- | --- | --- | --- | --- |
| Confidence | 13.0 | 13.0 | 4.9 ± 6.5 | 0.73 | 0.73 | 4.7 ± 6.1 |
| GUAPO (random; 2 GPU runs) | 4.7 | 2.2, 2.2 | 5.6 ± 6.9 | 0.46 | 0.49, 1.47 | 5.1 ± 5.9 |
| ADD disagreement | 2.2 | 2.2 | 3.5 ± 4.2 | 3.85 | 3.85 | 3.1 ± 3.6 |
| Oracle | 2.0 | 2.0 | 1.0 ± 1.2 | 0.46 | 0.46 | 1.2 ± 1.4 |

- For `Corn` the ranking claim holds: disagreement ranks the errors far better than both baselines. It also picks a
  nearly optimal frame, much better than confidence; GUAPO found the same frame in both GPU runs.
- For `Corn_full` they do not, in the authors' own tracked files as well: disagreement has the lowest Spearman
  correlation and selects a frame with 3.85 cm error where confidence selects 0.73 cm and GUAPO 0.46 to 1.47 cm. `Corn_full` is
  the much better network here (median ADD 1.2 cm against 4.7 cm), so the disagreement mostly measures the error of
  the weaker network. Without the two unstable frames its Spearman value for `Corn_full` is -0.02.

### Findings in the code and the tracked results

- **Two kinds of correlation in one table.** In `correlation_summary.json` the ensemble entry is Pearson
  (`np.corrcoef`), while `score` and `GUAPO (loc)` are Spearman (`post_inference.py`). The paper defines Spearman.
  Read as it stands, the file says 0.533 (ensemble) against 0.409 and 0.413 for `Corn_full`; with Spearman for all
  it is 0.219 against 0.409 and 0.413. For `Corn` 0.997 becomes 0.899. The title of the authors' plot
  `result_ensemble_CornCorn_full.png` shows both values (P 0.53, S 0.22).
- **Two frames are ill-conditioned.** In 00000 and 00100 `Corn` finds only 4 and 5 keypoints (the centre included). My runs have the
  authors' keypoints within 2e-5 pixels, but EPnP turns that into 45 and 4 cm (GPU) or 13 and 7 cm (CPU).
  Adding noise of 1e-5 pixels to the authors' keypoints (200 trials) moves frame 00000 over a range of 0.89 m and
  the `Corn_full` Pearson value between 0.07 and 0.55 (tracked: 0.533). Spearman stays within 0.12 to 0.22, and
  0.87 to 0.90 for `Corn`. That is why check C fails, and why the tracked Pearson value cannot be a stable target.
- **GUAPO samples are misplaced.** `find_objects` draws the baseline's samples around (row + mu, column - mu)
  instead of (column, row): the axes are swapped and shifted by half the window (5 cells, 40 pixels for the
  8-times smaller maps of DOPE). In the run's own log the mean sampled x/z correlates 0.999 with the predicted y/z
  for `Corn_full`, with an offset of 5.2 pixels. The covariance also uses the fitted standard deviations as
  variances. With the centre corrected, one CPU run gave 0.11 and 0.29 instead of 0.35
  to 0.61 in four normal runs. GUAPO is random, so one run says little; see the 20 seeds in "Test of this branch". Whether the paper's GUAPO numbers came
  from this code is not known.
- **Mixed frames in ADD.** `inference.py` flips the axes of the rotation but not of the translation. Using one frame
  changes single ADD values by at most 4.7 mm and no conclusion.
- Hard-coded: detections with a reprojection above 50 pixels are dropped; the candidate with the smallest
  reprojection error is used, not the one with the best score, which favours candidates with few keypoints; a failed
  ADD becomes 1.0 m silently (bare `except`). No seed is set anywhere.

### Extra: three networks, and real images (no authors' reference; not part of the criterion)

- **Demo images, `Corn_visii` added (GPU):** Spearman for `Corn_visii` is 0.30 (confidence), 0.10 (GUAPO), 0.33
  (with `Corn`), 0.50 (with `Corn_full`), 0.35 (all three). Paper Table II: 0.38, 0.55, 0.64, 0.68, 0.62. The
  pair with `Corn_full` is the best in both; all values are lower here.
- **HOPE-Image validation set (CPU):** real photos from the paper's dataset, the 20 images with exactly one Corn (the
  paper's rule), only 4 scenes with 5 lightings each. The upstream config holds the settings for these 1920x1080
  images as comments (height 544, padding 8), and they are needed: with 400 the "full" network stops with a size
  error. Detected: `Corn` 15, `Corn_full` 16, `Corn_visii` 8 of 20; median ADD 2.7, 3.6 and 7.5 cm. Spearman of the
  `Corn`/`Corn_full` disagreement: -0.28 for `Corn` and 0.10 for `Corn_full` (13 frames); confidence -0.09 and
  -0.59; GUAPO 0.13 and 0.01. With `Corn_visii` as the judged network the ensembles reach 0.91 and 0.94, on 8 and 6
  frames. These samples are far too small and dependent to confirm or refute Tables I and II.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/NVlabs__DOPE-Uncertainty.git
cd NVlabs__DOPE-Uncertainty
bash docker/fetch_weights.sh <weights>      # absolute path, 1.2 GB
docker build -t osrr/nvlabs__dope-uncertainty:demo .
# GPU (NVIDIA, about 2.1 GB of memory)
docker run --rm --init --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all \
  -v /usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin:ro \
  --network none -v <weights>:/weights:ro osrr/nvlabs__dope-uncertainty:demo
# CPU, about 18 minutes with 2 cores
docker run --rm --init -e CPU=1 --network none -v <weights>:/weights:ro osrr/nvlabs__dope-uncertainty:demo
# Extra: real images; hope_image_valid.zip from github.com/swtyree/hope-dataset, unpacked in <hope>
docker run --rm --init -e CPU=1 --network none -v <weights>:/weights:ro -v <hope>:/hope:ro \
  osrr/nvlabs__dope-uncertainty:demo bash docker/run_hope.sh
```

## Limitations / notes

- One object of 28. Not tested: the values of Tables I and II, the learned metric, the averages of Table III, the
  robot grasping of Table IV, the AUC values, the speed claim.
- No network was trained. The weights were loaded only inside containers without network access.
- `work_minutes` is elapsed time; more than half of it was waiting for downloads and for the shared GPU.
- The CPU runs use the authors' network, PnP and analysis code, but my stand-in for visii (its mesh and ADD formula reproduce the authors' stored values to 6e-8 m).
- The HOPE run used the CPU only.
- The demo exits with code 1 when the criterion fails.
- Second check on the first computer: with separate code, the 42 stored ADD values (gap 6e-8 m) and the Pearson and Spearman values of the authors and of the GPU run
  come out the same. A third CPU run gave the same judged numbers and the same FAIL; GUAPO was 0.41 (`Corn`) and only 0.02 (`Corn_full`), so
  a single run of that baseline means little.

## Test of this branch

Done on 2026-12-25 on a second computer (Intel i7-11700KF), from a fresh clone of this branch, with 2 CPU cores, 24 GB of memory and no GPU (`CPU=1`, so with the stand-in for visii in `docker/cpu/visii.py`, not the real visii). The GPU of this computer was busy, so the GPU command was not repeated; the GPU results above are from the first computer, with the earlier version of these scripts. Differences from the setup above: a `.dockerignore`, downloads that can continue, longer time limits, the new `docker/test_remarks.py`, and the exit code. The demo now prints whether the preset criterion is met, and its exit code tells only if the checks other than C are fine; `STRICT=1` asks for all six, as before.

**Demo** (13 minutes). The criterion is again not met, because of check C:

```
[check] run.py: 40 of 42 within limits; largest difference: score 0.00000, position 0.478293 m, ADD 0.476282 m
  Corn       Corn, Corn_full  0.9693 / 0.9972
  Corn       score            0.1143 / 0.1130
  Corn_full  Corn, Corn_full  0.2075 / 0.5330
  Corn_full  score            0.4091 / 0.4091
[check] E own evaluator              ok
[check] A detections                 ok
[check] B run.py poses               ok
[check] B run_realworld.py poses     ok
[check] C correlations               FAILED
[check] D frame selection            ok
[demo] preset criterion (all six checks): NOT met
[demo] working parts (all checks except C): ok
```

- The two poses outside are again `Corn` in 00000 (48 cm) and 00100 (0.8 cm). The other 40 agree within 0.57 micrometres.
- Spearman of the ADD disagreement: 0.89 (`Corn`) and 0.16 (`Corn_full`); the authors' files give 0.90 and 0.22. Without the two frames, both sets give the same values: Spearman 0.863 and 0.014, Pearson 0.965 and -0.019.
- All these numbers, and the authors' stored ones, were computed a second time from the saved files with separate code (no shared functions), with the same result.
- The paper's tables were read from the page images of arXiv 2011.07748. Table I is on the real HOPE photos and Table III on rendered sequences, both as means over 28 objects, so neither is a reference for these 21 images.

**Why two poses are unstable** (`docker/test_remarks.py`, test 1). The authors' solver, with the authors' stored keypoints, gives all 42 stored positions (within 1 micrometre). With random noise of 1e-5 pixels (200 trials):

| Frame, network | Keypoints | Range of the distance, EPnP | Position error, EPnP | Range, SQPnP | Position error, SQPnP |
| --- | --- | --- | --- | --- | --- |
| 00000, `Corn` | 4 | 1.34 m | 57 cm | 0.000002 m | 13 cm |
| 00100, `Corn` | 5 | 0.28 m | 17 cm | 0.000002 m | 13 cm |
| the other 40 | 7 to 9 | at most 0.00001 m | | | |

- The Pearson values move from 0.946 to 1.000 (`Corn`) and from 0.06 to 0.55 (`Corn_full`), and the Spearman values from 0.87 to 0.90 and from 0.11 to 0.22. These ranges depend on the random trials, so they are not identical to those above.
- The poses, and the ranges with EPnP, are the same with OpenCV 4.5.1 and 5.1.0. (SQPnP in 5.1.0 has a range of 8 cm in frame 00000.)
- With *perfect* keypoints of a known pose, EPnP has a median range of 0.34 m with 4 points, and about 1 micrometre with 5 or more. So this is a property of EPnP with very few points, not an error in the authors' code. The minimum of 4 points comes from the DOPE code.
- The iterative method, which the code selects with OpenCV 3, gives no pose in these two frames (tried with OpenCV 4.5.1 and 5.1.0, not with 3).
- SQPnP is not simply better: over all frames the median position error is 6.3 cm instead of 4.8 cm for `Corn`, and 0.70 instead of 0.78 cm for `Corn_full`. The Spearman values become 0.68 and 0.57. This shows how much the correlations of 21 frames depend on details.

**GUAPO** (tests 3 and 4). For one synthetic peak at (30, 12), the keypoint is right, and the samples of the released code have their mean at (17, 25). With the centre changed it is (30, 12). The same lines are in `common/detector.py` of the current DOPE repository, so we found no version where they differ. Spearman with the ADD error on the demo images, 20 random seeds, mean (lowest to highest):

| | As released | Centre changed | Centre changed, and squared deviations in the covariance |
| --- | --- | --- | --- |
| `Corn` | 0.46 (0.33 to 0.54) | 0.46 (0.15 to 0.76) | 0.61 (0.35 to 0.78) |
| `Corn_full` | 0.46 (0.08 to 0.65) | 0.48 (0.08 to 0.75) | 0.56 (0.28 to 0.74) |

So the centre does not change the mean, and the single run in "Findings" (0.11 and 0.29) was chance. The squared deviations are in a commented line of the released code, so the present form may be intended. For `Corn` the ADD disagreement (0.90) is better than all these runs; for `Corn_full` (0.22) it is below every mean.

**Pearson and Spearman in the summary.** `post_inference.py` on the authors' stored `raw_data.json` gives their summary values (0.9972 and 0.5330). With `temp_s` in place of `temp_p` in lines 217, 225, 233, 346 and 354, it gives 0.8987 and 0.2195, and nothing else changes in the two entries.

**visii.** The PyPI files show `cleanup()` in 0.1.0a6, and only `deinitialize()` in 0.1.0a7, 0.1.0a13 and in `nvisii` 1.1.72, the present name of the package.

**HOPE photos** (`docker/run_hope.sh`, 12 minutes on the CPU). The detections are the same as above: 15, 16 and 8 of 20. The median ADD is 2.7, 4.3 and 5.0 cm (above: 2.7, 3.6 and 7.5). Spearman of the `Corn`/`Corn_full` disagreement: -0.20 for `Corn` and 0.24 for `Corn_full` (13 photos). So on these few photos of one object the disagreement does not predict the error of these two networks. With `Corn_visii` as the judged network it is 0.91 and 1.00, on 8 and 6 photos.

Not repeated here: the GPU run with the real visii, the learned disagreement and the tables of the paper.

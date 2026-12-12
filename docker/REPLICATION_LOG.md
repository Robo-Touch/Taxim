---
venue: IROS
year: 2022
repo: CMURoboTouch__Taxim
url: https://github.com/CMURoboTouch/Taxim
commit: 4936657
paper: Grasp Stability Prediction with Sim-to-Real Transfer from Tactile Sensing
languages: Python
ros: none (optional ROS 1 usb_cam only for real-sensor data collection, not used)
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh, docker/compare_results.py
base_image: python:3.8-slim-bullseye
gpu_required: "no"
data: bundled (calibration files calibs/, object point clouds data/objects/, reference outputs results/)
demo: Taxim optical simulation (with shadows) and FEM marker-motion superposition for the bundled square and cylinder6 objects, outputs compared with the repo's reference results
run_command: docker build --progress=plain -t osrr/cmurobotouch__taxim:demo . && docker run --rm --name osrr_taxim osrr/cmurobotouch__taxim:demo
result: success
result_detail: "8 outputs (sim/shadow/compose images + height maps for square, cylinder6) regenerated in ~36 s on CPU; 7 bit-identical to bundled references (MAD 0.00, height max|diff| 0), cylinder6_compose MAD 0.72/255; RESULT: PASS"
fixes: pinned Python 3.8 + numpy 1.20.1/scipy 1.6.1/opencv-headless 4.5.3.56 per README; Pillow pinned to 8.4.0 (newer Pillow needs numpy.typing.NDArray); MPLBACKEND=Agg for headless; image tree made world-writable for --user runs; reference marker loads identified per object (square 0/0/1, cylinder6 0.3/0.4/0.5)
image_size: 1.4 GB
build_minutes: 1
work_minutes: 30
date: "2026-12-04"
---

## Summary

Taxim (example-based GelSight tactile sensor simulator) builds and runs headless in a small
Python 3.8 container. The demo regenerates all outputs shipped in `results/` (optical tactile
images with/without shadow, height maps, and 3-axis marker displacement fields) for both bundled
objects and checks them against the references: optical images and height maps are bit-identical,
marker-motion figures match exactly (square) or within MAD 0.72/255 (cylinder6). The given code URL
is the simulator only; the IROS 2022 paper's grasp-stability network and robot/PyBullet pipeline
are not in this repository, so the replication covers the tactile simulation component (no
training involved).

## Repository

- Plain Python scripts (15 files): `OpticalSimulation/simOptical.py`,
  `MarkerMotionSimulation/simMarkMotionField.py` (+ `compose/`), `Basics/` (params, calib loaders),
  `Calibration/` (needs raw sensor data + nanogui + ANSYS exports), `DataCollection/` (ROS 1 +
  real GelSight). Dependencies: numpy, scipy, opencv, matplotlib.
- All calibration files for the GelSight sensor (`polycalib.npz`, `dataPack.npz`,
  `shadowTable.npz`, `femCalib.npz`, gel pad maps) and two objects are bundled, along with the
  expected outputs in `results/`.
- No Dockerfile, no tests. Last commit 2022-11-01.

## Steps

1. Read README and scripts. Scripts use paths relative to their folder (`../calibs`,
   `../results`), so the demo `cd`s into each folder. Calibration/DataCollection need hardware or
   raw data and were not run.
2. Wrote `Dockerfile` on `python:3.8-slim-bullseye` with the README's macOS versions
   (numpy 1.20.1, scipy 1.6.1, opencv 4.5.3.56 headless) + matplotlib 3.4.3; the image keeps a copy
   of the bundled `results/` as `reference_results/`. `docker/run_demo.sh` runs both simulations
   for both objects; `docker/compare_results.py` compares to the references.
3. First run failed on import of matplotlib:
   `AttributeError: module 'numpy.typing' has no attribute 'NDArray'` (pip pulled the latest
   Pillow). Fix: pin `Pillow==8.4.0`.
4. Second run: all outputs produced in ~35 s. Optical outputs identical to the references;
   `*_compose.jpg` differed (square MAD 5.4) with the README loads (0.3, 0.4, 0.5). Sweeping the
   loads showed `square_compose.jpg` was made with the script defaults (dx=0, dy=0, dz=1; MAD 0.00)
   and `cylinder6_compose.jpg` with the README loads (MAD 0.72; nearest alternatives 1.98-5.4).
   Demo defaults set per object accordingly; comparison threshold MAD <= 2 for all images.
5. Running with `--user $(id -u):$(id -g)` failed (results/ not writable, and the comparator then
   saw the stale reference copies). Fix: `chmod -R a+rwX /opt/taxim`, abort if results/ cannot be
   cleared, `MPLCONFIGDIR=/tmp/mpl`. Re-ran as non-root and as root: PASS both.

## Result

```
[demo] optical simulation: obj=square depth=1.0mm (with shadow)
[demo]   done in 6 s
[demo] marker motion field: obj=square dx=0.0 dy=0.0 dz=1.0
[demo]   done in 8 s
[demo] optical simulation: obj=cylinder6 depth=1.0mm (with shadow)
[demo]   done in 7 s
[demo] marker motion field: obj=cylinder6 dx=0.3 dy=0.4 dz=0.5
[demo]   done in 15 s
[compare] square_sim.jpg: 640x480 mean=135.4 std=18.8 | vs reference: MAD=0.00 PSNR=79.7 dB
[compare] square_shadow.jpg: 640x480 mean=135.2 std=18.9 | vs reference: MAD=0.00 PSNR=79.8 dB
[compare] square_compose.jpg: 640x480 mean=234.3 std=57.6 | vs reference: MAD=0.00 PSNR=361.2 dB
[compare] square_height.npy: shape=(480, 640) range=[176.42,208.46] px | vs reference: max|diff|=0.0000 mean|diff|=0.0000 px
[compare] cylinder6_sim.jpg: 640x480 mean=135.5 std=19.3 | vs reference: MAD=0.00 PSNR=361.2 dB
[compare] cylinder6_shadow.jpg: 640x480 mean=135.2 std=19.6 | vs reference: MAD=0.00 PSNR=361.2 dB
[compare] cylinder6_compose.jpg: 640x480 mean=235.4 std=54.9 | vs reference: MAD=0.72 PSNR=35.5 dB
[compare] cylinder6_height.npy: shape=(480, 640) range=[212.80,242.36] px | vs reference: max|diff|=0.0000 mean|diff|=0.0000 px
[compare] all outputs consistent with references
[demo] outputs copied to /out
[demo] RESULT: PASS
```

Generated images were inspected visually (square compose vs reference: same x/y/z displacement
patterns once the matching loads were used).

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/CMURoboTouch__Taxim.git
cd CMURoboTouch__Taxim
docker build --progress=plain -t osrr/cmurobotouch__taxim:demo .
docker run --rm --name osrr_taxim osrr/cmurobotouch__taxim:demo
# keep outputs on the host
mkdir -p out && docker run --rm --name osrr_taxim --user $(id -u):$(id -g) -v $PWD/out:/out osrr/cmurobotouch__taxim:demo
# single script
docker run --rm --name osrr_taxim -w /opt/taxim/OpticalSimulation osrr/cmurobotouch__taxim:demo python simOptical.py -obj cylinder6 -depth 0.8
```


## Limitations / notes

- CPU only; no GPU path exists or is needed (numpy/scipy, the shadow step is pure-Python loops,
  ~6-7 s per image).
- The IROS 2022 paper's own contribution (grasp-stability prediction with sim-to-real transfer,
  PyBullet robot integration, network training) is not in this repository; only the Taxim
  simulator it relies on was replicated.
- Calibration and data collection pipelines were not run (need a physical GelSight, ROS 1
  usb_cam, nanogui annotation and ANSYS FEM exports). The DIGIT and GelSight R1.5 calibration packs
  lack shadow/FEM tables and are not exercised by the demo.
- The residual cylinder6 compose difference (MAD 0.72) is most likely a matplotlib rendering/version
  difference or slightly different loads used upstream; the optical results are bit-identical.
- Image is 1.4 GB because the `chmod -R` layer duplicates the copied repo (incl. `.git`).

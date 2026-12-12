#### Headless, CPU-only demo image for Taxim (example-based GelSight tactile simulator).
####
#### Python 3.8 with the versions listed in the upstream README (macOS config):
#### numpy 1.20.1, scipy 1.6.1, opencv 4.5.3.56 (headless wheel), matplotlib 3.4.x (Agg backend),
#### Pillow 8.4.0 (newer Pillow needs numpy.typing.NDArray, absent in numpy 1.20).
#### No GPU, ROS or sensor hardware is needed; all calibration files and object models are bundled.
####
#### Build (from the repository root):
####   docker build --progress=plain -t osrr/cmurobotouch__taxim:demo .
####
#### Run the demo (optical simulation with shadows + FEM marker-motion superposition for the
#### bundled objects `square` and `cylinder6`; the outputs are compared with the reference
#### results shipped in results/; prints "[demo] RESULT: PASS|FAIL", exit code 0|1):
####   docker run --rm --name osrr_taxim osrr/cmurobotouch__taxim:demo
#### Keep the generated images on the host:
####   mkdir -p out && docker run --rm --name osrr_taxim --user $(id -u):$(id -g) -v $PWD/out:/out osrr/cmurobotouch__taxim:demo
#### Options: -e DEMO_OBJECTS="square cylinder6"  -e DEMO_DEPTH=1.0
####          -e DEMO_DX= -e DEMO_DY= -e DEMO_DZ=  (marker motion loads in mm; defaults per object are the
####          ones the bundled references were made with: square 0/0/1, cylinder6 0.3/0.4/0.5;
####          other values do not match the references and FAIL the comparison)
#### Single runs (scripts use paths relative to their own folder):
####   docker run --rm --name osrr_taxim -w /opt/taxim/OpticalSimulation osrr/cmurobotouch__taxim:demo \
####     python simOptical.py -obj square -depth 1.0
FROM python:3.8-slim-bullseye

ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl

RUN pip install numpy==1.20.1 scipy==1.6.1 opencv-python-headless==4.5.3.56 matplotlib==3.4.3 Pillow==8.4.0

WORKDIR /opt/taxim
COPY . /opt/taxim
# keep the upstream reference outputs aside; the demo regenerates results/
# world-writable so the demo also runs with --user $(id -u):$(id -g)
RUN cp -r results reference_results && chmod +x docker/run_demo.sh && chmod -R a+rwX /opt/taxim

CMD ["/opt/taxim/docker/run_demo.sh"]

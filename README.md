Frigate Detector Kinara

Native Kinara Ara-2 detector integration for Frigate.

IMPORTANT: This project does not distribute the proprietary Kinara SDK, firmware, runtime libraries, or compiled model files. They must be obtained separately from Kinara.

Project status

Functional integration tested with Frigate 0.17.2, Kinara Ara-2, DVAPI over TCP, YOLOv8 DVM, 640x640 NCHW INT8 input and Intel QSV camera decoding.

Minimal Kinara runtime

Required files:

/opt/kinara/art/linux/x86/include/dvapi.py
/opt/kinara/art/linux/x86/lib/libaraclient_x86_64.so
/opt/kinara/models/model.dvm

Prepare the runtime:

scripts/prepare_kinara_runtime.sh \
  /path/to/kinara-sdk \
  /path/to/model.dvm \
  /opt/kinara
Validate the environment
PYTHONPATH=src \
python3 scripts/check_environment.py \
  --host 192.168.1.10 \
  --port 5000 \
  --sdk-root /opt/kinara \
  --model /opt/kinara/models/model.dvm

Successful validation ends with:

KINARA ENVIRONMENT OK
Test a real inference
PYTHONPATH=src \
python3 scripts/test_kinara_runtime.py \
  --host 192.168.1.10 \
  --port 5000 \
  --sdk-root /opt/kinara \
  --model /opt/kinara/models/model.dvm

Expected outputs for the currently tested model:

(144, 6400) int8
(144, 1600) int8
(144, 400) int8
Development
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[dev]'
pytest -q
ruff check src tests scripts
Build the Frigate image

Default build:

scripts/build_frigate_image.sh

Custom base and output image:

FRIGATE_IMAGE=ghcr.io/blakeblackshear/frigate:0.17.2 \
OUTPUT_IMAGE=frigate-kinara:test \
scripts/build_frigate_image.sh
Frigate configuration

See:

examples/frigate.yml

The Kinara runtime must be available inside the Frigate container at:

/opt/kinara
Docker Compose

See:

examples/docker-compose.yml

The runtime should be mounted read-only:

/opt/kinara:/opt/kinara:ro
Profiling

Optional runtime profiling:

KINARA_PROFILE=1
KINARA_PROFILE_INTERVAL=100

Profiling is disabled by default.

License

The integration code in this repository is licensed under the MIT License.

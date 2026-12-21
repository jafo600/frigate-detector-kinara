# Frigate Detector Kinara


> **Disclaimer:** This is an independent community project and is not affiliated with or endorsed by Frigate, Inc.
Native **Kinara Ara-2 detector integration for Frigate**.

This project provides a native Frigate detector plugin that runs object-detection inference on a Kinara Ara-2 accelerator through the Kinara DVAPI runtime.

> **Important**
>
> This repository does **not** distribute the proprietary Kinara SDK, firmware, runtime libraries, or compiled `.dvm` model files. These components must be obtained separately from Kinara.

## Project status

The integration is functional and has been tested with:

* Frigate 0.17.2
* Kinara Ara-2
* Kinara DVAPI over TCP
* YOLOv8 DVM model
* 640×640 input
* NCHW tensor layout
* INT8 inference
* Intel QSV hardware camera decoding

The Kinara detector runs natively inside Frigate. No external inference server is required.

## Architecture

The detection path is:

```text
Frigate
  |
  v
KinaraDetector
  |
  v
InferencePipeline
  |
  v
AraRuntime
  |
  v
DvapiBackend
  |
  v
Kinara DVAPI
  |
  v
Kinara Ara-2
```

Frigate prepares detection frames and passes them to the Kinara detector plugin. The plugin performs inference on Ara-2 and returns detections directly in Frigate's expected format.

## Requirements

You need:

* a working Kinara Ara-2 accelerator
* the Kinara SDK/runtime
* a compiled `.dvm` object-detection model
* Docker
* Frigate-compatible Linux host
* Python 3.11 or newer for development and validation tools

The Kinara device and DVAPI environment must already be functional before Frigate can use this detector.

## Minimal Kinara runtime

The runtime mounted into the Frigate container requires at least:

```text
/opt/kinara/art/linux/x86/include/dvapi.py
/opt/kinara/art/linux/x86/lib/libaraclient_x86_64.so
/opt/kinara/models/model.dvm
```

Prepare a minimal runtime directory with:

```bash
scripts/prepare_kinara_runtime.sh \
  /path/to/kinara-sdk \
  /path/to/model.dvm \
  /opt/kinara
```

## Validate the environment

Before building Frigate, verify that the Kinara runtime, model and DVAPI connection are working:

```bash
PYTHONPATH=src \
python3 scripts/check_environment.py \
  --host 192.168.1.10 \
  --port 5000 \
  --sdk-root /opt/kinara \
  --model /opt/kinara/models/model.dvm
```

A successful validation ends with:

```text
KINARA ENVIRONMENT OK
```

Replace `192.168.1.10` with the address of your Kinara DVAPI endpoint.

## Test real Ara-2 inference

Run a direct inference test before starting Frigate:

```bash
PYTHONPATH=src \
python3 scripts/test_kinara_runtime.py \
  --host 192.168.1.10 \
  --port 5000 \
  --sdk-root /opt/kinara \
  --model /opt/kinara/models/model.dvm
```

For the currently tested YOLOv8 model, the expected output tensors are:

```text
(144, 6400) int8
(144, 1600) int8
(144, 400) int8
```

These tensor dimensions are specific to the currently tested YOLOv8 DVM model.

## Build the Frigate image

The default build uses the Frigate version currently verified with this project:

```bash
scripts/build_frigate_image.sh
```

The default base image is:

```text
ghcr.io/blakeblackshear/frigate:0.17.2
```

A custom Frigate base image and output image can be selected:

```bash
FRIGATE_IMAGE=ghcr.io/blakeblackshear/frigate:0.17.2 \
OUTPUT_IMAGE=frigate-kinara:test \
scripts/build_frigate_image.sh
```

## Frigate configuration

See:

```text
examples/frigate.yml
```

Example detector configuration:

```yaml
detectors:
  ara:
    type: kinara
    host: 192.168.1.10
    port: 5000
    sdk_root: /opt/kinara
    model_name: yolov8n
    timeout_ms: 60000
```

The model configuration used by the currently tested setup is:

```yaml
model:
  path: /opt/kinara/models/model.dvm
  labelmap_path: /labelmap/coco-80.txt
  width: 640
  height: 640
  input_tensor: nchw
  input_pixel_format: bgr
  input_dtype: int
  model_type: yolo-generic
```

Adjust the Kinara host and model path for your environment.

## Docker Compose

See:

```text
examples/docker-compose.yml
```

The prepared Kinara runtime should be mounted read-only into the Frigate container:

```yaml
volumes:
  - /opt/kinara:/opt/kinara:ro
```

The detector plugin uses `/opt/kinara` as its default SDK root.

### Optional Unix domain socket transport

TCP remains the default when `KINARA_SOCKET_PATH` is unset or empty.
For a same-host proxy listening on a filesystem socket, add the following
entries to the Frigate service in Docker Compose. Keep the existing Frigate
detector YAML unchanged.

```yaml
environment:
  KINARA_SOCKET_PATH: /run/kinara/proxy.sock
volumes:
  - /run/kinara:/run/kinara
```

With Docker inside an unprivileged LXC, first bind-mount the Proxmox
host's socket directory into the LXC. The Compose source above refers to
the directory inside the LXC. Mount the directory so socket recreation
remains visible. Check UID/GID mappings, directory traversal permissions
and socket write permission for the Frigate process. The proxy must be
listening when the model loads. Construction does not check file existence.

The backend accepts an explicit `socket_path` (absolute string or Python
`Path`) which takes precedence over the environment. An explicit empty
path is invalid. Unix mode ignores TCP host and port for connection setup
and requires DVAPI 3.0.0.0. Connection failures do not trigger retries or
TCP fallback. Remove the variable or set it to an empty string to select TCP.

## Runtime profiling

Optional runtime profiling can be enabled with:

```text
KINARA_PROFILE=1
KINARA_PROFILE_INTERVAL=100
```

Profiling is disabled by default.

When enabled, the detector records timing information for preparation, inference and postprocessing.

### Detailed DVAPI profiling

Set these variables before creating the backend to enable independent
DVAPI profiling (disabled by default).

```text
KINARA_DVAPI_PROFILE=1
KINARA_DVAPI_PROFILE_INTERVAL=100
```

The interval must be a positive integer and defaults to 100. Each INFO
entry summarizes a separate window of successful calls. Closing or reloading
the model discards partial windows. Available compiler configurations are
logged once per load. DDR bandwidth is reported in the SDK's raw units.

Host times are in milliseconds. Total ends after dropping the response
reference, before aggregation and logging. Unaccounted time includes status
checks and statistics collection. Cleanup measures dropping the reference,
which does not guarantee completion of native deallocation.

Device fields have independent valid counts. Missing measurements appear
as `NA(n=0)`. Clock values are in MHz and transfer times in milliseconds.
Hardware and FP times use each sample's own system clock. FP is part of
hardware time. Transfers may overlap computation. Do not sum these fields
or interpret the difference from infer_sync wall time as network latency.

## Development

Create a virtual environment:

```bash
python3 -m venv .venv
. .venv/bin/activate
```

Install the project with development dependencies:

```bash
pip install -e '.[dev]'
```

Run tests:

```bash
pytest -q
```

Run lint checks:

```bash
ruff check src tests scripts
```

The hardware integration test requires a real Kinara Ara-2 device and SDK environment and is skipped during normal unit-test runs.

## Current model limitations

The current YOLOv8 postprocessor has been validated against the specific YOLOv8 DVM model used during development.

The current tested model uses:

* 80 COCO classes
* three YOLO output heads
* strides 8, 16 and 32
* `REG_MAX = 16`
* INT8 output tensors
* 640×640 model input

Support for additional compiled model variants may require corresponding postprocessing configuration.

## License

The integration code in this repository is licensed under the MIT License.

Kinara SDK components, firmware, runtime libraries and compiled model files remain subject to their respective proprietary licenses.

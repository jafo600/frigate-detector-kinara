ARG FRIGATE_IMAGE=ghcr.io/blakeblackshear/frigate:0.17.2
FROM ${FRIGATE_IMAGE}

USER root

COPY pyproject.toml /opt/frigate-detector-kinara/pyproject.toml
COPY README.md /opt/frigate-detector-kinara/README.md
COPY LICENSE /opt/frigate-detector-kinara/LICENSE
COPY src /opt/frigate-detector-kinara/src

RUN python3 -m pip install \
    --break-system-packages \
    --no-cache-dir \
    /opt/frigate-detector-kinara

COPY docker/kinara.py \
    /opt/frigate/frigate/detectors/plugins/kinara.py

ENV DV_TGT_ROOT=/opt/kinara
ENV KINARA_HOST=192.168.1.10
ENV KINARA_PORT=5000

WORKDIR /opt/frigate

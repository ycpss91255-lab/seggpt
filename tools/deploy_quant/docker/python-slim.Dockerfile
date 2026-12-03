FROM python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d AS python-base

FROM python-base AS dependencies
WORKDIR /build
COPY tools/deploy_quant/docker/python-slim-requirements.txt requirements.txt
RUN python -m pip install --no-cache-dir --no-deps --target /runtime \
    --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt

FROM python-base AS python-slim-runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1=12.2.0-14+deb12u1 libstdc++6=12.2.0-14+deb12u1 && \
    rm -rf /var/lib/apt/lists/* && \
    python -m pip uninstall -y setuptools wheel pip
ENV PYTHONPATH=/app/src:/opt/runtime LD_LIBRARY_PATH=/usr/lib/wsl/lib
COPY --from=dependencies /runtime /opt/runtime
COPY src /app/src
COPY model/seggpt_vit_large.yaml /app/model/
COPY tools/deploy_quant/worker.py /app/
ENTRYPOINT ["python", "-u", "/app/worker.py"]

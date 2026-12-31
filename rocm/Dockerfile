# JAX on Radeon GPUs under WSL2. Build with rocm/build.sh from the repository root.
FROM rocm/dev-ubuntu-24.04:7.2.4-complete
COPY --from=ghcr.io/astral-sh/uv:0.8.13 /uv /usr/local/bin/uv

# WSL2 exposes the GPU through /dev/dxg, which ROCm reaches with librocdxg.
ADD https://github.com/ROCm/librocdxg/releases/download/v1.2.2/rocdxg-roct_1.2.2_amd64.deb /tmp/rocdxg.deb
RUN echo "28ded1254811192ebace1f76c0227580184af7b27ab2475fb9728295a702d541  /tmp/rocdxg.deb" | sha256sum -c - \
    && dpkg -i /tmp/rocdxg.deb && ldconfig \
    && apt-get update && apt-get install -y --no-install-recommends libdw1t64 \
    && rm -rf /var/lib/apt/lists/* /tmp/rocdxg.deb

# The plugin version must match jax in uv.lock.
COPY pyproject.toml uv.lock /deps/
RUN cd /deps && uv export --frozen --no-dev --no-emit-project --no-hashes -q -o requirements.txt \
    && uv venv --python 3.12 /opt/venv \
    && VIRTUAL_ENV=/opt/venv uv pip install --no-cache -r requirements.txt jax-rocm7-plugin==0.10.2

# The ROCm profiler aborts under WSL2. Listing rocm first makes JAX fail instead of
# silently training on the CPU.
ENV PATH=/opt/venv/bin:/opt/rocm/bin:$PATH \
    HSA_ENABLE_DXG_DETECTION=1 \
    ROCPROFILER_REGISTER_ENABLED=0 \
    JAX_PLATFORMS=rocm,cpu \
    XLA_PYTHON_CLIENT_PREALLOCATE=false

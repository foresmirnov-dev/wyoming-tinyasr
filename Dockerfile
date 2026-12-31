# syntax=docker/dockerfile:1

ARG TINYASR_COMMIT=c2e03f26442ab2e4b9e14c3919a85eede2f86d84

FROM rust:1-bookworm AS lib-builder

ARG TINYASR_COMMIT

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN git init tinyasr \
    && cd tinyasr \
    && git remote add origin https://github.com/dkaraush/tinyasr.git \
    && git fetch --depth 1 origin "${TINYASR_COMMIT}" \
    && git checkout --detach FETCH_HEAD

WORKDIR /src/tinyasr
RUN cargo build --release --features c-api \
    && mkdir -p /out \
    && gcc -shared \
        -Wl,--whole-archive target/release/libtinyasr.a -Wl,--no-whole-archive \
        -Wl,-soname,libtinyasr.so.0 \
        -o /out/libtinyasr.so.0 \
        -lm -lgcc_s -lc \
    && ln -s libtinyasr.so.0 /out/libtinyasr.so

FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TINYASR_LIB=/usr/local/lib/libtinyasr.so.0 \
    TINYASR_MODEL_DIR=/data

COPY --from=lib-builder /out/libtinyasr.so.0 /usr/local/lib/libtinyasr.so.0
RUN ln -s /usr/local/lib/libtinyasr.so.0 /usr/local/lib/libtinyasr.so \
    && ldconfig

RUN groupadd --system --gid 1000 wyoming \
    && useradd --system --uid 1000 --gid wyoming --home-dir /app --create-home wyoming \
    && mkdir -p /data \
    && chown wyoming:wyoming /data

WORKDIR /app
COPY pyproject.toml LICENSE README.md ./
COPY wyoming_tinyasr ./wyoming_tinyasr
COPY scripts ./scripts

RUN pip install ".[zeroconf]"

USER wyoming
VOLUME ["/data"]
EXPOSE 10300

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import socket; s = socket.create_connection(('127.0.0.1', 10300), timeout=3); s.close()"

ENTRYPOINT ["wyoming-tinyasr"]
CMD ["--uri", "tcp://0.0.0.0:10300", "--threads", "4", "--beam-size", "4"]

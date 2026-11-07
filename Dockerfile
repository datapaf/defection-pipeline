# Isolated runtime for Defection candidate execution (Python + Racket + Go + D).
# Build:
#   docker build -t defection-runner:latest .
#
# The pipeline mounts the repo at /workspace and runs tests with --network=none.

FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GOTOOLCHAIN=local

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bash \
        ca-certificates \
        curl \
        gcc \
        libc6-dev \
        racket \
        xz-utils \
    && rm -rf /var/lib/apt/lists/*

# Install a recent Go toolchain for translated Go candidates (`go test`).
ARG GO_VERSION=1.22.10
ARG TARGETARCH
RUN case "${TARGETARCH}" in \
        amd64) GO_ARCH=amd64 ;; \
        arm64) GO_ARCH=arm64 ;; \
        *) echo "Unsupported Docker target architecture: ${TARGETARCH}" >&2; exit 1 ;; \
    esac \
    && curl -fsSL "https://go.dev/dl/go${GO_VERSION}.linux-${GO_ARCH}.tar.gz" -o /tmp/go.tgz \
    && tar -C /usr/local -xzf /tmp/go.tgz \
    && rm /tmp/go.tgz
ENV PATH="/usr/local/go/bin:${PATH}"

# Install DMD for translated D candidates.
ARG DMD_VERSION=2.113.1
RUN curl -fsS https://dlang.org/install.sh -o /tmp/install.sh \
    && bash /tmp/install.sh "dmd-${DMD_VERSION}" -p /opt/dlang </dev/null \
    && rm -f /tmp/install.sh \
    && ln -sf "/opt/dlang/dmd-${DMD_VERSION}/linux/bin64/dmd" /usr/local/bin/dmd \
    && ln -sf "/opt/dlang/dmd-${DMD_VERSION}/linux/bin64/rdmd" /usr/local/bin/rdmd \
    && ln -sf "/opt/dlang/dmd-${DMD_VERSION}/linux/bin64/dub" /usr/local/bin/dub
ENV PATH="/opt/dlang/dmd-${DMD_VERSION}/linux/bin64:${PATH}" \
    LIBRARY_PATH="/opt/dlang/dmd-${DMD_VERSION}/linux/lib64:${LIBRARY_PATH}" \
    LD_LIBRARY_PATH="/opt/dlang/dmd-${DMD_VERSION}/linux/lib64:${LD_LIBRARY_PATH}" \
    DMD=dmd \
    DC=dmd

# Login shells may replace PATH, so expose runtime binaries in /usr/local/bin.
RUN ln -sf /usr/local/bin/python3 /usr/local/bin/python \
    && ln -sf /usr/local/go/bin/go /usr/local/bin/go \
    && ln -sf /usr/local/go/bin/gofmt /usr/local/bin/gofmt

WORKDIR /workspace

# Default command is unused; the pipeline overrides the command per candidate.
CMD ["python", "--version"]

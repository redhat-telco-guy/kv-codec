# ── Stage 1: Build ───────────────────────────────────────────────────────────
# Use Red Hat's official Go UBI image as the builder
FROM registry.access.redhat.com/ubi9/go-toolset:1.22 AS builder

WORKDIR /tmp/build

# Copy go.mod first so layer is cached if deps don't change
COPY go.mod .
RUN go mod download

# Copy source
COPY pkg/ ./pkg/

# Compile the test binary into /tmp (writable by non-root user in go-toolset)
RUN go test -c ./pkg/kvcodec/... -o /tmp/kvcodec.test

# ── Stage 2: Run ─────────────────────────────────────────────────────────────
# Minimal UBI9 runtime — no build tools, smaller attack surface
FROM registry.access.redhat.com/ubi9/ubi-minimal:latest

WORKDIR /app

# Copy the pre-compiled test binary
COPY --from=builder /tmp/kvcodec.test /app/kvcodec.test

# Non-root user (OCP requires this by default)
RUN chown -R 1001:0 /app && chmod -R g=u /app
USER 1001

# Default: run all tests verbosely
# Override CMD in the Job manifest to run benchmarks instead
CMD ["/app/kvcodec.test", "-test.v", "-test.count=1", "-test.timeout=120s"]

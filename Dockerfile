FROM python:3.12-slim AS model-builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libhdf5-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /app/venv
ENV PATH="/app/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY convert.py .
RUN python convert.py

FROM golang:1.26 AS go-builder

WORKDIR /app
COPY go.mod go.sum ./
RUN go mod download

RUN apt-get update && apt-get install -y wget
COPY main.go .

RUN mkdir -p /app/onnx_libs && \
    cd /app/onnx_libs && \
    wget https://github.com/microsoft/onnxruntime/releases/download/v1.26.0/onnxruntime-linux-x64-1.26.0.tgz && \
    tar -xvf onnxruntime-linux-x64-1.26.0.tgz && \
    rm onnxruntime-linux-x64-1.26.0.tgz

RUN CGO_ENABLED=1 go build -ldflags="-s -w" -o main main.go

FROM gcr.io/distroless/cc-debian12

WORKDIR /app
COPY --from=model-builder /app/nsfw_model.onnx ./nsfw_model.onnx
COPY --from=go-builder /app/main ./main
COPY --from=go-builder /app/onnx_libs/onnxruntime-linux-x64-1.26.0/lib/libonnxruntime.so.1.26.0 ./libonnxruntime.so

ENV ONNX_LIB_PATH=/app/libonnxruntime.so

EXPOSE 8080
ENTRYPOINT ["/app/main"]
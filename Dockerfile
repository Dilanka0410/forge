FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    git ripgrep ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Rootless non-privileged execution user (Layer 7 Execution Sandbox)
RUN useradd --create-home --shell /bin/bash --uid 10001 forge
WORKDIR /workspace

COPY pyproject.toml uv.lock* ./
COPY src ./src
COPY .forge ./.forge

RUN pip install --no-cache-dir .

USER forge
ENV HOME=/home/forge
ENV LITELLM_LOCAL_MODEL_COST_MAP=True
ENV CREWAI_TRACING_ENABLED=false

ENTRYPOINT ["forge"]

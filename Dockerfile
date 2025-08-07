# syntax=docker/dockerfile:1.4

# Stage 1: Builder - Fetch and patch the source code
# Using a specific commit hash for reproducibility ensures consistent experimental code.
FROM python:3.11-slim-bookworm AS builder

# Install git to clone the repository
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Clone a specific version of the repository for reproducible builds
ARG REPO_URL=https://github.com/johnathansun/lvlm-vis-data-understanding
ARG COMMIT_HASH=18a641d8e3b0817b12d1b71d6f590494807f354f
RUN git clone "${REPO_URL}" . \
    && git checkout "${COMMIT_HASH}" \
    && rm -rf .git

# Patch 1: Fix broken Python import paths in the cloned source code.
# The source code uses an incorrect root package "public.". This removes it.
RUN find . -type f -name "*.py" -exec sed -i 's/from public\.//g' {} +

# Patch 2: Fix the main experiment script which has broken argument parsing logic.
COPY <<'PYTHON' experiment/generate_responses.py
import io
import sys
import json
import base64
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from experiment.utils import run_trial_threaded, round_to_significant_figures
from experiment.img_utils import hash_image
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run LLM experiments on datasets.")

    parser.add_argument(
        "filepath",
        type=str,
        help="Path to the input dataframe CSV file."
    )

    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="Name of the model to use (e.g., gpt-4.1-2025-04-14, claude-3-5-sonnet-20241022)."
    )

    parser.add_argument(
        "--max_workers",
        type=int,
        default=8,
        help="Number of worker threads to use."
    )

    args = parser.parse_args()

    print(f"Running experiment on {args.filepath} with model {args.model_name}")
    run_trial_threaded(filepath=args.filepath, model_name=args.model_name,
                       max_workers=args.max_workers) # , data_blank=False, data=False 
PYTHON


# Stage 2: Final Image - Create a slim, optimized runtime environment
# This stage uses a minimal Python image for a smaller footprint and improved security.
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Create a non-root user for security best practices
RUN groupadd --gid 1001 appuser && \
    useradd --uid 1001 --gid 1001 --shell /bin/bash --create-home appuser
USER appuser
WORKDIR /app

# Install Python dependencies using requirements.txt for better management.
# Copying requirements.txt first leverages Docker layer caching.
COPY --from=builder /app/requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Copy the patched application code from the builder stage
COPY --chown=appuser:appuser --from=builder /app .

# Add the local user's bin to the PATH for scripts installed by pip
ENV PATH="/home/appuser/.local/bin:${PATH}"

# Copy the entrypoint script and make it executable
COPY --chmod=755 <<'BASH' /app/entrypoint.sh
#!/usr/bin/env bash
set -euo pipefail

# This script runs the main experiment from experiment/generate_responses.py
# It requires API keys to be set as environment variables.
# At least one of OPENAI_API_KEY, ANTHROPIC_API_KEY, or GEMINI_API_KEY must be
# provided, depending on the chosen model.

# --- Example Usage ---
# docker build -t lvlm-vis .
# docker run --rm -it \
#   -e OPENAI_API_KEY="sk-..." \
#   lvlm-vis \
#   data/clusters/input_dataframe.csv --model_name gpt-4.1-2025-04-14 --max_workers 2

echo "Executing experiment with arguments: $@"
python experiment/generate_responses.py "$@"
BASH

ENTRYPOINT ["/app/entrypoint.sh"]

# Set a default command to demonstrate a run.
# Note: API keys must be provided as environment variables at runtime.
CMD ["data/clusters/input_dataframe.csv", "--model_name", "gpt-4.1-2025-04-14", "--max_workers", "2"]

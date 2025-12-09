# syntax=docker/dockerfile:1
ARG PYTHON_VERSION=3.11.6
FROM python:${PYTHON_VERSION}-slim

# Keeps Python from buffering stdout and stderr to avoid situations where
# the application crashes without emitting any logs due to buffering.
ENV PYTHONUNBUFFERED=1

# Create a non-privileged user that the app will run under.
# See https://docs.docker.com/develop/develop-images/dockerfile_best-practices/#user
ARG UID=10001
RUN adduser \
    --disabled-password \
    --gecos "" \
    --home "/home/appuser" \
    --shell "/sbin/nologin" \
    --uid "${UID}" \
    appuser

# Install gcc and other build dependencies.
RUN apt-get update && \
    apt-get install -y \
    gcc \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

USER appuser

RUN mkdir -p /home/appuser/.cache
RUN chown -R appuser /home/appuser/.cache

WORKDIR /home/appuser
RUN mkdir -p /home/appuser/recordings
RUN mkdir -p /home/appuser/transcripts

COPY background-audio.wav /home/appuser/background-audio.wav

COPY requirements.txt .
RUN python -m pip install --user --no-cache-dir -r requirements.txt

RUN python -m pip install --user --no-cache-dir "livekit-agents[elevenlabs]~=1.2"

COPY livekit-plugins-smallestai /home/appuser/livekit-plugins-smallestai
RUN python -m pip install --user --no-cache-dir -e /home/appuser/livekit-plugins-smallestai --config-settings editable_mode=strict

COPY . .

# ensure that any dependent models are downloaded at build-time (if command exists)
# Note: This step is optional - models will be downloaded at runtime if needed
RUN python agent.py download-files 2>/dev/null || echo "download-files command not available, skipping..."

# expose healthcheck port (default 8081, can be overridden via PORT env var)
EXPOSE 8081

# Set default PORT if not provided
ENV PORT=8081

# Run the application.
CMD ["python", "agent.py", "start"]

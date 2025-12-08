#!/bin/bash

# Navigate to the project directory
cd /home/ec2-user/new/modular-microservice-hrffse/

# Export environment variables (load from .env.local if it exists)
# These should be set as environment variables or loaded from a secure config file
# Example: source .env.local
export DEEPGRAM_API_KEY="${DEEPGRAM_API_KEY:-}"
export LIVEKIT_API_KEY="${LIVEKIT_API_KEY:-}"
export LIVEKIT_API_SECRET="${LIVEKIT_API_SECRET:-}"
export LIVEKIT_URL="${LIVEKIT_URL:-}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
export ELEVENLABS_API_KEY="${ELEVENLABS_API_KEY:-}"
export ELEVENLABS_VOICE_ID="${ELEVENLABS_VOICE_ID:-}"

source venv/bin/activate

# Run the lk sip participant create command if necessary
lk sip participant create "$1"

# Check if the Python script is already running
if ! pgrep -f "python3 agent.py dev" > /dev/null; then
    echo "Starting agent.py..."
    nohup python3 agent.py dev > agent.log 2>&1 &
    echo "agent.py started in the background."
else
    echo "agent.py is already running."
fi
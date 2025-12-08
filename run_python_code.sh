#!/bin/bash

# Navigate to the project directory
cd /home/ec2-user/new/modular-microservice-hrffse/

# Export environment variables (load from .env.local if it exists)
# These should be set as environment variables or loaded from a secure config file
# Example: source .env.local
export DEEPGRAM_API_KEY="${DEEPGRAM_API_KEY:-}"

# LiveKit API Key and Secret
export LIVEKIT_API_KEY="${LIVEKIT_API_KEY:-}"
export LIVEKIT_API_SECRET="${LIVEKIT_API_SECRET:-}"
export LIVEKIT_URL="${LIVEKIT_URL:-}"

# OpenAI API Key
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"

# ElevenLabs API Key and Voice ID
export ELEVENLABS_API_KEY="${ELEVENLABS_API_KEY:-}"
export ELEVENLABS_VOICE_ID="${ELEVENLABS_VOICE_ID:-}"

# Run the Python script with 'dev' argument
source venv/bin/activate

python3 agent.py dev
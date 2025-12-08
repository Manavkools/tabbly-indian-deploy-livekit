#!/bin/bash

# Ensure the script is being passed a room name argument
if [ -z "$1" ]; then
    echo "Error: Room name is required."
    exit 1
fi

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

# Activate virtual environment (if required for your Python setup)
source venv/bin/activate

# Get the room name from the first argument
ROOM_NAME=$1

# Execute the delete room command using LiveKit CLI (or API) with the room name passed as an argument
lk room delete "$ROOM_NAME"

# Check if the deletion was successful (you can add more validation based on your environment)
if [ $? -eq 0 ]; then
    echo "Room '$ROOM_NAME' deleted successfully."
else
    echo "Failed to delete room '$ROOM_NAME'."
    exit 1
fi

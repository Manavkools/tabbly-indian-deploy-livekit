#!/bin/bash

# Activate the virtual environment
source venv/bin/activate

# Run the Python script
nohup python3 agent.py dev &

# Optionally, deactivate the virtual environment when the script finishes
deactivate
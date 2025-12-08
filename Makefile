# Makefile for running agent.py in the virtual environment

.PHONY: run

run:
    # Activate the virtual environment and run the Python script
    source venv/bin/activate && python3 agent.py dev

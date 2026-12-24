# Lab-8-AIS477: Multi-Agent SQL Team (LangGraph)

A Supervisor routes questions about the Chinook database between an Analyst,
a Reviewer and a Reporter, with checkpointer memory and human approval.

## Run
pip install -r requirements.txt
python swarm.py

## Architecture
```mermaid
graph TD
    Start --> Supervisor
    Supervisor -.-> Analyst
    Supervisor -.-> Reviewer
    Supervisor -.-> Reporter
    Analyst --> Supervisor
    Reviewer --> Supervisor
    Reporter --> End
```

See `run_log.txt` for a successful run.

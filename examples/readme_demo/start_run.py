"""
README demo, part 1: start a run that pauses on an approval gate — then
kill the process, hard, while the run is paused.

The scaled-down demo tools fake a cluster: get_cluster_state is a safe
read, scale_service mutates state and is gated behind human approval.
Run with a local Ollama server running (ollama serve).
"""

import asyncio
import os
import signal

from kestrion.agent.agent import Agent
from kestrion.agent.decorators import tool
from kestrion.llm.ollama_provider import OllamaProvider


@tool
def get_cluster_state() -> dict:
    """Get the current replica counts for cluster services."""
    return {"checkout-api": {"replicas": 2, "status": "healthy"}}


@tool(requires_approval=True)
def scale_service(service: str, replicas: int) -> dict:
    """Scale a service to a target replica count (mutating)."""
    return {"service": service, "replicas": replicas, "scaled": True}


async def main() -> None:
    agent = Agent(
        provider=OllamaProvider(model="qwen3.5:9b"),
        tools=[get_cluster_state, scale_service],
        store="sqlite:///readme_demo.db",
    )

    print('▶ running: "Check checkout-api and scale it to 3 replicas."')
    result = await agent.run("Check checkout-api and scale it to 3 replicas.")

    print(f"  run_id:  {result.run_id}")
    print(f"  status:  {result.status.value}  ⏸ scale_service needs human approval")
    print("  store:   sqlite:///readme_demo.db (event log + checkpoint persisted)")

    with open(".demo_run_id", "w") as f:
        f.write(result.run_id)

    # Deliberately hard-kill THIS process while the run is paused —
    # SIGKILL so no cleanup, no atexit, nothing. The run is already
    # durably in the store; part 2 proves it by resuming from a
    # brand-new process.
    print("\n💥 killing this process — the paused run stays safe in the store…")
    # SIGKILL wins against buffered stdout too: flush BEFORE dying, or
    # the lines above vanish when the process is killed through a pipe.
    import sys

    sys.stdout.flush()
    sys.stderr.flush()
    os.kill(os.getpid(), signal.SIGKILL)


if __name__ == "__main__":
    asyncio.run(main())

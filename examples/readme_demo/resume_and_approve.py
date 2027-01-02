"""
README demo, part 2: a brand-new process — sharing nothing with part 1
except the store file — reads the paused run, approves the gated tool,
and resumes it to completion.

The same tools must be registered here: resuming actually executes the
now-approved scale_service call, so the resuming Agent needs it.
"""

import asyncio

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

    with open(".demo_run_id") as f:
        run_id = f.read().strip()

    print("▶ fresh process, same store file. Approving the pending tool…")
    result = await agent.approve(run_id)

    print(f"  run_id:  {result.run_id}")
    print(f"  status:  {result.status.value}")
    print(f"  output:  {result.output}")


if __name__ == "__main__":
    asyncio.run(main())

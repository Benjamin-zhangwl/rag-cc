"""Agent Registry — dynamic sub-agent registration for A2A extension.

Allows new sub-agents to be registered at runtime, supporting the
requirement that additional A2A agents can be added later.
"""

from typing import Optional

from loguru import logger

from src.layer2_a2a.protocol import AgentCard


class AgentRegistry:
    """In-memory registry of A2A sub-agents."""

    def __init__(self) -> None:
        self._agents: dict[str, AgentCard] = {}

    def register(self, card: AgentCard) -> None:
        """Register an agent card. Overwrites if agent_id exists."""
        if card.agent_id in self._agents:
            logger.warning(f"Agent {card.agent_id} already registered, overwriting.")
        self._agents[card.agent_id] = card
        logger.info(f"Agent registered: {card.name} ({card.agent_id})")

    def unregister(self, agent_id: str) -> bool:
        if agent_id in self._agents:
            del self._agents[agent_id]
            return True
        return False

    def get(self, agent_id: str) -> Optional[AgentCard]:
        return self._agents.get(agent_id)

    def list_all(self) -> list[AgentCard]:
        return list(self._agents.values())

    def find_by_capability(self, capability: str) -> list[AgentCard]:
        return [
            card
            for card in self._agents.values()
            if capability in card.capabilities
        ]

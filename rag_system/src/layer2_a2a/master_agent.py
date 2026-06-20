"""Master Agent — top-level A2A orchestrator.

Receives tasks that BM25 couldn't answer, dispatches to RouterAgent,
collects results, and returns the refined query for downstream retrieval.
"""

from loguru import logger

from src.layer2_a2a.agent_registry import AgentRegistry
from src.layer2_a2a.protocol import AgentCard, AgentResponse, AgentStatus, TaskMessage
from src.layer2_a2a.router_agent import RouterAgent


class MasterAgent:
    """总 Agent — orchestrates sub-agent routing for query refinement."""

    AGENT_ID = "master-001"
    AGENT_NAME = "MasterOrchestrator"

    def __init__(self) -> None:
        self.card = AgentCard(
            agent_id=self.AGENT_ID,
            name=self.AGENT_NAME,
            description="总调度Agent，负责将用户问题分发给子Agent处理",
            capabilities=["orchestrate", "route", "aggregate"],
            status=AgentStatus.IDLE,
        )
        self._registry = AgentRegistry()
        self._ensure_agents()

    def _ensure_agents(self) -> None:
        """Register sub-agents on startup."""
        router = RouterAgent()
        self._registry.register(router.card)
        logger.info(f"Registered sub-agent: {router.card.name} ({router.card.agent_id})")

    def process(
        self,
        query: str,
        user_info: dict,
        history: list[str],
    ) -> str:
        """Process a query through the A2A agent chain.

        Returns the refined query string for Milvus retrieval.
        """
        self.card.status = AgentStatus.PROCESSING
        logger.info(f"MasterAgent processing: {query[:80]}...")

        # Build task message
        task = TaskMessage(
            query=query,
            user_info=user_info,
            history_context=history,
        )

        # Route to RouterAgent
        response = self._route(task)

        self.card.status = AgentStatus.COMPLETED

        refined = response.refined_query or query
        logger.info(
            f"MasterAgent done. Status={response.status}, "
            f"Sub-queries={len(response.sub_queries)}, "
            f"Refined: {refined[:80]}..."
        )
        return refined

    def _route(self, task: TaskMessage) -> AgentResponse:
        """Dispatch task to the appropriate sub-agent.

        Currently routes everything to RouterAgent.
        Future: select agent based on task characteristics.
        """
        router = RouterAgent()
        try:
            return router.process(task)
        except Exception as e:
            logger.error(f"RouterAgent failed: {e}")
            return AgentResponse(
                task_id=task.task_id,
                agent_id=RouterAgent.AGENT_ID,
                refined_query=task.query,
                status="error",
                notes=str(e),
            )

    def get_registered_agents(self) -> list[AgentCard]:
        return self._registry.list_all()

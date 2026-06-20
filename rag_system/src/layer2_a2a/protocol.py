"""A2A (Agent-to-Agent) protocol message definitions.

Simplified but faithful implementation of the A2A communication model:
  - TaskMessage: A task dispatched to an agent
  - AgentCard:  An agent's identity and capabilities
  - AgentResponse: An agent's reply after processing a task
  - AgentStatus:  Lifecycle status of an agent
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import uuid


class AgentStatus(str, Enum):
    IDLE = "idle"
    PROCESSING = "processing"
    WAITING = "waiting"
    ERROR = "error"
    COMPLETED = "completed"


@dataclass
class AgentCard:
    """Identity + capability declaration for an A2A agent."""

    agent_id: str
    name: str
    description: str = ""
    capabilities: list[str] = field(default_factory=list)
    status: AgentStatus = AgentStatus.IDLE
    max_iterations: int = 1


@dataclass
class TaskMessage:
    """A unit of work dispatched through the A2A protocol.

    Carries the original query, user metadata, and any accumulated context.
    """

    task_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    query: str = ""
    refined_query: str = ""
    user_info: dict = field(default_factory=dict)
    history_context: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    # Validation state
    is_valid: bool = True
    validation_notes: str = ""


@dataclass
class AgentResponse:
    """Reply from an agent after processing a TaskMessage."""

    task_id: str = ""
    agent_id: str = ""
    refined_query: str = ""
    sub_queries: list[str] = field(default_factory=list)
    status: str = "ok"           # "ok" | "retry" | "error"
    notes: str = ""
    iteration: int = 0

"""Tests for A2A protocol, RouterAgent, and MasterAgent."""

import pytest
from src.layer2_a2a.protocol import (
    AgentCard,
    AgentStatus,
    TaskMessage,
    AgentResponse,
)
from src.layer2_a2a.router_agent import RouterAgent
from src.layer2_a2a.agent_registry import AgentRegistry


class TestProtocol:
    def test_task_message_defaults(self):
        tm = TaskMessage(query="测试问题")
        assert tm.task_id
        assert len(tm.task_id) == 12
        assert tm.query == "测试问题"
        assert tm.is_valid is True

    def test_agent_card(self):
        card = AgentCard(
            agent_id="test-001",
            name="TestAgent",
            capabilities=["search"],
        )
        assert card.agent_id == "test-001"
        assert card.status == AgentStatus.IDLE

    def test_agent_response(self):
        resp = AgentResponse(
            task_id="abc123",
            agent_id="r-001",
            refined_query="优化后的问题",
            sub_queries=["子问题1", "子问题2"],
            status="ok",
        )
        assert resp.status == "ok"
        assert len(resp.sub_queries) == 2


class TestRouterAgent:
    def setup_method(self):
        self.agent = RouterAgent()

    def test_denoise_removes_fillers(self):
        query = "嗯那个，就是说怎么查看订单？"
        cleaned = self.agent._denoise(query)
        assert "嗯" not in cleaned
        assert "那个" not in cleaned
        assert "怎么查看订单" in cleaned

    def test_denoise_collapses_whitespace(self):
        query = "  如何   重置   密码？  "
        cleaned = self.agent._denoise(query)
        assert cleaned == "如何 重置 密码？"

    def test_split_simple_query(self):
        result = self.agent._split("如何查看订单？")
        assert len(result) == 1
        assert result[0] == "如何查看订单？"

    def test_split_numbered_query(self):
        result = self.agent._split("1. 如何下单 2. 如何支付 3. 如何退款")
        assert len(result) >= 2

    def test_validate_empty(self):
        valid, notes = self.agent._validate("")
        assert not valid
        assert "空" in notes

    def test_validate_normal(self):
        valid, notes = self.agent._validate("如何查看订单？")
        assert valid
        assert notes == "ok"

    def test_validate_sql_injection(self):
        valid, notes = self.agent._validate("DROP TABLE users;")
        assert not valid

    def test_validate_xss(self):
        valid, notes = self.agent._validate("<script>alert(1)</script>")
        assert not valid

    def test_augment_context_adds_prefix(self):
        query = "当前问题？"
        history = ["Q: 你好\nA: 你好！"]
        result = self.agent._augment_context(query, history)
        assert "【历史对话上下文】" in result
        assert "【当前问题】" in result
        assert "当前问题？" in result

    def test_full_process_valid_query(self):
        task = TaskMessage(query="如何查看订单状态？", user_info={}, history_context=[])
        resp = self.agent.process(task)
        assert resp.status == "ok"
        assert resp.refined_query


class TestAgentRegistry:
    def test_register_and_get(self):
        reg = AgentRegistry()
        card = AgentCard(agent_id="a1", name="Agent1")
        reg.register(card)
        assert reg.get("a1") is card

    def test_find_by_capability(self):
        reg = AgentRegistry()
        reg.register(AgentCard(agent_id="a1", name="Searcher", capabilities=["search"]))
        reg.register(AgentCard(agent_id="a2", name="Writer", capabilities=["write"]))
        searchers = reg.find_by_capability("search")
        assert len(searchers) == 1
        assert searchers[0].name == "Searcher"

    def test_unregister(self):
        reg = AgentRegistry()
        reg.register(AgentCard(agent_id="a1", name="Agent1"))
        assert reg.unregister("a1") is True
        assert reg.get("a1") is None

    def test_list_all(self):
        reg = AgentRegistry()
        reg.register(AgentCard(agent_id="a1", name="A"))
        reg.register(AgentCard(agent_id="a2", name="B"))
        assert len(reg.list_all()) == 2

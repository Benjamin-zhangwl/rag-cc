"""
Streamlit Chatbox 自测前端 — A2A Multi-Agent RAG System.

启动方式:
    streamlit run frontend/chat_app.py --server.port 8501
"""

import json
import time
from typing import Optional

import requests
import streamlit as st

# ──────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="A2A RAG — 自测控制台",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────
# Sidebar — 请求参数配置
# ──────────────────────────────────────────────────────────────────────────
st.sidebar.markdown("## ⚙️ 请求参数")

API_BASE = st.sidebar.text_input(
    "API 地址",
    value="http://localhost:8000",
    help="FastAPI 后端地址",
)

SECTION_ID = st.sidebar.text_input(
    "板块 ID (section_id)",
    value="section_001",
)

USER_ID = st.sidebar.text_input(
    "用户 ID (user_id)",
    value="user_001",
)

DEPT_ID = st.sidebar.text_input(
    "部门 ID (dept_id)",
    value="dept_hr",
)

USER_LEVEL = st.sidebar.slider(
    "权限等级 (user_level)",
    min_value=1,
    max_value=5,
    value=3,
    help="1=public · 5=top_secret",
)

st.sidebar.divider()

# ──────────────────────────────────────────────────────────────────────────
# Sidebar — 快捷预设
# ──────────────────────────────────────────────────────────────────────────
st.sidebar.markdown("### 📋 快捷预设")

preset = st.sidebar.selectbox(
    "切换角色",
    [
        "自定义",
        "HR-普通员工 (level 3)",
        "HR-主管 (level 5)",
        "Finance-普通员工 (level 2)",
        "外部访客 (level 1)",
    ],
)

if preset != "自定义":
    preset_map = {
        "HR-普通员工 (level 3)": ("dept_hr", 3),
        "HR-主管 (level 5)": ("dept_hr", 5),
        "Finance-普通员工 (level 2)": ("dept_finance", 2),
        "外部访客 (level 1)": ("dept_public", 1),
    }
    if preset in preset_map:
        dept_val, level_val = preset_map[preset]
        # 不自动覆盖侧边栏输入，用户手动点击才生效
        if st.sidebar.button("应用预设"):
            # 通过 query params hack 无法直接修改 widget 值，提示用户修改
            st.sidebar.info(
                f"请手动修改: dept_id → **{dept_val}**, user_level → **{level_val}**"
            )

st.sidebar.divider()
if st.sidebar.button("🗑️ 清空对话", use_container_width=True):
    st.session_state.messages = []
    st.rerun()

# ──────────────────────────────────────────────────────────────────────────
# Main area
# ──────────────────────────────────────────────────────────────────────────
st.title("🤖 A2A Multi-Agent RAG — 自测控制台")
st.caption(
    f"**4 层管线**: BM25 → A2A Agent 调度 → Milvus 向量检索 → Qwen 2.5-7B 生成"
)

# ──────────────────────────────────────────────────────────────────────────
# Session state init
# ──────────────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "request_count" not in st.session_state:
    st.session_state.request_count = 0

# ──────────────────────────────────────────────────────────────────────────
# Call API
# ──────────────────────────────────────────────────────────────────────────
def call_rag_api(query: str) -> Optional[dict]:
    """POST /api/rag, returns response dict or None on failure."""
    url = f"{API_BASE.rstrip('/')}/api/rag"
    payload = {
        "section_id": SECTION_ID,
        "user_id": USER_ID,
        "dept_id": DEPT_ID,
        "user_level": USER_LEVEL,
        "query": query,
    }
    try:
        start = time.time()
        resp = requests.post(url, json=payload, timeout=120)
        elapsed = time.time() - start
        if resp.status_code == 200:
            data = resp.json()
            data["_elapsed"] = round(elapsed, 3)
            return data
        else:
            return {
                "answer": f"API 错误 (HTTP {resp.status_code}): {resp.text[:300]}",
                "source": "error",
                "confidence": 0.0,
                "cached": False,
                "_elapsed": round(elapsed, 3),
            }
    except requests.exceptions.ConnectionError:
        return {
            "answer": f"❌ 无法连接后端 {url}，请确认 FastAPI 已启动。",
            "source": "error",
            "confidence": 0.0,
            "cached": False,
            "_elapsed": 0,
        }
    except Exception as e:
        return {
            "answer": f"请求异常: {str(e)[:300]}",
            "source": "error",
            "confidence": 0.0,
            "cached": False,
            "_elapsed": 0,
        }


# ──────────────────────────────────────────────────────────────────────────
# Source badge
# ──────────────────────────────────────────────────────────────────────────
SOURCE_COLORS = {
    "bm25": "green",
    "llm": "blue",
    "milvus": "orange",
    "rejected": "red",
    "error": "red",
}

SOURCE_LABELS = {
    "bm25": "📚 BM25 命中",
    "llm": "🧠 LLM 生成",
    "milvus": "🔍 向量检索",
    "rejected": "🚫 已拒绝",
    "error": "❌ 错误",
}


def render_source_tag(source: str, confidence: float, elapsed: float, cached: bool):
    """Display a colored tag showing answer source."""
    color = SOURCE_COLORS.get(source, "gray")
    label = SOURCE_LABELS.get(source, source)
    parts = [label, f"置信度: {confidence:.3f}", f"耗时: {elapsed:.2f}s"]
    if cached:
        parts.append("💾 缓存命中")
    tags_html = "  ".join(
        f'<code style="background:#{color}1a; color:{color}; '
        f'border:1px solid {color}; padding:2px 8px; border-radius:4px; '
        f'font-size:0.78rem">{p}</code>'
        for p in parts
    )
    st.markdown(tags_html, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────
# Render chat history
# ──────────────────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and "meta" in msg:
            meta = msg["meta"]
            st.markdown(msg["content"])
            render_source_tag(
                meta.get("source", "unknown"),
                meta.get("confidence", 0),
                meta.get("elapsed", 0),
                meta.get("cached", False),
            )
        else:
            st.markdown(msg["content"])

# ──────────────────────────────────────────────────────────────────────────
# Chat input
# ──────────────────────────────────────────────────────────────────────────
if prompt := st.chat_input("输入你的问题，按回车发送..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Call API
    with st.chat_message("assistant"):
        with st.spinner("处理中..."):
            result = call_rag_api(prompt)

        if result:
            st.markdown(result["answer"])
            render_source_tag(
                result.get("source", "unknown"),
                result.get("confidence", 0),
                result.get("_elapsed", 0),
                result.get("cached", False),
            )

            # Hover to see raw JSON
            with st.expander("🔍 查看原始响应"):
                st.json({k: v for k, v in result.items() if k != "_elapsed"})

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "meta": {
                        "source": result.get("source", "unknown"),
                        "confidence": result.get("confidence", 0),
                        "elapsed": result.get("_elapsed", 0),
                        "cached": result.get("cached", False),
                    },
                }
            )
        else:
            st.error("无响应")

    st.session_state.request_count += 1

# ──────────────────────────────────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────────────────────────────────
st.divider()
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("对话轮次", len(st.session_state.messages) // 2)
with col2:
    st.metric("API 调用次数", st.session_state.request_count)
with col3:
    st.caption(
        f"当前参数 | section: `{SECTION_ID}` | user: `{USER_ID}` "
        f"| dept: `{DEPT_ID}` | level: `{USER_LEVEL}`"
    )

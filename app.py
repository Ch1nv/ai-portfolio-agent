import uuid
import streamlit as st

from sqlite_memory import SQLiteSessionMemory
from agent import portfolio_agent

st.set_page_config(
    page_title="AI Portfolio Agent",
    page_icon="🤖",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: #f8fafc;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    margin-bottom: 4px;
}

.subtitle {
    color: #64748b;
    margin-bottom: 24px;
}

.chat-container {
    max-width: 900px;
    margin: auto;
}

.user-bubble {
    background: #2563eb;
    color: white;
    padding: 14px 18px;
    border-radius: 18px 18px 4px 18px;
    margin: 12px 0 12px auto;
    max-width: 75%;
    line-height: 1.6;
}

.agent-bubble {
    background: white;
    color: #0f172a;
    padding: 14px 18px;
    border-radius: 18px 18px 18px 4px;
    margin: 12px auto 12px 0;
    max-width: 75%;
    line-height: 1.6;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.08);
}

.session-box {
    background: white;
    padding: 14px;
    border-radius: 14px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
    margin-bottom: 12px;
}

.small-muted {
    color: #64748b;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# ---------- Session Init ----------

if "session_id" not in st.session_state:
    st.session_state.session_id = f"session_{uuid.uuid4().hex[:8]}"

if "memory" not in st.session_state:
    st.session_state.memory = SQLiteSessionMemory(
        db_path="chat_memory.db",
        session_id=st.session_state.session_id,
        max_turns=6
    )

if "messages" not in st.session_state:
    st.session_state.messages = []


# ---------- Sidebar ----------

with st.sidebar:
    st.markdown("## AI Portfolio Agent")

    st.markdown(
        f"""
        <div class="session-box">
            <div class="small-muted">Current Session</div>
            <b>{st.session_state.session_id}</b>
        </div>
        """,
        unsafe_allow_html=True
    )

    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.session_id = f"session_{uuid.uuid4().hex[:8]}"
        st.session_state.memory = SQLiteSessionMemory(
            db_path="chat_memory.db",
            session_id=st.session_state.session_id,
            max_turns=6
        )
        st.session_state.messages = []
        st.rerun()

    if st.button("Clear Current Memory", use_container_width=True):
        st.session_state.memory.clear()
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")

    st.markdown("### Memory Summary")
    summary = st.session_state.memory.get_summary()
    st.caption(summary)

    st.markdown("---")

    st.markdown("### Suggested Questions")
    suggestions = [
        "請介紹我的物件辨識專案",
        "幫我整理我的 AI 專案亮點",
        "我的肺結節專案有什麼技術亮點？",
    ]

    for s in suggestions:
        if st.button(s, use_container_width=True):
            st.session_state.pending_question = s
            st.rerun()


# ---------- Main UI ----------

st.markdown('<div class="chat-container">', unsafe_allow_html=True)

st.markdown(
    """
    <div class="main-title">AI Portfolio Agent</div>
    <div class="subtitle">
        Gemini + FAISS + Agentic RAG + SQLite Memory
    </div>
    """,
    unsafe_allow_html=True
)

# Welcome message
if not st.session_state.messages:
    st.markdown(
        """
        <div class="agent-bubble">
        你好，我是你的 AI Portfolio Agent。<br><br>
        你可以問我履歷、YOLO 專案、肺結節偵測、異常偵測、客戶分群，或請我幫你整理面試回答。
        </div>
        """,
        unsafe_allow_html=True
    )

# Render messages
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(
            f"<div class='user-bubble'>{msg['content']}</div>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"<div class='agent-bubble'>{msg['content']}</div>",
            unsafe_allow_html=True
        )


# ---------- Input Handling ----------

question = st.chat_input("請輸入你的問題...")

if "pending_question" in st.session_state:
    question = st.session_state.pending_question
    del st.session_state.pending_question

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    st.markdown(
        f"<div class='user-bubble'>{question}</div>",
        unsafe_allow_html=True
    )

    with st.spinner("Agent thinking..."):
        answer = portfolio_agent(
            question,
            st.session_state.memory
        )

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })

    st.markdown(
        f"<div class='agent-bubble'>{answer}</div>",
        unsafe_allow_html=True
    )

st.markdown("</div>", unsafe_allow_html=True)
import json
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st


LOG_PATH = "data/log/rag_logs.jsonl"
MEMORY_DB_PATH = "chat_memory.db"


st.set_page_config(
    page_title="RAG Admin Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("RAG Admin Dashboard")


def load_rag_logs(path=LOG_PATH):
    file = Path(path)

    if not file.exists():
        return pd.DataFrame()

    records = []

    with open(file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    return pd.DataFrame(records)


def load_messages(session_id=None):
    conn = sqlite3.connect(MEMORY_DB_PATH)

    query = """
    SELECT session_id, role, content, created_at
    FROM messages
    """

    params = []

    if session_id:
        query += " WHERE session_id = ?"
        params.append(session_id)

    query += " ORDER BY created_at ASC"

    df = pd.read_sql_query(query, conn, params=params)
    conn.close()

    return df


logs_df = load_rag_logs()

if logs_df.empty:
    st.warning("目前還沒有 RAG logs。")
    st.stop()


# -------------------------
# Sidebar Filters
# -------------------------

st.sidebar.header("Filters")

session_options = ["All"] + sorted(logs_df["session_id"].dropna().unique().tolist())

selected_session = st.sidebar.selectbox(
    "Session",
    session_options
)

if selected_session != "All":
    logs_df = logs_df[logs_df["session_id"] == selected_session]


# -------------------------
# Overview Metrics
# -------------------------

st.subheader("Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total RAG Calls", len(logs_df))
col2.metric("Unique Sessions", logs_df["session_id"].nunique())

if "grounding" in logs_df.columns:
    grounded_rate = logs_df["grounding"].apply(
        lambda x: x.get("grounded", False) if isinstance(x, dict) else False
    ).mean()
    col3.metric("Grounded Rate", f"{grounded_rate:.1%}")

if "grader" in logs_df.columns:
    relevant_rate = logs_df["grader"].apply(
        lambda x: x.get("relevant", False) if isinstance(x, dict) else False
    ).mean()
    col4.metric("Relevant Rate", f"{relevant_rate:.1%}")


# -------------------------
# Latency
# -------------------------

st.subheader("Latency")

def get_total_latency(row):
    latency = row.get("full_latency") or row.get("retrieval_latency")

    if isinstance(latency, dict):
        return latency.get("Total", None) or latency.get("Retrieval Total", None)

    return None


logs_df["total_latency"] = logs_df.apply(get_total_latency, axis=1)

latency_df = logs_df.dropna(subset=["total_latency"])

if not latency_df.empty:
    st.line_chart(
        latency_df[["timestamp", "total_latency"]].set_index("timestamp")
    )

    st.metric(
        "Average Latency",
        f"{latency_df['total_latency'].mean():.2f}s"
    )
else:
    st.info("目前 log 裡沒有 total latency。")


# -------------------------
# Source Hit Count
# -------------------------

st.subheader("Most Retrieved Sources")

source_rows = []

for _, row in logs_df.iterrows():
    chunks = row.get("retrieved_chunks", [])

    if isinstance(chunks, list):
        for c in chunks:
            source_rows.append({
                "source": c.get("source"),
                "chunk_id": c.get("chunk_id"),
                "retriever": c.get("retriever"),
                "score": c.get("score")
            })

source_df = pd.DataFrame(source_rows)

if not source_df.empty:
    source_count = source_df["source"].value_counts()
    st.bar_chart(source_count)
    st.dataframe(source_df, use_container_width=True)
else:
    st.info("沒有 retrieved_chunks 資料。")


# -------------------------
# RAG Call Detail
# -------------------------

st.subheader("RAG Call Detail")

logs_df = logs_df.sort_values("timestamp", ascending=False)

for idx, row in logs_df.iterrows():
    with st.expander(f'{row.get("timestamp")}｜{row.get("question")}'):
        st.markdown("### Question")
        st.write(row.get("question"))

        st.markdown("### Generated Queries")
        queries = row.get("queries", [])
        if isinstance(queries, list):
            for q in queries:
                st.write(f"- {q}")

        st.markdown("### Retrieved Chunks")
        chunks = row.get("retrieved_chunks", [])
        if isinstance(chunks, list):
            st.dataframe(pd.DataFrame(chunks), use_container_width=True)

        st.markdown("### Grader")
        st.json(row.get("grader", {}))

        st.markdown("### Grounding")
        st.json(row.get("grounding", {}))

        st.markdown("### Answer")
        st.write(row.get("answer", ""))


# -------------------------
# Conversation Viewer
# -------------------------

st.subheader("Conversation Viewer")

if selected_session != "All":
    messages_df = load_messages(selected_session)

    if not messages_df.empty:
        for _, msg in messages_df.iterrows():
            if msg["role"] == "user":
                st.markdown(f"**User:** {msg['content']}")
            else:
                st.markdown(f"**Assistant:** {msg['content']}")
            st.caption(msg["created_at"])
    else:
        st.info("這個 session 沒有對話紀錄。")
else:
    st.info("請在左側選一個 session 查看完整對話。")
import os
import json
import faiss
import numpy as np
from dotenv import load_dotenv
from google import genai

from rag_utils import normalize_vectors
from embed import embed_text
from sqlite_rag_store import SQLiteRAGStore

from rank_bm25 import BM25Okapi

import re
import jieba

import time

import json
from datetime import datetime

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

index = faiss.read_index("faiss.index")
faiss_ids = np.load("faiss_ids.npy")
rag_store = SQLiteRAGStore(db_path="rag_store.db")

SCORE_THRESHOLD = 0.01

def tokenize_text(text):
    text = text.lower()

    chinese_tokens = list(jieba.cut(text))
    english_tokens = re.findall(r"[a-zA-Z0-9_+-]+", text)

    tokens = chinese_tokens + english_tokens

    return [t.strip() for t in tokens if t.strip()]

all_chunks = []

with rag_store._connect() as conn:
    rows = conn.execute("""
        SELECT 
            chunks.id,
            documents.source,
            chunks.chunk_index,
            chunks.text
        FROM chunks
        JOIN documents ON chunks.document_id = documents.id
        ORDER BY chunks.id
    """).fetchall()

for row in rows:
    all_chunks.append({
        "id": row[0],
        "source": row[1],
        "chunk_id": row[2],
        "text": row[3]
    })



tokenized_corpus = [
    tokenize_text(chunk["text"])
    for chunk in all_chunks
]

bm25 = BM25Okapi(tokenized_corpus)

def rewrite_queries(question: str) -> list[str]:
    prompt = f"""
你是 RAG Query Rewriter。

請產生 5 個適合搜尋作品集文件的查詢句。

規則：
1. 保留原意
2. 若問題太泛（例如：介紹我的專案）
   自動補充可能相關背景詞：
   AI project, portfolio, YOLO, lung nodule,
   anomaly detection, customer segmentation,
   computer vision, machine learning
3. 中英文混合可接受
4. 只輸出 JSON array

問題：
{question}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    text = clean_json_text(response.text)

    try:
        queries = json.loads(text)
        if isinstance(queries, list):
            return [q.strip() for q in queries if isinstance(q, str) and q.strip()]
    except Exception:
        pass

    return [question]


def multi_query_retrieve(question, top_k_per_query=8, final_top_k=8, debug=False):
    latency = {}
    t_total = time.time()

    original_question = question

    # Generic Query Expansion
    generic_words = [
        "專案", "作品", "能力", "經歷",
        "介紹我", "自我介紹", "履歷",
        "亮點", "技能", "背景"
    ]

    if any(w in question for w in generic_words):
        question += " AI portfolio project experience skills"

    t0 = time.time()
    queries = rewrite_queries(question)
    latency["Query Rewrite"] = time.time() - t0

    all_results = {}

    t0 = time.time()

    for q in queries:
        results = hybrid_retrieve(q, top_k=top_k_per_query)

        for r in results:
            key = (r["source"], r["chunk_id"])

            if key not in all_results:
                all_results[key] = r
            else:
                all_results[key]["score"] = max(
                    all_results[key]["score"],
                    r["score"]
                )
                old_retrievers = set(all_results[key].get("retriever", "").split("+"))
                new_retrievers = set(r.get("retriever", "").split("+"))

                merged_retrievers = old_retrievers | new_retrievers
                merged_retrievers.discard("")

                all_results[key]["retriever"] = "+".join(sorted(merged_retrievers))

    latency["Hybrid Retrieval"] = time.time() - t0

    merged_results = list(all_results.values())
    merged_results.sort(key=lambda x: x["score"], reverse=True)

    top_candidates = merged_results[:30]

    t0 = time.time()

    reranked_results = rerank_results(
        original_question,
        top_candidates,
        final_top_k=20
    )

    latency["Rerank"] = time.time() - t0

    t0 = time.time()

    final_results = apply_adaptive_source_diversity(
        reranked_results,
        final_top_k=final_top_k,
        max_per_source=3
    )

    latency["Source Diversity"] = time.time() - t0
    latency["Retrieval Total"] = time.time() - t_total

    if debug:
        print("\n========== RAG DEBUG ==========")
        print("Original Question:")
        print(original_question)

        print("\nExpanded Question:")
        print(question)

        print("\nGenerated Queries:")
        for i, q in enumerate(queries, 1):
            print(f"{i}. {q}")

        print(f"\nCandidate Count Before Rerank: {len(top_candidates)}")

        # 👇 加這裡
        print("\nTop 5 Before Rerank:")
        for i, r in enumerate(top_candidates[:5], 1):
            print(
                f'{i}. Source={r["source"]}, '
                f'Chunk={r["chunk_id"]}, '
                f'Score={r["score"]:.4f}, '
                f'Retriever={r.get("retriever", "unknown")}'
            )

        print("\nRetrieved Chunks:")
        for i, r in enumerate(final_results, 1):
            print(
                f'{i}. Source={r["source"]}, '
                f'Chunk={r["chunk_id"]}, '
                f'Score={r["score"]:.4f}, '
                f'Retriever={r.get("retriever", "unknown")}'
            )

        print("\nSource Count After Diversity:")
        source_count = {}
        for r in final_results:
            source_count[r["source"]] = source_count.get(r["source"], 0) + 1

        for source, count in source_count.items():
            print(f"{source}: {count}")

        print("\nRetrieval Latency:")
        for name, sec in latency.items():
            print(f"{name}: {sec:.2f}s")

        print("========== END DEBUG ==========\n")

    debug_data = {
        "original_question": original_question,
        "expanded_question": question,
        "queries": queries,
        "top_candidates": top_candidates,
        "final_results": final_results,
        "latency": latency
    }

    return final_results, debug_data


def rerank_results(question, results, final_top_k=8):
    if not results:
        return []

    candidates_text = ""

    for i, r in enumerate(results, 1):
        candidates_text += f"""
候選 {i}
Source: {r["source"]}
Chunk: {r["chunk_id"]}
Vector Score: {r["score"]:.4f}
Text:
{r["text"]}
"""

    prompt = f"""
你是 RAG Reranker。

請根據 Question，重新排序下方候選 chunks 的相關性。

規則：
1. 越能直接回答 Question，排名越前面
2. 不要只看 Vector Score，要看內容語意
3. 請只輸出 JSON array
4. JSON array 內放候選編號，例如：[3, 1, 5, 2]
5. 最多輸出 {final_top_k} 個

Question:
{question}

Candidates:
{candidates_text}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    text = clean_json_text(response.text)

    try:
        ranked_ids = json.loads(text)

        reranked = []
        for idx in ranked_ids:
            if isinstance(idx, int) and 1 <= idx <= len(results):
                reranked.append(results[idx - 1])

        return reranked[:final_top_k]

    except Exception:
        return results[:final_top_k]



def apply_source_diversity(results, max_per_source=3):
    source_count = {}
    diversified = []

    for r in results:
        source = r["source"]

        if source_count.get(source, 0) >= max_per_source:
            continue

        diversified.append(r)
        source_count[source] = source_count.get(source, 0) + 1

    return diversified



def apply_adaptive_source_diversity(results, final_top_k=8, max_per_source=3):
    if not results:
        return []

    top_sources = [r["source"] for r in results[:final_top_k]]

    unique_sources = set(top_sources)

    # 如果前 8 名幾乎都來自同一個 source
    # 代表這是單一專案問題，不要硬做 diversity
    if len(unique_sources) <= 2:
        return results[:final_top_k]

    source_count = {}
    diversified = []

    for r in results:
        source = r["source"]

        if source_count.get(source, 0) >= max_per_source:
            continue

        diversified.append(r)
        source_count[source] = source_count.get(source, 0) + 1

        if len(diversified) >= final_top_k:
            break

    return diversified


def retrieve(query, top_k=5):
    query_embedding = embed_text(query)

    query_embedding = np.array([query_embedding], dtype="float32")
    query_embedding = normalize_vectors(query_embedding)

    scores, indices = index.search(query_embedding, top_k)

    results = []

    for score, faiss_idx in zip(scores[0], indices[0]):
        if faiss_idx == -1:
            continue

        chunk_db_id = int(faiss_ids[faiss_idx])
        chunk = rag_store.get_chunk_by_id(chunk_db_id)

        if chunk is None:
            continue

        results.append({
            "score": float(score),
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "retriever": "faiss"
        })

    return results

def bm25_retrieve(query, top_k=5):
    tokenized_query = tokenize_text(query)

    scores = bm25.get_scores(tokenized_query)

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for idx in top_indices:
        chunk = all_chunks[idx]
        score = float(scores[idx])

        if score <= 0:
            continue

        results.append({
            "score": score,
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "retriever": "bm25"
        })

    return results


def hybrid_retrieve(query, top_k=12, rrf_k=60):
    faiss_results = retrieve(query, top_k=top_k)
    bm25_results = bm25_retrieve(query, top_k=top_k)

    fused = {}

    def add_results(results, retriever_name):
        for rank, r in enumerate(results, 1):
            key = (r["source"], r["chunk_id"])

            rrf_score = 1 / (rrf_k + rank)

            if key not in fused:
                fused[key] = {
                    **r,
                    "score": 0.0,
                    "retriever": retriever_name
                }

            fused[key]["score"] += rrf_score

            if retriever_name not in fused[key]["retriever"]:
                fused[key]["retriever"] += f"+{retriever_name}"

    add_results(faiss_results, "faiss")
    add_results(bm25_results, "bm25")

    results = list(fused.values())
    results.sort(key=lambda x: x["score"], reverse=True)

    return results


def is_retrieval_good(results):
    if not results:
        return False

    best_score = results[0]["score"]

    return best_score >= SCORE_THRESHOLD


def build_context(results):
    blocks = []

    for r in results:
        blocks.append(
            f"""
[Source: {r["source"]} | Chunk: {r["chunk_id"]} | Score: {r["score"]:.4f}]
{r["text"]}
"""
        )

    return "\n".join(blocks)


def clean_json_text(text: str) -> str:
    text = text.strip()

    if text.startswith("```"):
        text = text.replace("```json", "").replace("```", "").strip()

    return text


def save_rag_log(record, path="data/log/rag_logs.jsonl"):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

def grade_retrieval(question, results):
    context = build_context(results)

    prompt = f"""
你是 RAG Retrieval Grader。

你的任務是判斷下方 Context 是否足以回答 Question。

請只輸出 JSON，不要加其他文字。

輸出格式：
{{
  "relevant": true 或 false,
  "reason": "簡短說明原因"
}}

判斷標準：
1. 如果 Question 是廣泛介紹、整理、總結類問題，只要 Context 包含一個以上專案資訊，就判斷為 true
2. 如果 Context 包含專案名稱、方法、模型、資料集、成果、技術亮點任一資訊，且可用來組成回答，判斷為 true
3. 只有在 Context 完全無關，或只出現零散無法使用的文字時，才判斷為 false
4. 不要因為 Question 很廣泛就判斷為 false

Question:
{question}

Context:
{context}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    text = clean_json_text(response.text)

    try:
        result = json.loads(text)
        return bool(result["relevant"]), result.get("reason", "")
    except Exception:
        return False, f"Retrieval grader 回傳格式錯誤：{text}"


def check_grounding(question, answer, results):
    context = build_context(results)

    prompt = f"""
你是 RAG Answer Grounding Checker。

你的任務是判斷 Answer 是否完全根據 Context 回答。

請只輸出 JSON，不要加其他文字。

輸出格式：
{{
  "grounded": true 或 false,
  "reason": "簡短說明原因"
}}

判斷標準：
1. Answer 的主要內容是否都能在 Context 中找到依據
2. 是否有編造 Context 沒有提到的資訊
3. 是否有過度推論
4. 如果 Answer 大部分有根據，但有少量未被支持的細節，請判斷為 false

Question:
{question}

Context:
{context}

Answer:
{answer}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    text = clean_json_text(response.text)

    try:
        result = json.loads(text)
        return bool(result["grounded"]), result.get("reason", "")
    except Exception:
        return False, f"Grounding checker 回傳格式錯誤：{text}"


def route_question(question, memory):
    summary = memory.get_summary()
    history = memory.get_history_text()

    prompt = f"""
你是使用者意圖分類器。

請根據長期摘要、最近對話與最新訊息，判斷使用者意圖。

只輸出以下其中一個：
RAG_QUERY
CHAT
SHARE
FOLLOWUP

分類規則：
RAG_QUERY：
- 只要提到：
專案 / project / 履歷 / 作品集 / 經歷 / 技能 / 亮點 / 介紹我
都判定為 RAG_QUERY
- 要求統整、介紹、比較、整理作品集內容

CHAT：
- 一般聊天、問候、心情、天氣、日常閒聊

SHARE：
- 使用者分享近況、描述正在做的事
- 不是在要求查詢或整理資料

FOLLOWUP：
- 延續上一輪對話，例如：幫我縮短、再詳細一點、翻成英文、其他呢、改成面試版

不確定時：
- 如果像是在問作品集內容 → RAG_QUERY
- 如果只是陳述近況 → SHARE
- 如果只是聊天 → CHAT

長期摘要：
{summary}

最近對話：
{history}

最新訊息：
{question}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    route = response.text.strip().upper()

    if "RAG_QUERY" in route:
        return "RAG_QUERY"
    if "FOLLOWUP" in route:
        return "FOLLOWUP"
    if "SHARE" in route:
        return "SHARE"
    return "CHAT"

def summarize_memory(memory):
    history = memory.get_history_text()
    old_summary = memory.get_summary()

    prompt = f"""
你是長期記憶整理助手。

請將對話整理成「精簡長期記憶」。

只保留：
1. 使用者名字
2. 使用者長期背景
3. 使用者偏好
4. 正在進行的重要專案
5. 已完成的重要專案名稱
6. 未完成的重要任務

不要保留：
- 專案技術細節
- 模型指標
- 資料集大小
- 超參數
- 一次性閒聊
- 重複內容
- 可由 RAG 文件查到的細節

限制：
- 最多 8 行
- 每行一句
- 使用繁體中文
- 不要加開場白
- 不要寫「好的，以下是」

舊摘要：
{old_summary}

最近對話：
{history}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    summary = response.text.strip()
    memory.save_summary(summary)


def chat_answer(question, summary, history):
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=f"""
你是友善的 AI 助理。

請自然聊天，不要查詢作品集文件。
可以使用長期摘要與最近對話保持上下文。

長期摘要：
{summary}

最近對話：
{history}

使用者：
{question}
"""
    )

    return response.text


def share_answer(question, summary, history):
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=f"""
你是友善且支持型的 AI 助理。

使用者正在分享近況，請自然回應。
要求：
1. 簡短鼓勵
2. 接住使用者話題
3. 最多追問一個問題
4. 不要查詢作品集文件

長期摘要：
{summary}

最近對話：
{history}

使用者分享：
{question}
"""
    )

    return response.text

def followup_answer(question, summary, history):
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=f"""
你是 AI 助理。

使用者的最新訊息是延續上一輪對話。
請根據長期摘要與最近對話，完成使用者要求。

如果上一輪內容和作品集或專案有關，可以延續該內容。
不要無中生有。

長期摘要：
{summary}

最近對話：
{history}

最新要求：
{question}
"""
    )

    return response.text

def rag_answer(question, summary, history, session_id):
    total_start = time.time()

    t0 = time.time()
    results, debug_data = multi_query_retrieve(
        question,
        top_k_per_query=12,
        final_top_k=8,
        debug=True
    )


    retrieval_time = time.time() - t0

    if not is_retrieval_good(results):
        return "目前文件中沒有提到。"

    t0 = time.time()
    relevant, reason = grade_retrieval(question, results)
    grader_time = time.time() - t0

    print("\n========== GRADER DEBUG ==========")
    print("Relevant:", relevant)
    print("Reason:", reason)
    print("========== END GRADER DEBUG ==========\n")

    if not relevant:
        return f"目前文件中沒有足夠資料回答這個問題。\n\nGrader reason: {reason}"

    t0 = time.time()
    context = build_context(results)
    context_build_time = time.time() - t0

    t0 = time.time()
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=f"""
你是作品集 RAG 助理。

請只根據 Context 回答問題。
長期摘要只用來理解使用者背景，不可當作專案事實來源。
專案細節必須以 Context 為準。

長期摘要：
{summary}

最近對話：
{history}

Context：
{context}

Question：
{question}
"""
    )
    answer = response.text
    answer_time = time.time() - t0

    t0 = time.time()
    grounded, grounding_reason = check_grounding(question, answer, results)
    grounding_time = time.time() - t0

    total_time = time.time() - total_start

    print("\n========== FULL LATENCY ==========")
    print(f"Retrieval Pipeline: {retrieval_time:.2f}s")
    print(f"Retrieval Grader:   {grader_time:.2f}s")
    print(f"Context Build:      {context_build_time:.2f}s")
    print(f"Answer Generation:  {answer_time:.2f}s")
    print(f"Grounding Check:    {grounding_time:.2f}s")
    print(f"Total:              {total_time:.2f}s")
    print("==================================\n")

    if not grounded:
        return "目前檢索到的文件不足以支持可靠回答，為避免產生不準確內容，我不進一步回答。"

    log_record = {
        "session_id": session_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "question": question,
        "queries": debug_data["queries"],
        "retrieved_chunks": [
            {
                "source": r["source"],
                "chunk_id": r["chunk_id"],
                "score": r["score"],
                "retriever": r.get("retriever", "")
            }
            for r in results
        ],
        "retrieval_latency": debug_data["latency"],
        "grader": {
            "relevant": relevant,
            "reason": reason
        },
        "grounding": {
            "grounded": grounded,
            "reason": grounding_reason
        },
        "answer": answer
    }

    save_rag_log(log_record)


    return answer



def portfolio_agent(question, memory):
    route = route_question(question, memory)

    summary = memory.get_summary()
    history = memory.get_history_text()

    if route == "CHAT":
        answer = chat_answer(question, summary, history)

    elif route == "SHARE":
        answer = share_answer(question, summary, history)

    elif route == "FOLLOWUP":
        answer = followup_answer(question, summary, history)

    else:
        answer = rag_answer(
            question,
            summary,
            history,
            memory.session_id
        )

    memory.add_user_message(question)
    memory.add_ai_message(answer)

    if len(memory.get_messages()) >= 2:
        summarize_memory(memory)

    return answer
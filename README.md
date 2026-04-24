# AI Portfolio Agent

一個以個人作品集知識庫為核心的 Agentic RAG chatbot 專案，使用 `Gemini`、`FAISS`、`BM25`、`SQLite` 與 `Streamlit` 建構。  
此專案的目標是讓使用者可以用自然語言詢問履歷、專案經驗、技術能力與作品細節，並透過多階段檢索與記憶機制提供更穩定的回答。

## Project Overview

這個專案結合了幾個實作重點：

- `Gemini Embedding` 產生文件向量
- `FAISS` 做向量相似度檢索
- `BM25` 做關鍵字檢索
- `Hybrid Retrieval + RRF` 融合向量與文字檢索結果
- `Query Rewrite` 將使用者問題擴寫成多組查詢
- `LLM Rerank` 對候選 chunk 重新排序
- `Retrieval Grader` 檢查取回內容是否足夠相關
- `Grounding Check` 檢查回答是否有根據 context
- `SQLite Session Memory` 保存多輪對話與摘要
- `Streamlit` 提供聊天介面與管理儀表板

## System Architecture

```text
User Question
   -> Route Question
      -> CHAT / SHARE / FOLLOWUP / RAG_QUERY

RAG_QUERY
   -> Query Rewrite
   -> FAISS Retrieval
   -> BM25 Retrieval
   -> Reciprocal Rank Fusion
   -> LLM Rerank
   -> Source Diversity Filter
   -> Retrieval Grader
   -> Answer Generation
   -> Grounding Check
   -> Log to JSONL

Conversation Layer
   -> SQLite message history
   -> SQLite summary memory
```

## Tech Stack

- Python
- Google Gemini API
- FAISS
- NumPy
- Rank-BM25
- Jieba
- SQLite
- Streamlit
- Pandas
- python-dotenv

## Folder Structure

```text
ai portfolio agent/
├─ data/
│  ├─ *.md
│  ├─ *.txt
│  └─ log/
│     └─ rag_logs.jsonl
├─ app.py
├─ admin_dashboard.py
├─ agent.py
├─ ask.py
├─ embed.py
├─ rag_utils.py
├─ sqlite_memory.py
├─ sqlite_rag_store.py
├─ faiss.index
├─ faiss_ids.npy
├─ rag_store.db
├─ chat_memory.db
└─ README.md
```

## Core Files

- `app.py`  
  Streamlit 聊天主介面，負責 session、UI 與使用者互動。

- `agent.py`  
  專案核心代理邏輯，包含 query rewrite、hybrid retrieval、rerank、grader、grounding check、route 與最終回答生成。

- `ask.py`  
  建立 RAG 索引的腳本，會讀取 `data/` 內的文件、切 chunk、做 embedding、寫入 SQLite 與 FAISS。

- `embed.py`  
  呼叫 Gemini embedding model 產生向量。

- `rag_utils.py`  
  文件讀取、Markdown heading-aware chunking、向量正規化。

- `sqlite_rag_store.py`  
  儲存文件與 chunk 的 SQLite store。

- `sqlite_memory.py`  
  儲存多輪對話與摘要記憶。

- `admin_dashboard.py`  
  管理與觀測用 Streamlit dashboard，可查看 RAG log、session、latency 與來源命中情況。

## Build Flow

這個專案的建構流程分成 4 個步驟：

### 1. 準備知識庫文件

將作品集、專案說明、技能介紹等資料放入 `data/` 目錄。

目前 `load_documents()` 只會讀取：

- `.md`
- `.txt`

建議每個專案整理成一份 Markdown 文件，內容可以包含：

- 專案背景
- 使用技術
- 負責內容
- 模型或演算法
- 結果與成效
- Demo 或商業價值

### 2. 建立 RAG 索引

執行以下指令：

```bash
python ask.py
```

這一步會完成：

1. 讀取 `data/` 中的 `.md` / `.txt`
2. 依 Markdown heading 與字數切 chunk
3. 對每個 chunk 呼叫 `gemini-embedding-001`
4. 把 chunk 寫入 `rag_store.db`
5. 把向量寫入 `faiss.index`
6. 產生 `faiss_ids.npy` 作為 FAISS 與 SQLite chunk ID 的對應表

成功後會得到這些檔案：

- `rag_store.db`
- `faiss.index`
- `faiss_ids.npy`

### 3. 啟動聊天系統

執行：

```bash
streamlit run app.py
```

聊天介面會：

- 建立新的 session id
- 使用 `SQLiteSessionMemory` 保存最近多輪對話
- 根據問題內容自動 route 到不同模式：
  - `RAG_QUERY`
  - `CHAT`
  - `SHARE`
  - `FOLLOWUP`

若判定為 `RAG_QUERY`，系統會進入完整的 Agentic RAG pipeline。

### 4. 查看管理儀表板

執行：

```bash
streamlit run admin_dashboard.py
```

你可以查看：

- RAG 呼叫次數
- session 數量
- grounding rate
- retrieval relevant rate
- latency 趨勢
- 最常命中的來源文件
- 每次 RAG call 的 query、chunks、grader 與 answer
- 指定 session 的完整對話紀錄

## Agentic RAG Pipeline

當使用者提出需要查詢作品集知識庫的問題時，流程如下：

1. `route_question()` 判斷是否要走 RAG。
2. `rewrite_queries()` 把原始問題改寫成多組查詢。
3. `retrieve()` 使用 FAISS 找向量相近的 chunks。
4. `bm25_retrieve()` 使用 BM25 找文字相近的 chunks。
5. `hybrid_retrieve()` 用 Reciprocal Rank Fusion 融合結果。
6. `rerank_results()` 用 LLM 對候選內容重新排序。
7. `apply_adaptive_source_diversity()` 控制單一來源文件不要過度壟斷。
8. `grade_retrieval()` 檢查目前取回內容是否足以回答問題。
9. `generate_content()` 根據 context 生成最終答案。
10. `check_grounding()` 檢查回答是否有根據檢索內容。
11. `save_rag_log()` 將查詢與結果寫入 `data/log/rag_logs.jsonl`。

## Memory Design

此專案不是只有單次問答，而是加入了 session memory：

- `messages` table  
  儲存使用者與 assistant 的對話內容。

- `summaries` table  
  儲存對話摘要，讓長對話仍能保留上下文。

這讓 agent 可以支援：

- 追問
- 延續上下文
- 分享式回答
- 聊天式互動

## Example Usage

你可以用這類問題測試：

- 請介紹你的 AI 專案經驗
- 你做過哪些 computer vision 專案？
- YOLO 相關專案中你負責哪些部分？
- 你的肺結節偵測專案用了哪些方法？
- 你在 anomaly detection 專案中的技術亮點是什麼？

## Current Limitations

- `data/` 的文件讀取目前僅支援 `.md` 與 `.txt`
- `resume.pdf` 目前不會被 `load_documents()` 自動納入索引
- `requirements.txt` 尚未整理
- 部分 prompt 與 UI 文案仍可再做編碼與語言一致性調整
- 索引建立流程目前是全量重建，不是增量更新

## Future Improvements

- 支援 PDF / DOCX 文件解析
- 加入 incremental indexing
- 將 prompt 抽離成獨立模板
- 增加 evaluation dataset 與自動化測試
- 改善 dashboard 的錯誤分析與檢索品質觀測

## Demo Flow

如果要完整展示這個專案，推薦用以下順序：

1. 在 `data/` 放入作品集 Markdown 文件
2. 執行 `python ask.py` 建立索引
3. 執行 `streamlit run app.py` 啟動聊天介面
4. 問作品集相關問題並測試追問能力
5. 執行 `streamlit run admin_dashboard.py` 展示後台觀測能力

## Notes

這個專案特別適合作為以下主題的作品展示：

- RAG chatbot
- Agentic RAG
- AI portfolio assistant
- LLM application engineering
- Retrieval quality control
- Conversational memory system




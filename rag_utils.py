import os
import re
import numpy as np
import faiss


def load_documents(data_dir="data"):
    docs = []

    for filename in os.listdir(data_dir):
        if filename.endswith((".txt", ".md")):
            path = os.path.join(data_dir, filename)

            with open(path, "r", encoding="utf-8") as f:
                text = f.read()

            docs.append({
                "source": filename,
                "text": text
            })

    return docs


def chunk_text(text, chunk_size=900, overlap=150):
    return chunk_markdown_by_headings(
        text,
        max_chars=chunk_size,
        overlap=overlap
    )

def chunk_markdown_by_headings(text, max_chars=900, overlap=150):
    """
    Markdown heading-aware chunking.
    會依照 #, ##, ### 標題切段，並保留 heading context。
    """

    text = text.replace("\r\n", "\n")

    lines = text.split("\n")

    sections = []
    current_heading = []
    current_content = []

    for line in lines:
        stripped = line.strip()

        if re.match(r"^#{1,6}\s+", stripped):
            if current_content:
                sections.append({
                    "heading": "\n".join(current_heading),
                    "content": "\n".join(current_content).strip()
                })
                current_content = []

            level = stripped.count("#", 0, stripped.find(" "))
            heading_text = stripped

            current_heading = current_heading[:level - 1]
            current_heading.append(heading_text)

        else:
            current_content.append(line)

    if current_content:
        sections.append({
            "heading": "\n".join(current_heading),
            "content": "\n".join(current_content).strip()
        })

    chunks = []

    for section in sections:
        heading = section["heading"].strip()
        content = section["content"].strip()

        if not content:
            continue

        full_text = f"{heading}\n\n{content}".strip()

        if len(full_text) <= max_chars:
            chunks.append(full_text)
        else:
            start = 0
            while start < len(content):
                part = content[start:start + max_chars]

                chunk = f"{heading}\n\n{part}".strip()

                if chunk:
                    chunks.append(chunk)

                start += max_chars - overlap

    return chunks


def normalize_vectors(vectors):
    vectors = vectors.astype("float32")
    faiss.normalize_L2(vectors)
    return vectors
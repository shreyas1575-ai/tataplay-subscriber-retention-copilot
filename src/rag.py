"""Retrieval-augmented policy assistant (Part D task 4), shared with copilot.py.

Embeddings: Chroma's built-in ONNXMiniLM_L6_V2 (the all-MiniLM-L6-v2 model run without PyTorch), as the brief
allows. Similarity is reported as 1 - cosine distance."""
import glob
import os
import re

import chromadb
from chromadb.utils import embedding_functions

from common import POLICIES
import llm_client as lc

FALLBACK = "I don't have enough information to answer that."
GROUNDED_SYSTEM = ("POLICY ASSISTANT. Answer the question using only the context below. "
                   "If the context does not contain the answer, say that you do not have enough information.")
UNGROUNDED_SYSTEM = "POLICY ASSISTANT. Answer the question."
_client = chromadb.Client()                                   # in-memory
_ef = embedding_functions.ONNXMiniLM_L6_V2()
_DEFAULT = {}


def chunk_text(text, size=400, overlap=60):
    """Fixed-size character chunks starting every size-overlap characters, while start + overlap < len(text)."""
    step, chunks, start = size - overlap, [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += step
    return chunks


def load_policies():
    """{file name: text} for the five policy files."""
    return {os.path.basename(p): open(p).read() for p in sorted(glob.glob(os.path.join(POLICIES, "*.txt")))}


def build_collection(size=400, overlap=60, name=None):
    """Chunk every policy file and store the chunks in a cosine-distance Chroma collection."""
    name = name or f"policies_{size}_{overlap}"
    try:
        _client.delete_collection(name)
    except Exception:
        pass
    col = _client.create_collection(name=name, embedding_function=_ef, configuration={"hnsw": {"space": "cosine"}})
    ids, docs, metas = [], [], []
    for src, text in load_policies().items():
        for i, ch in enumerate(chunk_text(text, size, overlap)):
            ids.append(f"{src}::{i}"); docs.append(ch); metas.append({"source": src, "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col


def default_collection():
    """The 400/60 collection, built once per process."""
    if "col" not in _DEFAULT:
        _DEFAULT["col"] = build_collection(400, 60)
    return _DEFAULT["col"]


def retrieve(query, k=3, collection=None):
    """Top-k chunks for a query as a list of {source, chunk, similarity, text}."""
    col = collection or default_collection()
    r = col.query(query_texts=[query], n_results=k)
    return [{"source": md["source"], "chunk": md["chunk"], "similarity": 1 - d, "text": doc}
            for md, d, doc in zip(r["metadatas"][0], r["distances"][0], r["documents"][0])]


def format_context(hits):
    """Chunks each preceded by [<file name>] on its own line, separated by blank lines."""
    return "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)


def answer(question, threshold, collection=None, grounded=True):
    """Grounded answer: below-threshold questions get FALLBACK without a model call. Returns (answer, sources, hits)."""
    hits = retrieve(question, 3, collection)
    if not grounded:
        msgs = [{"role": "system", "content": UNGROUNDED_SYSTEM}, {"role": "user", "content": question}]
        return lc.call_llm(msgs), [], hits
    if hits[0]["similarity"] < threshold:
        return FALLBACK, [], hits
    user = f"CONTEXT:\n{format_context(hits)}\nQUESTION:\n{question}"
    msgs = [{"role": "system", "content": GROUNDED_SYSTEM}, {"role": "user", "content": user}]
    return lc.call_llm(msgs), [h["source"] for h in hits], hits


def contains_fact(text, fact):
    """True if the expected fact appears in text once whitespace (stray line breaks) is normalised."""
    return fact in re.sub(r"\s+", " ", text)

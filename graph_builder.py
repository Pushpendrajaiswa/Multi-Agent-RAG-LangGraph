# ---------------- IMPORTS ----------------
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers.ensemble import EnsembleRetriever

from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig

from langgraph.graph import StateGraph

from typing import TypedDict, cast
import logging
from dotenv import load_dotenv

from utils.utils import config
from subgraph.graph_states import ResearcherState, QueryState
from utils.prompt import GENERATE_QUERIES_SYSTEM_PROMPT

# ---------------- SETUP ----------------
load_dotenv()
logger = logging.getLogger(__name__)

VECTORSTORE_COLLECTION = config["retriever"]["collection_name"]
VECTORSTORE_DIRECTORY = config["retriever"]["directory"]
TOP_K = config["retriever"]["top_k"]
ENSEMBLE_WEIGHTS = config["retriever"]["ensemble_weights"]

# ---------------- VECTOR STORE ----------------
def setup_vectorstore():
    embeddings = OpenAIEmbeddings()
    return Chroma(
        collection_name=VECTORSTORE_COLLECTION,
        embedding_function=embeddings,
        persist_directory=VECTORSTORE_DIRECTORY,
    )

def load_documents(vectorstore):
    data = vectorstore.get(include=["documents", "metadatas"])
    docs = []
    for content, meta in zip(data["documents"], data["metadatas"]):
        docs.append(Document(page_content=content, metadata=meta or {}))
    return docs

def build_retriever(docs, vectorstore):
    bm25 = BM25Retriever.from_documents(docs, k=TOP_K)
    sim = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    mmr = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": TOP_K})

    ensemble = EnsembleRetriever(
        retrievers=[sim, mmr, bm25],
        weights=ENSEMBLE_WEIGHTS,
    )

    return ensemble

# Initialize
vectorstore = setup_vectorstore()
documents = load_documents(vectorstore)
retriever = build_retriever(documents, vectorstore)

# ---------------- AGENTS ----------------
async def generate_queries(state: ResearcherState, *, config: RunnableConfig):
    class Response(TypedDict):
        queries: list[str]

    model = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant. Answer only based on retrieved documents. Be concise and accurate."
        },
        {"role": "user", "content": state.question},
    ]

    response = await model.ainvoke(messages)

    # simple parsing (split by lines)
    queries = response.content.split("\n")

    # clean empty lines
    queries = [q.strip() for q in queries if q.strip()]

    # add original question
    queries.append(state.question)

    return {"queries": queries}


async def retrieve_docs(state: ResearcherState, *, config: RunnableConfig):
    all_docs = []

    # Sequential retrieval (no Send, no parallel)
    for query in state.queries:
        docs = retriever.invoke(query)
        all_docs.extend(docs)

    return {"documents": all_docs}


# ---------------- GRAPH ----------------
builder = StateGraph(ResearcherState)

builder.add_node("generate_queries", generate_queries)
builder.add_node("retrieve_docs", retrieve_docs)

# Entry point
builder.set_entry_point("generate_queries")

# Sequential flow
builder.add_edge("generate_queries", "retrieve_docs")

# Finish
builder.set_finish_point("retrieve_docs")

researcher_graph = builder.compile()
from docling.document_converter import DocumentConverter
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain.retrievers.ensemble import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

import logging
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# ---------------- LOGGING ----------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------- CONFIG ----------------
FILE_PATH = "/data2/2_Suvrajit_Mullick/Pushpendra_Jaiswal/MultiAgenticRAG-main/MultiAgenticRAG-main/retriever/google-2024-environmental-report.pdf"
PERSIST_DIR = "vector_db"
COLLECTION_NAME = "google_sustainability"

# ---------------- STEP 1: DOCUMENT PROCESSING ----------------
def process_document(file_path):
    logger.info("Processing document...")

    converter = DocumentConverter()
    markdown = converter.convert(file_path).document.export_to_markdown()

    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=["#", "##", "###"]
    )

    docs = splitter.split_text(markdown)

    logger.info(f"Total chunks created: {len(docs)}")
    return docs


# ---------------- STEP 2: BUILD VECTOR DB ----------------
def build_vectorstore(docs):
    logger.info("Creating embeddings + storing in ChromaDB...")

    embeddings = OpenAIEmbeddings()

    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
        collection_name=COLLECTION_NAME
    )

    logger.info("Vector DB created successfully.")
    return vectorstore


# ---------------- STEP 3: BUILD RETRIEVER ----------------
def build_retriever(vectorstore, docs):
    logger.info("Building retrievers...")

    bm25 = BM25Retriever.from_documents(docs, k=2)

    vector_sim = vectorstore.as_retriever(search_kwargs={"k": 2})
    vector_mmr = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 2})

    retriever = EnsembleRetriever(
        retrievers=[vector_sim, vector_mmr, bm25],
        weights=[0.3, 0.3, 0.4]
    )

    logger.info("Retriever ready.")
    return retriever


# ---------------- STEP 4: DEBUG RETRIEVAL ----------------
def debug_retrieval(retriever, query):
    print("\n🔍 Query:", query)

    docs = retriever.invoke(query)

    print("\n📄 Top Retrieved Documents:\n")

    for i, doc in enumerate(docs):
        print(f"--- Document {i+1} ---")
        print(doc.page_content[:200], "\n")

    return docs


# ---------------- STEP 5: VISUALIZE EMBEDDINGS ----------------
def visualize_embeddings(vectorstore):
    logger.info("Visualizing embeddings...")

    data = vectorstore.get(include=["embeddings"])

    embeddings = data["embeddings"][:100]

    pca = PCA(n_components=2)
    reduced = pca.fit_transform(embeddings)

    plt.figure(figsize=(6,6))
    plt.scatter(reduced[:, 0], reduced[:, 1])
    plt.title("Embedding Visualization (PCA)")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.show()


# ---------------- MAIN ----------------
if __name__ == "__main__":
    docs = process_document(FILE_PATH)

    vectorstore = build_vectorstore(docs)

    retriever = build_retriever(vectorstore, docs)

    # 🔥 TEST QUERY
    debug_retrieval(retriever, "What is Google sustainability strategy?")

    # 🔥 VISUALIZE
    visualize_embeddings(vectorstore)
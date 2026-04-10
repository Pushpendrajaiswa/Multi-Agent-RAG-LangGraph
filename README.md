# 🔥 Multi-Agent RAG System using LangGraph

A **Multi-Agent Retrieval-Augmented Generation (RAG)** system built using **LangGraph + LangChain**, designed to answer questions from large documents using **hybrid retrieval, multi-query generation, and structured agent workflows**.

---

## 🚀 Features

* 🧠 **Multi-Agent Architecture (LangGraph)**
* 🔍 **Hybrid Retrieval System**

  * BM25 (keyword-based)
  * Vector similarity search
  * MMR (Maximal Marginal Relevance)
* 🔁 **Multi-Query Generation using LLM**
* 📄 **Document Chunking (Header-based splitting)**
* ⚡ **Fast Retrieval with ChromaDB**
* 🧩 **Context-Grounded Responses (No Hallucination)**
* 🔄 **Document Deduplication using UUID**
* 🏗️ **Modular and Scalable Design**

---

## 🧠 System Architecture

```
User Query
    ↓
Main Agent (LangGraph)
    ↓
Researcher Subgraph
    ↓
Multi-Query Generation (LLM)
    ↓
Hybrid Retrieval (BM25 + Vector + MMR)
    ↓
Context Filtering
    ↓
LLM (GPT-4o-mini)
    ↓
Final Answer
```

---

## 📂 Project Structure

```
MultiAgentic-RAG/
│
├── app.py
├── config.yaml
├── requirements.txt
├── README.md
│
├── main_graph/
│   ├── graph_builder.py
│   └── graph_states.py
│
├── subgraph/
│   ├── graph_builder.py
│   └── graph_states.py
│
├── retriever/
│   └── retriever.py
│
├── utils/
│   ├── utils.py
│   └── prompt.py
│
├── vector_db/
└── data/
```

---

## ⚙️ Installation

```bash
git clone https://github.com/your-username/Multi-Agent-RAG-LangGraph.git
cd Multi-Agent-RAG-LangGraph

pip install -r requirements.txt
```

---

## 📥 Step 1: Build Vector Database

```bash
python -m retriever.retriever
```

This will:

* Convert PDF → Markdown
* Split into chunks
* Generate embeddings
* Store in ChromaDB

---

## ▶️ Step 2: Run the Application

```bash
python app.py
```

---

## 💡 Example Query

```
What is Google’s sustainability strategy?
```

---

## ⚙️ Configuration

Modify `config.yaml`:

* Model selection (GPT-4o / GPT-4o-mini)
* Retrieval parameters (`top_k`, weights)
* Vector DB settings

---

## 🛠️ Tech Stack

* **LangGraph**
* **LangChain**
* **OpenAI GPT-4o-mini**
* **ChromaDB**
* **Cohere Reranker**
* **BM25 Retriever**
* **Python (Async)**

---

## 🔥 Key Highlights

* Uses **Ensemble Retrieval** → improves accuracy
* Multi-query approach → better coverage
* Strict grounding → reduces hallucination
* Modular design → easy to extend

---

## 🚧 Future Improvements

* Add **Router Agent (query classification)**
* Add **Evaluator Agent (answer verification)**
* Add **Hallucination Detection**
* Convert to **FastAPI + Web UI**
* Add **Streaming Responses**

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first.

---

## 📜 License

This project is open-source and available under the MIT License.

---

## 👨‍💻 Author

**Pushpendra Jaiswal**

* AI/ML Engineer | Computer Vision | NLP
* Focus: Multi-Agent Systems, RAG, LLM Applications

---

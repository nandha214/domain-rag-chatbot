# 📄 Domain-Specific RAG Chatbot

## 📌 Project Overview
This project is a Domain-Specific Retrieval-Augmented Generation (RAG) Chatbot. It allows users to upload PDF documents (such as university notes or syllabi) and ask questions in natural language. The chatbot retrieves the most relevant text chunks from the document and generates highly accurate, grounded answers using Google's Gemini LLM.

## 🚀 Features
- **PDF Upload & Processing:** Extracts text and metadata (page numbers) from any PDF document.
- **Intelligent Chunking:** Uses `RecursiveCharacterTextSplitter` to break text into readable contexts.
- **Local Embeddings:** Utilizes HuggingFace `all-MiniLM-L6-v2` for fast, offline, and free embeddings.
- **Vector Database:** Uses FAISS (Facebook AI Similarity Search) to store and instantly retrieve relevant chunks.
- **Strict AI Guardrails:** The LLM is strictly prompted to answer *only* from the document and refuse unknown queries.
- **Source Citations:** Displays the exact document page number used to generate the answer.

## 🛠️ Technology Stack
- **Language:** Python
- **UI Framework:** Streamlit
- **LLM:** Google Gemini (`gemini-3-flash-preview`)
- **RAG Framework:** LangChain & LangChain Classic
- **Embeddings:** Sentence Transformers (HuggingFace)
- **Vector Store:** FAISS

## ⚙️ Installation & Setup
1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Create a `.env` file and add your `GOOGLE_API_KEY`
4. Run the app: `streamlit run app.py`
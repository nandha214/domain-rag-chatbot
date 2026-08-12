import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# Replaced HuggingFace with Google's Cloud Embeddings to stop the lag
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Load API Key from .env
load_dotenv()

# Automatically handle variable names for Gemini
if "GOOGLE_API_KEY" in os.environ and "GEMINI_API_KEY" not in os.environ:
    os.environ["GEMINI_API_KEY"] = os.environ["GOOGLE_API_KEY"]

st.set_page_config(page_title="Domain-Specific RAG Chatbot", layout="wide")
st.title("📄 PDF Question Answering Chatbot (RAG)")

# Sidebar for PDF Upload
st.sidebar.header("Upload Document")
uploaded_file = st.sidebar.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file is not None:
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name

    st.sidebar.success("PDF Uploaded Successfully!")

    # Process PDF button
    if st.sidebar.button("Process Document"):
        with st.spinner("Processing PDF and creating vector index..."):
            # 1. Load PDF and preserve page metadata
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()

            # 2. Split text into chunks
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
            chunks = text_splitter.split_documents(docs)

            # 3. Create embeddings using Google's Cloud servers instead of your local CPU
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            vectorstore = FAISS.from_documents(chunks, embeddings)
            # Store retriever in session state
            st.session_state.retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
            st.session_state.processed = True
            st.sidebar.success("Document Indexing Complete!")

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Question Input
if user_query := st.chat_input("Ask a question about the uploaded document..."):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    if not st.session_state.get("processed"):
        st.warning("Please upload and process a PDF document first!")
    else:
        with st.chat_message("assistant"):
            with st.spinner("Searching document..."):
                # Strict Guardrail Prompt
                system_prompt = (
                    "You are a document question-answering assistant.\n"
                    "Answer strictly using ONLY the supplied context below.\n"
                    "If the answer is not available in the context, respond with:\n"
                    "'I could not find this information in the uploaded documents.'\n"
                    "Do not invent facts or use outside knowledge.\n\n"
                    "Context:\n{context}"
                )
                
                prompt = ChatPromptTemplate.from_messages([
                    ("system", system_prompt),
                    ("human", "{input}")
                ])

                # Connect Gemini LLM and RAG Chain
                llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0)
                question_answer_chain = create_stuff_documents_chain(llm, prompt)
                rag_chain = create_retrieval_chain(st.session_state.retriever, question_answer_chain)

                # Get response
                response = rag_chain.invoke({"input": user_query})
                answer = response["answer"]
                
                # Format sources
                sources = response.get("context", [])
                source_text = ""
                if sources and "could not find" not in answer:
                    source_pages = set([str(doc.metadata.get("page", 0) + 1) for doc in sources])
                    source_text = f"\n\n**Source:** Page(s) {', '.join(source_pages)}"

                full_response = answer + source_text
                st.markdown(full_response)
                
                st.session_state.messages.append({"role": "assistant", "content": full_response})
from pathlib import Path
import tempfile
from uuid import uuid4

import chromadb
import streamlit as st
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter, TokenTextSplitter


PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are CourseMateAI, a helpful course study assistant. Answer the user's "
            "question using only the provided context. Keep your answer clear and concise, "
            "and if the answer is not in the context, say you don't know.\n\nContext:\n{context}",
        ),
        ("human", "{question}"),
    ]
)

GROQ_MODELS = [
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]


def load_and_split_file(uploaded_file) -> tuple[list[Document], str, str]:
    """Select loader and text splitter based on the uploaded file extension."""
    suffix = Path(uploaded_file.name).suffix.lower()

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = Path(tmp.name)

    try:
        if suffix == ".pdf":
            loader_name = "PyPDFLoader"
            splitter_name = "RecursiveCharacterTextSplitter"
            docs = PyPDFLoader(str(tmp_path)).load()
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=100,
            )
        elif suffix == ".txt":
            loader_name = "TextLoader"
            splitter_name = "TokenTextSplitter"
            docs = TextLoader(str(tmp_path), encoding="utf-8", autodetect_encoding=True).load()
            splitter = TokenTextSplitter(
                chunk_size=300,
                chunk_overlap=40,
            )
        else:
            raise ValueError(f"Unsupported file type: {suffix}")

        for doc in docs:
            doc.metadata["source"] = uploaded_file.name

        chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]
        return chunks, loader_name, splitter_name
    finally:
        tmp_path.unlink(missing_ok=True)


def build_vector_store(chunks: list[Document], google_api_key: str) -> Chroma:
    """Embed chunks using the user's Gemini API key into an isolated in-memory Chroma store."""
    embedding_model = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        api_key=google_api_key.strip(),
    )
    client = chromadb.EphemeralClient()
    return Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        client=client,
        collection_name=f"coursemate_{uuid4().hex[:8]}",
    )


def format_context(docs: list[Document]) -> str:
    parts = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        header = f"[{source}, p. {page + 1}]" if isinstance(page, int) else f"[{source}]"
        parts.append(f"{header}\n{doc.page_content}")
    return "\n\n".join(parts)


def main() -> None:
    st.set_page_config(page_title="CourseMateAI RAG", page_icon="📚", layout="wide")
    st.title("CourseMateAI — Document Q&A")
    st.caption("Upload PDF or TXT study materials and ask questions using your own API keys.")

    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "file_summary" not in st.session_state:
        st.session_state.file_summary = []
    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.header("1. API Keys")
        google_api_key = st.text_input(
            "Google Gemini API Key (Embeddings)",
            type="password",
            placeholder="AIza...",
        )
        groq_api_key = st.text_input(
            "Groq API Key (Chat Model)",
            type="password",
            placeholder="gsk_...",
        )
        groq_model = st.selectbox("Groq Chat Model", options=GROQ_MODELS, index=0)

        st.divider()
        st.header("2. Upload Documents")
        uploaded_files = st.file_uploader(
            "Choose PDF or TXT files",
            type=["pdf", "txt"],
            accept_multiple_files=True,
        )

        process_clicked = st.button("Process & Index Files", type="primary", use_container_width=True)

        if process_clicked:
            if not google_api_key.strip():
                st.error("Please enter your Google Gemini API key for embeddings.")
            elif not uploaded_files:
                st.error("Please upload at least one PDF or TXT file.")
            else:
                all_chunks: list[Document] = []
                summary_rows = []
                try:
                    with st.spinner("Loading, splitting, and embedding documents..."):
                        for file in uploaded_files:
                            chunks, loader_name, splitter_name = load_and_split_file(file)
                            all_chunks.extend(chunks)
                            summary_rows.append(
                                {
                                    "File": file.name,
                                    "Loader": loader_name,
                                    "Splitter": splitter_name,
                                    "Chunks": len(chunks),
                                }
                            )

                        if not all_chunks:
                            st.warning("No extractable text was found in the uploaded files.")
                        else:
                            st.session_state.vector_store = build_vector_store(all_chunks, google_api_key)
                            st.session_state.file_summary = summary_rows
                            st.session_state.messages = []
                            st.success(f"Indexed {len(all_chunks)} chunks from {len(uploaded_files)} file(s).")
                except Exception as exc:
                    st.error(f"Failed to index documents: {exc}")

        if st.session_state.file_summary:
            st.divider()
            st.subheader("Active Pipeline")
            st.dataframe(st.session_state.file_summary, hide_index=True, use_container_width=True)

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Retrieved Context"):
                    for idx, src in enumerate(msg["sources"], start=1):
                        st.markdown(f"**Chunk {idx}** — `{src['label']}`")
                        st.text(src["content"])

    question = st.chat_input("Ask a question about your uploaded files...")
    if question:
        if st.session_state.vector_store is None:
            st.warning("Upload and process at least one PDF or TXT file in the sidebar first.")
            st.stop()
        if not groq_api_key.strip():
            st.warning("Please enter your Groq API key in the sidebar to ask questions.")
            st.stop()

        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching documents and generating answer..."):
                    retriever = st.session_state.vector_store.as_retriever(
                        search_type="mmr",
                        search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5},
                    )
                    docs = retriever.invoke(question)
                    context = format_context(docs)
                    final_prompt = PROMPT_TEMPLATE.invoke({"context": context, "question": question})
                    model = ChatGroq(model=groq_model, api_key=groq_api_key.strip())
                    result = model.invoke(final_prompt)
                    answer = result.content

                st.markdown(answer)
                sources = []
                for doc in docs:
                    source = doc.metadata.get("source", "unknown")
                    page = doc.metadata.get("page")
                    label = f"{source}, p. {page + 1}" if isinstance(page, int) else source
                    sources.append({"label": label, "content": doc.page_content})

                if sources:
                    with st.expander("Retrieved Context"):
                        for idx, src in enumerate(sources, start=1):
                            st.markdown(f"**Chunk {idx}** — `{src['label']}`")
                            st.text(src["content"])

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            except Exception as exc:
                st.error(f"Error generating answer: {exc}")


if __name__ == "__main__":
    main()

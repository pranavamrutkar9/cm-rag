# from langchain_community.vectorstores import Chroma
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from langchain_core.documents import Document

load_dotenv()

docs = [
    Document(
        page_content="Python is a popular programming language used for machine learning.",
        metadata={"source": "doc1"},
    ),
    Document(
        page_content="Chroma is an open-source vector database for storing embeddings.",
        metadata={"source": "doc2"},
    ),
    Document(
        page_content="RAG combines document retrieval with an LLM to answer questions accurately.",
        metadata={"source": "doc3"},
    ),
]

embedding_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# vector_store = Chroma.from_documents(
#     documents=docs,
#     embedding=embedding_model,
#     collection_name="docs",
#     persist_directory="./chrome-db",
#     ids=["doc1", "doc2", "doc3"],
# )

vector_store = Chroma(
    collection_name="docs",
    embedding_function=embedding_model,
    persist_directory="./chrome-db",  # Where to save data locally, remove if not necessary
)
vector_store.add_documents(docs, ids=["doc1", "doc2", "doc3"])

result = vector_store.similarity_search("What does chroma store",k=2)

for r in result: 
    print(r)

retriever = vector_store.as_retriever()

docs = retriever.invoke("What does chroma store")

for d in docs:
    print(d.page_content)
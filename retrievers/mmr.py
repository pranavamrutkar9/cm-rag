from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from langchain_core.documents import Document

load_dotenv()

docs = [
    Document(
        page_content="Mars is known as the Red Planet because iron oxide dust covers its surface.",
        metadata={"source": "doc1", "topic": "appearance"},
    ),
    Document(
        page_content="People call Mars the Red Planet due to rusty iron oxide on its surface.",
        metadata={"source": "doc2", "topic": "appearance_duplicate"},
    ),
    Document(
        page_content="The reddish color of Mars comes from iron oxide dust across the planet.",
        metadata={"source": "doc3", "topic": "appearance_duplicate"},
    ),
    Document(
        page_content="NASA's Perseverance rover explores Jezero Crater on Mars to search for signs of ancient life.",
        metadata={"source": "doc4", "topic": "rovers"},
    ),
    Document(
        page_content="Olympus Mons on Mars is the tallest volcano in the solar system, nearly three times Mount Everest's height.",
        metadata={"source": "doc5", "topic": "geography"},
    ),
]

embedding_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

vector_store = Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    persist_directory="./mmr-db",
)

similarity_retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k":3}
)

print("Similarity Serach Results: \n")
similarity_docs = similarity_retriever.invoke("Tell me about Mars")

for i in similarity_docs:
    print(i.page_content)

print()

mmr_retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k":3}
)

print("mmr Serach Results: \n")
mmr_docs = mmr_retriever.invoke("Tell me about Mars")

for i in mmr_docs:
    print(i.page_content)

print()
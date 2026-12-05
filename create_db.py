from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

# Load PDF
data = PyPDFLoader("document_loaders/notes.pdf")
docs = data.load()

# Create Chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 100
)
chunks = splitter.split_documents(docs)

# Create Embeddings
embedding_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# Create Vectors
vector_store = Chroma(
    collection_name="chunks",
    embedding_function=embedding_model,
    persist_directory="./chrome-db",  # Where to save data locally, remove if not necessary
)
vector_store.add_documents(chunks)
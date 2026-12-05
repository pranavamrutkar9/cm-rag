from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

data = PyPDFLoader("text_splitters/pillar.pdf")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=750,
    chunk_overlap = 50
)

docs = data.load()

chunks = splitter.split_documents(docs)

print(len(chunks))

# print(chunks[0])
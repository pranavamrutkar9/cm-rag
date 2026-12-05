from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import TokenTextSplitter

data = PyPDFLoader("text_splitters/pillar.pdf")

splitter = TokenTextSplitter(
    chunk_size=500,
    chunk_overlap = 100
)

docs = data.load()

chunks = splitter.split_documents(docs)

print(len(chunks))

# print(chunks[0])
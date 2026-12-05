from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

data = PyPDFLoader("document_loaders/notes.pdf")
docs = data.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 100
)

template = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are CourseMateAI, that summarizes the text. your task is to summarize the given data into topics bullet points.",
    ),
    ("human", "{data}")
])

chunks = splitter(docs)
# template = ChatPromptTemplate.from_messages([
#     (
#         "system",
#         "You are CourseMateAI, a helpful course study assistant. Answer the user's question using only the provided context. Keep your answer clear and concise, and if the answer is not in the context, say you don't know.\n\nContext:\n{context}",
#     ),
#     ("human", "{question}")
# ])

model = ChatGroq(model="openai/gpt-oss-20b")

prompt = template.format_messages(data = docs[0].page_content)

result = model.invoke(prompt)
print(result.content)
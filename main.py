from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

embedding_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

vector_store = Chroma(
    collection_name="chunks",
    persist_directory="chroma-db",
    embedding_function=embedding_model
)

retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":4,
        "fetch_k":10,
        "lambda_mult": 0.5
    }
)

model = ChatGroq(model="openai/gpt-oss-20b")

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are CourseMateAI, a helpful course study assistant. Answer the user's question using only the provided context. Keep your answer clear and concise, and if the answer is not in the context, say you don't know.\n\nContext:\n{context}",
    ),
    ("human", "{question}")
])

while True:
    query = input("You: ")

    if query == "0":
        break

    docs = retriever.invoke(query)

    context = "\n\n".join(doc.page_content for doc in docs)

    final_prompt = prompt.invoke({"context": context, "question": query})

    result = model.invoke(final_prompt)

    print(f"AI: {result.content}")
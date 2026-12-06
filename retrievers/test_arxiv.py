from langchain_arxiv import ArxivRetriever

retriever = ArxivRetriever(
    load_max_docs = 3,
    load_all_available_meta = True
)

docs = retriever.invoke("large language model")

print(docs[0])
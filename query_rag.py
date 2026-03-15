from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from api import openai_api

embeddings = OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key=openai_api)

vector_store = Chroma(
    collection_name="prompt-engineering",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)

prompt = ChatPromptTemplate.from_template(
    """You are a helpful assistant that can answer questions about the blog post on prompt engineering.
    Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say "I don't know".
    Question: {question}
    Context: {context}
    Answer:""")

llm = ChatOpenAI(model="gpt-4o-mini", openai_api_key=openai_api)

question = "What is prompt engineering?"

retrieved_docs = vector_store.similarity_search(question, k=3)
docs_content = "\n".join([doc.page_content for doc in retrieved_docs])

message = prompt.invoke({"question": question, "context": docs_content})

answer = llm.invoke(message)

print(answer.content)

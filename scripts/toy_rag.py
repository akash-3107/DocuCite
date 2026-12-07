from dotenv import load_dotenv
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

load_dotenv(override=True)

# ============================================================Load============================================================
docs = []
for pdf in Path("data/raw").glob("*.pdf"):
    docs.extend(PyPDFLoader(str(pdf)).load())  # one Document per page
print(f"Loaded {len(docs)} pages")

# ============================================================Chunk============================================================
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
chunks = splitter.split_documents(docs)
print(f"Split into {len(chunks)} chunks")

# ============================================================Embedding (Vector Store)=========================================
store = InMemoryVectorStore(OpenAIEmbeddings(model="text-embedding-3-small"))
store.add_documents(chunks)
retriever = store.as_retriever()

# ============================================================Prompt============================================================
prompt = ChatPromptTemplate.from_template(
    """Answer the question using ONLY the context below.
Cite sources like [filename, page]. If the context does not contain
the answer, reply exactly: "I don't know based on the provided documents."

Context:
{context}

Question: {question}"""
)


def format_docs(docs):
    return "\n\n".join(
        f"[{Path(d.metadata['source']).name}, p.{d.metadata['page'] + 1}]\n{d.page_content}"
        for d in docs
    )

# ============================================================Retrieval============================================================

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
rag_chain = (
    {"context": retriever | format_docs, "question": lambda x: x}
    | prompt | llm | StrOutputParser()
)

questions = [
    "What are the two components of the RAG model in the Lewis et al. paper?",
    "What is the capital of Australia's largest lake?",
]

for q in questions:
    print("\n" + "=" * 70)
    print("Q:", q)
    print("\n--- Plain LLM (no retrieval) ---")
    print(llm.invoke(q).content)
    print("\n--- RAG ---")
    print(rag_chain.invoke(q))

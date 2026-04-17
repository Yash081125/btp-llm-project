import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# Step 1: Load PDF
def load_documents():
    loader = PyPDFLoader("data/syllabus.pdf")  # change filename if needed
    documents = loader.load()
    return documents

# Step 2: Split into chunks
def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = text_splitter.split_documents(documents)
    return chunks

# Step 3: Create vector DB
def create_vectorstore(chunks):
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore

# Step 4: Ask question
def ask_question(vectorstore):
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

    while True:
        query = input("\nAsk a question (or type 'exit'): ")

        if query.lower() == "exit":
            break

        docs = vectorstore.similarity_search(query, k=3)

        context = "\n".join([doc.page_content for doc in docs])

        prompt = f"""
        Answer the question based only on the context below.
        If you don't know, say "I don't know".

        Context:
        {context}

        Question:
        {query}
        """

        response = llm.invoke(prompt)
        print("\nAnswer:", response.content)

# Run everything
if __name__ == "__main__":
    print("Loading documents...")
    docs = load_documents()

    print("Splitting...")
    chunks = split_documents(docs)

    print("Creating vector DB...")
    vectorstore = create_vectorstore(chunks)

    print("Ready! Ask questions.")
    ask_question(vectorstore)
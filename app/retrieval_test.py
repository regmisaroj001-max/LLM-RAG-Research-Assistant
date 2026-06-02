import chromadb

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


# ==========================================
# LOAD EMBEDDING MODEL
# ==========================================

model = SentenceTransformer('all-MiniLM-L6-v2')


# ==========================================
# EXTRACT TEXT FROM PDF
# ==========================================

def extract_text_from_pdf(pdf_path):

    reader = PdfReader(pdf_path)

    full_text = ""

    for page in reader.pages:

        text = page.extract_text()

        if text:
            full_text += text

    return full_text


# ==========================================
# CHUNK TEXT
# ==========================================

def chunk_text(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_text(text)

    return chunks


# ==========================================
# CREATE EMBEDDINGS
# ==========================================

def create_embeddings(chunks):

    embeddings = model.encode(chunks)

    return embeddings


# ==========================================
# CREATE VECTOR DATABASE
# ==========================================

def create_vector_store(chunks, embeddings):

    client = chromadb.Client()

    collection = client.create_collection(
        name="research_paper"
    )

    collection.add(
        documents=chunks,
        embeddings=embeddings.tolist(),
        ids=[f"id{i}" for i in range(len(chunks))]
    )

    return collection


# ==========================================
# RETRIEVE RELEVANT CHUNKS
# ==========================================

def retrieve_chunks(collection, query, n_results=3):

    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results
    )

    retrieved_chunks = results['documents'][0]

    return retrieved_chunks



if __name__ == "__main__":

    pdf_path = "data/sample.pdf"

    query = input("\nAsk your question: ")
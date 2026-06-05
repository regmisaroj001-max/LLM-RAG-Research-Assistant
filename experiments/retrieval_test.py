import chromadb

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

reader = PdfReader("data/sample.pdf")

print("Total Pages:", len(reader.pages))



full_text = ""

for page in reader.pages:
    text = page.extract_text()

    if text:
        full_text += text


splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_text(full_text)

print("\nNumber of chunks:", len(chunks))

print("\nFirst Chunk:\n")
print(chunks[0])



model = SentenceTransformer('all-MiniLM-L6-v2')


embeddings = model.encode(chunks)

print("\nEmbedding Shape:")
print(embeddings.shape)

client = chromadb.Client()

collection = client.create_collection(
    name="research_paper"
)

collection.add(
    documents=chunks,
    embeddings=embeddings.tolist(),
    ids=[f"id{i}" for i in range(len(chunks))]
)

print("\nChunks stored in vector database.")

query = input("\nEnter your question: ")

query_embedding = model.encode(query).tolist()

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)


print("\nTop Retrieved Chunks:\n")

for i, doc in enumerate(results['documents'][0]):

    print(f"Result {i+1}:\n")

    print(doc)

    print("\n" + "="*50 + "\n")
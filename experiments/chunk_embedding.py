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

print("Number of chunks:", len(chunks))
print("\nFirst Chunk:\n")
print(chunks[0])

## loading embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

#Generating Embeddings
embeddings=model.encode(chunks)
print("\nEmbedding Shape:")
print(embeddings.shape)
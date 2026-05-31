from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer('all-MiniLM-L6-v2')

sentences = [
    "The battery degraded rapidly.",
    "Lithium battery aging increased.",
    "Cats are sleeping on the sofa."
]

embeddings = model.encode(sentences)

print("Embedding shape:")
print(embeddings.shape)

similarity_matrix = cosine_similarity(embeddings)

print("\nSimilarity Matrix:")
print(similarity_matrix)
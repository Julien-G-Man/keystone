from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

sentences = [
    "The weather is lovely today.",
    "It's so sunny outside!",
    "He drove to the stadium.",
]

embeddings = model.encode(sentences)
print("Embeddings dimensions", embeddings.shape)

similarities = model.similarity(embeddings, embeddings)

print("Similarity scores: ", similarities)

from sentence_transformers import CrossEncoder

model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")

query = "How many people live in Berlin?"
passages = [
    "Berlin had a population of 3,520,031 registered inhabitants in an area of 891.82 square kilometers.",
    "Berlin has a yearly total of about 135 million day visitors, making it one of the most-visited cities in the European Union.",
    "In 2013 around 600,000 Berliners were registered in one of the more than 2,300 sport and fitness clubs.",
]


def predict():
    """2a. predict scores for pairs of texts"""
    scores = model.predict([(query, passage) for passage in passages])
    print(scores)
    # => [8.607139 5.506266 6.352977]


def rank_auto():
    """use model.rank to avoid having to perform the reranking manually"""
    ranks = model.rank(query, passages, return_documents=True)
    
    print("Query: ", query)
    for rank in ranks:
        print(f"- #{rank['corpus_id']} ({rank['score']:.2f}): {rank['text']}")
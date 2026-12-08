import asyncio

from src.embeddings import HuggingFaceEmbeddings
from src.stores.qdrant import QdrantStore


documents = [
    {
        "id": 1,
        "text": "Employees receive 21 days of annual leave.",
        "source": "HR Policy",
    },
    {
        "id": 2,
        "text": "All employees must complete annual security training.",
        "source": "Security Policy",
    },
    {
        "id": 3,
        "text": "The engineering department uses PostgreSQL.",
        "source": "Engineering Handbook",
    },
]


async def main():

    embedder = HuggingFaceEmbeddings()
    embedder.load()

    store = QdrantStore(
        embedder=embedder,
        collection_name="knowledge_base"
    )

    try:
        await store.connect()
        await store.create_collection()

        await store.add_documents(documents)

        results = await store.search(
            "How much annual leave do employees get?"
        )

        for result in results:
            print(result.score, result.payload)

    finally:
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
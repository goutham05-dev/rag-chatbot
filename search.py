import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
 
DB_DIR = "chroma_db"
COLLECTION = "module1"
TOP_K = 3
 
client = chromadb.PersistentClient(path=DB_DIR)
collection = client.get_collection(COLLECTION, embedding_function=DefaultEmbeddingFunction())
 
 
def search(question: str, k: int = TOP_K):
    result = collection.query(query_texts=[question], n_results=k)
    return [
        {"text": doc, "source": meta["source"], "location": meta["location"], "distance": dist}
        for doc, meta, dist in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]
 
 
if __name__ == "__main__":
    print("Search your documents. Type 'quit' to exit.")
    while True:
        q = input("\nQuestion: ").strip()
        if q.lower() in {"quit", "exit"}:
            break
        if not q:
            continue
        for rank, hit in enumerate(search(q), start=1):
            print(f"\n#{rank}  {hit['source']} ({hit['location']})  distance={hit['distance']:.3f}")
            print(hit["text"][:300].replace("\n", " ") + ("..." if len(hit["text"]) > 300 else ""))
 

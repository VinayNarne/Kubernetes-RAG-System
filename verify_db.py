from langchain_chroma import Chroma
from langchain_openai import AzureOpenAIEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

def verify():
    # Initialize the same embedding model we used for ingestion
    embeddings = AzureOpenAIEmbeddings(
        azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small"),
        openai_api_version=os.getenv("OPENAI_API_VERSION", "2024-02-15-preview")
    )
    
    # Load the persisted ChromaDB
    print("Connecting to local ChromaDB...")
    db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings, collection_name="k8s_docs")
    
    # Check total chunks stored
    total_chunks = len(db.get()["ids"])
    print(f"\n==============================")
    print(f"DATABASE VERIFICATION")
    print(f"==============================")
    print(f"Total Embedded Chunks: {total_chunks}")
    
    # Perform a semantic search test to prove vectors are queryable
    query = "What is a Pod?"
    print(f"\nTesting Semantic Search for: '{query}'")
    
    results = db.similarity_search(query, k=2)
    
    if not results:
        print("Error: No results found in the database.")
        return
        
    for i, doc in enumerate(results):
        print(f"\n--- Top Result {i+1} ---")
        print(f"Source URL: {doc.metadata.get('source')}")
        print(f"Title: {doc.metadata.get('title')}")
        print(f"Content Snippet: {doc.page_content[:200]}...")

if __name__ == "__main__":
    verify()

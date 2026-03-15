import json
import os
import time
from tqdm import tqdm
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import AzureOpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# Load environment variables from .env file
load_dotenv()

INPUT_FILE = "cleaned_docs.jsonl"
CHROMA_PERSIST_DIR = "./chroma_db"
PROGRESS_FILE = "embed_progress.json"
BATCH_SIZE = 25  # Lowered to submit smaller payloads during high Azure capacity constraints

def load_progress():
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, 'r') as f:
                return set(json.load(f).get("embedded_urls", []))
        except Exception:
            pass
    return set()

def save_progress(processed_urls):
    with open(PROGRESS_FILE, 'w') as f:
        json.dump({"embedded_urls": list(processed_urls)}, f)

def get_total_lines(filepath):
    count = 0
    with open(filepath, 'r', encoding='utf-8') as f:
        for _ in f:
            count += 1
    return count

def main():
    if not os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("AZURE_OPENAI_API_KEY") == "your_azure_api_key_here":
        print("Error: Please specify your Azure OpenAI parameters in the .env file before running!")
        return

    print("Initializing AzureOpenAIEmbeddings...")
    try:
        embeddings = AzureOpenAIEmbeddings(
            azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small"),
            openai_api_version=os.getenv("OPENAI_API_VERSION", "2024-02-15-preview"),
        )
    except Exception as e:
        print(f"Failed to initialize embeddings: {e}")
        return

    print("Initializing LangChain RecursiveCharacterTextSplitter...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""]
    )

    embedded_urls = load_progress()
    total_docs = get_total_lines(INPUT_FILE)
    
    print(f"Scanning {INPUT_FILE} to determine workload...")
    all_lines = []
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        all_lines = f.readlines()
        
    lines_to_process = []
    for line in all_lines:
        data = json.loads(line)
        if data["url"] not in embedded_urls:
            lines_to_process.append(data)
            
    if not lines_to_process:
        print("All documents have already been embedded!")
        return
        
    print(f"Already embedded: {len(embedded_urls)} documents.")
    print(f"Remaining to process: {len(lines_to_process)} documents.")
    print(f"Processing in batches of {BATCH_SIZE}.")

    for i in tqdm(range(0, len(lines_to_process), BATCH_SIZE), desc="Embedding Batches via OpenAI API"):
        batch_data = lines_to_process[i:i + BATCH_SIZE]
        docs = []
        
        for data in batch_data:
            doc = Document(
                page_content=data['content'],
                metadata={
                    "source": data['url'],
                    "title": data['title']
                }
            )
            docs.append(doc)
            
        chunks = text_splitter.split_documents(docs)
        if not chunks:
            continue
            
        success = False
        while not success:
            try:
                vectorstore = Chroma.from_documents(
                    documents=chunks,
                    embedding=embeddings,
                    persist_directory=CHROMA_PERSIST_DIR,
                    collection_name="k8s_docs"
                )
                success = True
            except Exception as e:
                print(f"\nAPI Error (Likely Rate Limit): {str(e)[:150]}...")
                print("Sleeping for 65 seconds before retrying this batch...")
                time.sleep(65)

        # Explicitly release references
        del chunks
        del docs
        if 'vectorstore' in locals():
            del vectorstore
        
        # Update progress tracking
        for data in batch_data:
            embedded_urls.add(data['url'])
        save_progress(embedded_urls)


    print("\nSuccess! All documents embedded into ChromaDB via text-embedding-3-small.")

if __name__ == "__main__":
    main()

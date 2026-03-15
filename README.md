# ☸️ Kubernetes External RAG Agent

A fully autonomous Retrieval-Augmented Generation (RAG) system uniquely designed to scrape, vectorize, and semantically query the official Kubernetes open-source documentation utilizing Azure OpenAI models (`gpt-4o-mini` and `text-embedding-3-small`).

## 🚀 Features

- **Asynchronous Scraping Array:** Uses `aiohttp` to traverse the `kubernetes.io` `sitemap.xml` and download hundreds of pages concurrently.
- **HTML-to-Markdown Pipeline:** Strips heavy XML headers, footers, and HTML boilerplate using `BeautifulSoup` to create exceptionally lightweight Markdown datasets optimized for LLM token limits.
- **Resilient AI Ingestion:** Implements exponential back-off arrays and batch handling strategies to respect Azure OpenAI `NoCapacity` strict Token-Per-Minute restrictions while efficiently pushing up to 20,000 document chunks into the Vector DB.
- **Local Persistent Vector Storage:** Integrates `ChromaDB` for entirely local, private semantic vector searches.
- **Streamlit Expert Interface:** A fully-featured graphical web application with interactive UX, token-streaming effects, calculated LLM latency metrics, and real-time Markdown-rendered context expanding.

<br/>

## 🛠️ Architecture 

1. **`scrape.py`**: Discovers URLs in the sitemap, fetches them asynchronously, parses out the HTML, converts the semantic components to clean Markdown, and saves the payload to `scraped_docs.jsonl`.
2. **`clean_data.py`**: An intermediate step (if necessary) to further parse or cleanse raw JSONL output before embeddings.
3. **`embed.py`**: The ingestion engine. It divides the raw markdown into 500-token chunks with 50-token semantic overlap using LangChain. It uses `AzureOpenAIEmbeddings` to vectorize each chunk and stores it in the local `./chroma_db` directory folder.
4. **`app.py`**: The Streamlit user-facing agent. It takes incoming user questions, calculates cosine similarity against the ChromaDB metrics (filtering out completely un-related conversation paths), engineers a strict grounding prompt injecting the specific URL metadata, and streams the completion response using `gpt-4o-mini`.

<br/>

## 💻 Installation

**1. Clone the repository and install dependencies:**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**2. Configure your Environment Matrix ([.env]):**
Create a `.env` file in the root directory and ensure the following keys are populated:
```env
AZURE_OPENAI_API_KEY="your-api-key-here"
AZURE_OPENAI_ENDPOINT="https://your-domain.openai.azure.com/"
OPENAI_API_VERSION="2024-02-15-preview"
AZURE_OPENAI_EMBEDDING_DEPLOYMENT="text-embedding-3-small"
AZURE_OPENAI_GPT4O_MINI_DEPLOYMENT="gpt-4o-mini"
```

<br/>

## 🎮 Execution

The RAG pipeline must be executed organically in Phase order to build the underlying knowledge base.

**Phase 1: Harvest and Clean Documentation**
```powershell
python scrape.py
```

**Phase 2: Chunking and Embedding Database**
*(Note: Execution time depends strictly on your Azure API Tier rate limits. The script will automatically pause and retry gracefully if data-centers return capacity limits or 429 errors.)*
```powershell
python embed.py
```

**Phase 3: Launch Local AI Interface**
```powershell
streamlit run app.py
```
*Access the interface locally via port `8501`. Ask it complex infrastructure or YAML-associated questions to visualize its context extraction.*

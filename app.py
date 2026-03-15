import streamlit as st
import os
import time
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# Configure the Streamlit Page Layout
st.set_page_config(page_title="Kubernetes RAG Chatbot", page_icon="☸️", layout="wide")

@st.cache_resource(show_spinner="Initializing RAG System...")
def init_rag():
    """Initializes LLM and Vector Database models securely inside cache to prevent reloading."""
    load_dotenv()
    
    # 1. Init Embeddings
    embeddings = AzureOpenAIEmbeddings(
        azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small"),
        openai_api_version=os.getenv("OPENAI_API_VERSION", "2024-02-15-preview")
    )
    
    # 2. Init ChromaDB Connector (Requires chunks to already exist in directory)
    db = Chroma(
        persist_directory="./chroma_db", 
        embedding_function=embeddings, 
        collection_name="k8s_docs"
    )
    
    # 3. Init Chat Completion LLM
    llm = AzureChatOpenAI(
        azure_deployment=os.getenv("AZURE_OPENAI_GPT4O_MINI_DEPLOYMENT", "gpt-4o-mini"),
        api_version=os.getenv("OPENAI_API_VERSION", "2024-02-15-preview"),
        temperature=0, # Temperature 0 prevents hallucinations and sticks strictly to context
        streaming=True # Enables the typewriter effect
    )
    
    return db, llm

# Load our cached resources
try:
    db, llm = init_rag()
except Exception as e:
    st.error(f"Error initializing services. Please check your .env file. Details: {e}")
    st.stop()

# Build the Front-End UI
st.title("☸️ Kubernetes RAG Expert")
st.markdown("Ask any question about Kubernetes! This agent searches the official documentation, generates a targeted answer using GPT-4o-Mini, and displays the exact retrieved context it used.")

# Initialize the Streamlit Chat History Memory
if "messages" not in st.session_state:
    st.session_state.messages = []

# Re-render previous chat history seamlessly on widget updates
for message in st.session_state.messages:
    if message["role"] == "user":
        with st.chat_message("user"):
            st.markdown(message["content"])
    else:
        with st.chat_message("assistant"):
            st.markdown(message["content"])
            if "metrics" in message:
                st.caption(message["metrics"])
            # Display the source context block under the AI's old messages
            if "context" in message:
                with st.expander("View Retrieved Context"):
                    for i, doc in enumerate(message["context"]):
                        st.markdown(f"**Source {i+1}:** [{doc.metadata.get('title')}]({doc.metadata.get('source')})")
                        st.caption(doc.page_content)

# Accept User Chat Input
if prompt := st.chat_input("Ask a question, e.g. 'What is a DaemonSet?'"):
    
    # 1. Display User Question
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Save to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # 2. Generate Assistant Answer
    with st.chat_message("assistant"):
        start_time = time.time()
        
        # A) Retrieve Context from ChromaDB
        with st.spinner("Searching Kubernetes documentation vectors..."):
            results = db.similarity_search_with_relevance_scores(prompt, k=4)
            # Keep only chunks that have a cosine distance / relevance score better than 0.40
            docs = [doc for doc, score in results if score > 0.40]
            
            if docs:
                # Flatten context for the prompt
                context_string = "\n\n---\n\n".join(
                    [f"Source: {doc.metadata.get('source')}\nContent: {doc.page_content}" for doc in docs]
                )
                
                # B) Build the strict Contextual Generation Prompt
                system_prompt = f"""You are a helpful Kubernetes expert AI. 
Answer the user's question using ONLY the provided official Kubernetes documentation context below. 
If the answer is not explicitly contained in the context, politely state that you do not know based on the provided documentation, and do NOT attempt to guess or use outside knowledge. 
Always include a "Sources" section at the end of your answer listing the URLs of the resources you used.

CONTEXT:
{context_string}
"""
            else:
                # B) Build a fallback prompt for Greetings or Out-Of-Scope questions
                system_prompt = """You are a helpful Kubernetes expert AI. 
The user query did not match any Kubernetes documentation. 
If it is a greeting or casual conversation, reply politely and ask how you can help with Kubernetes today. 
If it is a specific technical question out of scope, politely refuse to answer and state that your knowledge is restricted purely to Kubernetes documentation.
"""
        # Frame the conversation for the LLM
        messages_to_llm = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=prompt)
        ]
        
        # C) Stream the completion directly to the UI using Streamlit's optimized native streamer
        usage_container = {}
        
        def stream_generator():
            for chunk in llm.stream(messages_to_llm, stream_options={"include_usage": True}):
                if chunk.content:
                    yield chunk.content
                if hasattr(chunk, 'usage_metadata') and chunk.usage_metadata:
                    usage_container['data'] = chunk.usage_metadata
                    
        full_response = st.write_stream(stream_generator())
        usage_data = usage_container.get('data')
        
        latency = time.time() - start_time
        metrics_text = f"⏱️ **Latency:** {latency:.2f}s"
        if usage_data:
            metrics_text += f" | 🪙 **Tokens Used:** {usage_data.get('total_tokens', 'N/A')} (Prompt: {usage_data.get('input_tokens', 'N/A')}, Completion: {usage_data.get('output_tokens', 'N/A')})"
            
        st.caption(metrics_text)
        
        # D) Render the interactive Expandable Context Box only if context was found
        if docs:
            with st.expander("View Retrieved Context"):
                st.markdown("Here are the raw markdown chunks retrieved from ChromaDB that the LLM used to generate its answer:")
                for i, doc in enumerate(docs):
                    title = doc.metadata.get('title', 'Unknown Title')
                    url = doc.metadata.get('source', '#')
                    st.markdown(f"**Source {i+1}:** [{title}]({url})")
                    st.caption(doc.page_content)
                
    # Save the assistant response and retrieved context to history
    st.session_state.messages.append({
        "role": "assistant", 
        "content": full_response,
        "context": docs,
        "metrics": metrics_text
    })

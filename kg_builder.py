import os
from dotenv import load_dotenv

# --- Recommended LangChain Imports (Cleaned) ---
# Core models and types
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

# Dedicated Neo4j Package (The modern standard)
from langchain_neo4j import Neo4jGraph
from langchain_neo4j import Neo4jVector

# Ollama-specific classes
from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings

# --- Other necessary imports ---
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler

from ingest import load_and_chunk_documents
from jsoninstructor import extract_and_store_knowledge_graph
from openai import OpenAI


# --- Configuration and Initialization ---
load_dotenv()

# Initialize Langfuse Tracer
langfuse_handler = CallbackHandler()
langfuse_client = Langfuse(
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    host=os.getenv("LANGFUSE_HOST")
)

# Initialize Neo4j Graph Connection
# Credentials should be set in a .env file: NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD
try:
    neo4j_graph = Neo4jGraph()
    neo4j_graph.refresh_schema()
    print("✅ Successfully connected to Neo4j.")
except Exception as e:
    print(f"❌ Error connecting to Neo4j: {e}")
    exit()

# Initialize LLM (Gemini 2.5 Flash for high-speed Graph Transformation)
#llm_kg = ChatGoogleGenerativeAI(
#    model="gemini-2.5-flash",
#    temperature=0,
#    callbacks=[langfuse_handler]
#)
'''
llm_kg = ChatOllama(
    model="gemma3:4b-it-qat",  
    #model="qwen3:4b",
    base_url="http://localhost:11434",
    request_timeout=1000,
    callbacks=[langfuse_handler],
    format="json"
)
'''

llm_kg = OpenAI(
    base_url="http://127.0.0.1:11434/v1", 
    api_key="ollama"
)


# Initialize Ollama Embeddings (Zero-cost embedding with nomic-embed-text)
# Ollama server must be running locally: `ollama run nomic-embed-text`
ollama_embedder = OllamaEmbeddings(
    model="embeddinggemma:300m",
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),

)


# --- Pipeline Steps ---

import os
# Assuming ollama_embedder, llm_kg, neo4j_graph, langfuse_handler, 
# and langfuse_client are defined/imported correctly in your script's scope.

def setup_rag_retrieval(chunks: list[Document]):
    """
    Sets up a combined Vector and Graph Retrieval mechanism.
    """
# 1. Vector Store Setup (for standard RAG over document chunks)
    print("Setting up Vector Index in Neo4j (using Ollama embeddings)...")
    vector_index_name = "document_embeddings"
    
    # CRITICAL FIX: Prepare data for add_texts (avoids CypherSyntaxError)
    texts = [doc.page_content for doc in chunks]
    metadatas = [doc.metadata for doc in chunks]
    
    # Initialize the Neo4jVector store object
    neo4j_vector_store = Neo4jVector(
        embedding=ollama_embedder, 
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD"),
        index_name=vector_index_name,
        node_label="Document", 
        text_node_property="text",
        embedding_node_property="embedding",
    )
    
    # CRITICAL: Use add_texts to load documents robustly and avoid the Cypher error
    neo4j_vector_store.add_texts(
        texts=texts, 
        metadatas=metadatas
    )

    vector_retriever = neo4j_vector_store.as_retriever()

    # 2. Graph QA Chain Setup (for querying the structural data)
    print("Setting up Graph QA Chain (Gemini 2.5 Flash + Neo4j)...")
    
    #graph_qa_chain = GraphQAChain.from_llm(
    #    llm=llm_kg, 
    #    graph=neo4j_graph, 
    #    verbose=True,
    #    callbacks=[langfuse_handler]
    #)
    
    print("✅ RAG components initialized. Ready for hybrid queries.")

    '''
    # Example Query (Adjusted to be relevant to your data sheets)
    print("\n--- Testing Graph QA Chain ---")
    question = "What is the relationship between 'KT 50' and 'KH 50' as described in the documents?"
    #What accessories is the KT-20 compatible with?
    
    # Start a Langfuse Trace for the query
    with langfuse_client.trace(name="RAG_Query_Example", input=question, tags=["final-test"]):
        response = graph_qa_chain.invoke({"query": question})
        print(f"\nQuestion: {question}")
        print(f"Answer: {response['result']}")

    # The function should return the components to be used later
    return vector_retriever, graph_qa_chain
    '''


# --- Main Execution ---

if __name__ == "__main__":
    
    # Create a 'data' directory for mock documents if it doesn't exist
    if not os.path.exists("./data"):
        os.makedirs("./data")
        print("\nNOTE: Created a './data' directory. Please place your technical PDF documents there.")

    # 1. Load and Chunk Documents
    document_chunks = load_and_chunk_documents()

    if document_chunks:
        # 2. Extract and Store Knowledge Graph
        # This will use Gemini 2.5 Flash to extract KG from text and save to Neo4j.
        extract_and_store_knowledge_graph(llm_kg=llm_kg,langfuse_handler=langfuse_handler,chunks=document_chunks,neo4j_graph=neo4j_graph)
        
        # 3. Setup RAG Retrieval and Test
        # This initializes the vector index and graph QA chain for querying.
        setup_rag_retrieval(document_chunks)
        
    print("\nGraph Builder pipeline completed.")
    
    # Clean up Langfuse client connection
    langfuse_client.flush()
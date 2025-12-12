import os
from dotenv import load_dotenv

# --- Recommended LangChain Imports (Cleaned) ---
# Core models and types

# Dedicated Neo4j Package (The modern standard)
from langchain_neo4j import Neo4jGraph

# Ollama-specific classes
from langchain_ollama import ChatOllama

# --- Other necessary imports ---
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler

#from inference import setup_rag_retrieval
from ingest import cleanse_knowledge_graph_by_similarity, ingest_knowledge_graph, ingest_vector_index,load_and_chunk_documents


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

llm_kg = ChatOllama(
    model="gemma3:1b-it-qat",  
    #model="qwen3:4b",
    base_url="http://localhost:11434",
    request_timeout=100,
    callbacks=[langfuse_handler],
    temperature=0,
    num_thread = 4,
    #format="json"
)


#llm_kg = OpenAI(
#    base_url="http://127.0.0.1:11434/v1", 
#    api_key="ollama"
#)


# --- Main Execution ---

if __name__ == "__main__":
    
    # Create a 'data' directory for mock documents if it doesn't exist
    if not os.path.exists("./data"):
        os.makedirs("./data")
        print("\nNOTE: Created a './data' directory. Please place your technical PDF documents there.")

    newIngestion = True
    if(newIngestion):
        query = """
            MATCH (n)
            DETACH DELETE n
            """
        print("✅ Erased the Neo4j.")
        neo4j_graph.query(query)

    document_chunks = load_and_chunk_documents()

    if document_chunks:
        # 2. INGESTION PHASE A: Knowledge Graph
        ingest_knowledge_graph(
            llm_kg=llm_kg, 
            chunks=document_chunks, 
            neo4j_graph=neo4j_graph
        )
        
        cleanse_knowledge_graph_by_similarity(neo4j_graph=neo4j_graph)
        
        # 3. INGESTION PHASE B: Vector Index
        vector_store = ingest_vector_index(
            chunks=document_chunks, 
            neo4j_graph=neo4j_graph
        )
        
    print("\nGraph Builder pipeline completed.")
    
    # Clean up Langfuse client connection
    langfuse_client.flush()
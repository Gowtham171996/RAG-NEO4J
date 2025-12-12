# ingestion.py (or the file where these functions live)

import glob
import os
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_neo4j import Neo4jGraph, Neo4jVector
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_classic.indexes import SQLRecordManager
from langchain_classic.indexes import index as index_documents
from pydantic import BaseModel
from tqdm import tqdm
from langchain_community.graphs.graph_document import GraphDocument
from jsoninstructor import KnowledgeGraph
from prompt import ALLOWED_NODES, ALLOWED_RELATIONS, customprompt # Assuming customprompt is correctly defined
from unstructured.chunking.title import chunk_by_title
from unstructured.partition.auto import partition

# Initialize Ollama Embeddings (Keep this outside the functions)
ollama_embedder = OllamaEmbeddings(
    model="embeddinggemma:300m",
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
)

namespace = "neo4j_document_embeddings"
record_manager = SQLRecordManager(
    namespace, 
    db_url="sqlite:///record_manager_cache.sqlite" 
)
record_manager.create_schema()




#class GraphDocumentSchema(BaseModel):
#    # This class should mirror the GraphDocument schema for the LLM output
#    nodes: list
#    relationships: list

def chunk_semantically(file_path: str, chunk_size: int = 2048):
    elements = partition(filename=file_path, strategy='hi_res')
    
    # This function uses section titles/headers to define chunk boundaries, 
    # overriding the chunk_size if necessary to keep a section whole.
    semantically_chunked = chunk_by_title(
        elements, 
        max_characters=chunk_size, 
        overlap=100
    )
    
    # Convert the resulting Element objects into simple text chunks
    final_chunks = [
        Document(
            page_content=chunk.text,
            metadata=chunk.metadata.to_dict() 
        )  for chunk in semantically_chunked
    ]
    
    return final_chunks


def load_and_chunk_documents(data_dir: str = "./data") -> list[Document]:
    """Loads and splits documents from a directory."""
    documents = []
    #chunks = []
    
    # Assuming PDF files for the technical documents
    for file_path in glob.glob(f"{data_dir}/*.pdf"):
        print(f"Loading {file_path}...")
        loader = PyPDFLoader(file_path)
        documents.extend(loader.load())

        #chunks.append(load_and_chunk_semantically(file_path, chunk_size = 1024))

    # Text Splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1024, 
        chunk_overlap=50
    )
    chunks = text_splitter.split_documents(documents)
    
    print(f"Loaded {len(documents)} document(s) and split into {len(chunks)} chunks.")
    return chunks


def ingest_knowledge_graph(llm_kg:ChatOllama, chunks: list[Document], neo4j_graph: Neo4jGraph):
    """
    Extracts KG using LLMGraphTransformer and stores ALL results in ONE batch.
    """
    print("Starting Knowledge Graph extraction using LLMGraphTransformer...")
    
    #structured_llm = llm_kg.with_structured_output(
        #schema=KnowledgeGraph,
        #include_raw=True
        #schema=GraphDocument,
        #method="json_schema",
        #max_retries=2
    #)
    
    # 1. Initialize the official transformer tool
    llm_transformer = LLMGraphTransformer(
        #llm=structured_llm, 
        llm=llm_kg, 
        prompt=customprompt, 
        allowed_nodes=ALLOWED_NODES,        # Required to build the dynamic Pydantic schema
        allowed_relationships= ALLOWED_RELATIONS, # Required to build the dynamic Pydantic schema
        #node_properties=True, 
        #relationship_properties=False,
        #ignore_tool_usage=True
        )
    
    all_graph_documents = []

    # 2. Extract graph data iteratively
    for i, chunk in enumerate(tqdm(
        chunks, 
        desc="Extracting Graph from Chunks", 
        unit="chunk", 
        colour="green"
        )):
        try:
            # convert_to_graph_documents takes a list of Documents and returns a list of GraphDocuments
            graph_documents = llm_transformer.convert_to_graph_documents([chunk])
            all_graph_documents.extend(graph_documents)

            if graph_documents:
                print("--------------------------------------------------")
                print(f"✅ SUCCESSFULLY EXTRACTED KG DATA FOR CHUNK {i+1}")
                print(graph_documents)
                print("--------------------------------------------------")
            
        except Exception as e:
            error_message = f"Chunk {i+1} FAILED: {e}"
            print(f"-> ❌ {error_message}")
            continue

    # 3. Store ALL graph documents in ONE single batch transaction
    if all_graph_documents:
        print(f"Persisting {len(all_graph_documents)} graph documents to Neo4j...")
        neo4j_graph.add_graph_documents(
            all_graph_documents, 
            baseEntityLabel=True, 
            include_source=True
        )
        print("✅ Knowledge Graph persistence complete.")
    else:
        print("⚠️ No graph documents were extracted or persisted.")
    
    return all_graph_documents


def ingest_vector_index(chunks: list[Document], neo4j_graph: Neo4jGraph, ollama_embedder: OllamaEmbeddings = ollama_embedder):
    """
    Creates and populates the Neo4j Vector Index (separate from KG ingestion).
    """
    print("Setting up Vector Index in Neo4j...")
    

    # Initialize the Neo4jVector store object
    neo4j_vector_store = Neo4jVector(
        embedding=ollama_embedder, 
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD"),
        index_name="document_embeddings",
        node_label="Document", 
        text_node_property="text",
        embedding_node_property="embedding",
        
    )


    print("Starting Incremental Document Indexing (using RecordManager)...")
    
    # 2. Use the LangChain index function for incremental updates
    # This handles hashing, embedding, and insertion only for new/updated chunks.
    index_results = index_documents(
        docs_source = chunks,  
        record_manager = record_manager, 
        vector_store= neo4j_vector_store,
        cleanup=None, 
        source_id_key="source" ,
        key_encoder = "sha256"
    )
    print("✅ Incremental Indexing complete.")
    print(f"Index Results: {index_results}")
    
    # Check total indexed items and print a final success message
    if index_results['num_added'] > 0 or index_results['num_updated'] > 0:
        total_indexed = index_results['num_added'] + index_results['num_updated']
        print(f"✅ Vector Index updated: Added {total_indexed} new/updated chunks. Skipped {index_results['num_skipped']} existing chunks.")
    else:
        print(f"✅ All {index_results['num_skipped']} chunks already indexed. Skipping ingestion.")
    
    return neo4j_vector_store


def cleanse_knowledge_graph_by_similarity(neo4j_graph: Neo4jGraph, SIMILARITY_THRESHOLD = 0.90):
    """
    Cleans up the Neo4j Knowledge Graph by automatically merging redundant nodes (aliases) 
    within the same label if their names are highly similar (using Jaro-Winkler similarity).
    
    Args:
        neo4j_graph: The initialized Neo4jGraph connection object.
    """
    print("--- Starting Knowledge Graph Cleansing (Similarity-Based Merge) ---")
    
    
    total_merges = 0
    
    for label in ALLOWED_NODES:
        print(f"Checking label: {label}")
        
        # Cypher query to find pairs of nodes with the same label and high similarity,
        # then merge the node with the shorter 'id' into the longer one (to preserve richer names).
        cypher_query = f"""
        MATCH (n1:{label})
        WITH n1
        // Find a second node n2 with the same label where n1 < n2 lexicographically 
        // (to avoid duplicates and self-joins)
        MATCH (n2:{label})
        WHERE id(n1) < id(n2)
        
        // Calculate Jaro-Winkler Similarity (APOC required)
        WITH n1, n2, apoc.text.jaroWinklerSimilarity(n1.id, n2.id) AS similarity
        
        // Filter for high similarity
        WHERE similarity >= {SIMILARITY_THRESHOLD}
        
        // Decide which node to merge into (the one with the longer ID, e.g., 'Kt-20-G' vs 'Kt 20')
        WITH n1, n2
        CALL {{
            WITH n1, n2
            WITH CASE WHEN size(n1.id) > size(n2.id) THEN n1 ELSE n2 END AS target,
                 CASE WHEN size(n1.id) > size(n2.id) THEN n2 ELSE n1 END AS source
            
            // Merge the 'source' node into the 'target' node
            CALL apoc.refactor.mergeNodes([source, target], {{
                mergeRels: true,
                properties: 'discard' // Discard the source's properties
            }}) YIELD node
            RETURN node
        }}
        RETURN count(*) AS mergedCount
        """
        
        try:
            result = neo4j_graph.query(cypher_query)
            # The result count can be tricky with APOC, but we can assume success if the query runs
            print(f"    -> Merging complete for {label}. Check your database for the result.")
            total_merges += 1 # We just count the attempts
            
        except Exception as e:
            print(f"❌ Failed to run similarity merge for label '{label}'. (Check APOC: {e})")
            continue
            
    print(f"--- Knowledge Graph Cleansing Complete. Total merge attempts: {total_merges} ---")
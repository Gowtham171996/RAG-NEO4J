

from pathlib import Path
import instructor
from langchain_core.documents import Document
from langchain_community.graphs.graph_document import GraphDocument, Node, Relationship

from prompt import SYSTEM_PROMPT
from tqdm import tqdm
from pydantic import BaseModel, Field
from typing import List

from prompt import prompt

# --- 1. Define the Node Schema ---
class Node(BaseModel):
    """A node entity in the Knowledge Graph."""
    # Use the full name for the ID to minimize naming confusion for the model
    id: str = Field(..., description="Unique descriptive ID for the entity (e.g., 'KT 220-0', 'NTC Temperature Sensor').")
    type: str = Field(..., description="The entity type (e.g., 'DATALOGGER', 'SPECIFICATION', 'SENSOR').")
    properties: dict = Field(default_factory=dict, description="A dictionary of key-value properties for the node.")

# --- 2. Define the Relationship Schema ---
class Relationship(BaseModel):
    """A relationship (edge) connecting two nodes."""
    # The source and target must be the ID of a Node extracted in the 'nodes' list
    source: str = Field(..., description="The 'id' of the source node. MUST perfectly match an extracted Node ID.")
    target: str = Field(..., description="The 'id' of the target node. MUST perfectly match an extracted Node ID.")
    type: str = Field(..., description="The relationship type (e.g., 'HAS_SPECIFICATION', 'MADE_BY').")

# --- 3. Define the final container schema ---
class KnowledgeGraph(BaseModel):
    """The complete Knowledge Graph structure for a single document chunk."""
    nodes: List[Node] = Field(default_factory=list, description="List of all extracted nodes.")
    relationships: List[Relationship] = Field(default_factory=list, description="List of all extracted relationships.")
    
# 1. Patch the LLM to enable the robust structured output via instructor


# 2. Define the new prompt (No longer needs the escaped JSON example!)
# The Pydantic schema now handles the format, so the prompt is purely instructional.
def extract_and_store_knowledge_graph(llm_kg,langfuse_handler,chunks: list[Document], neo4j_graph):
    """Extracts KG using the instructor-patched client and persists it to Neo4j."""
    print("Starting Knowledge Graph extraction using instructor...")
    
    client = instructor.patch(
        llm_kg, 
        mode=instructor.Mode.JSON,
        # This is critical: enables instructor to attempt repair on failures
         
    )
    
    FAILED_CHUNKS_FILE = Path("failed_chunks.txt")
    
    # Ensure the failure log file is clean before a new run
    if FAILED_CHUNKS_FILE.exists():
        FAILED_CHUNKS_FILE.unlink()

    all_graph_documents = []
    
    for i, chunk in enumerate(tqdm(
        chunks, 
        desc="Processing Document Chunks", 
        unit="chunk", 
        colour="green"
        )):
        try:
            # 1. LLM call to get structured data
            kg_data = client.chat.completions.create( 
                model="gemma3:4b-it-qat", 
                response_model=KnowledgeGraph, 
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT}, 
                    {"role": "user", "content": f"Extract knowledge graph from this text: {chunk.page_content}"}
                ],
                max_retries=3 
            )

            # Convert the entire Pydantic object to a standard Python dictionary
            kg_data_dict = kg_data.model_dump()
            
            # 1. Convert LLM Nodes to LangChain Nodes (LC_Nodes) and create a lookup map
            lc_nodes = [
                # Use the imported LangChain Node class
                Node(**n)
                for n in kg_data_dict['nodes']
            ]
            # CRITICAL: Create map to link IDs to actual Node objects
            node_map = {n.id: n for n in lc_nodes} 
            
            # 2. Convert LLM Relationships to LangChain Relationships (LC_Relationships)
            lc_relationships = []
            for r in kg_data_dict['relationships']:
                # CRITICAL FIX: Retrieve the full Node object from the map
                source_node = node_map.get(r['source']) 
                target_node = node_map.get(r['target']) 
                
                if source_node and target_node:
                    lc_relationships.append(
                        Relationship(
                            source=source_node, # <--- PASS THE NODE OBJECT
                            target=target_node, # <--- PASS THE NODE OBJECT
                            type=r['type'], 
                            properties=r.get('properties', {}) 
                        )
                    )
                else:
                    print(f"Warning: LLM output referenced missing node ID in relationship: {r}")

            # 3. Create the GraphDocument
            graph_document = GraphDocument(
                nodes=lc_nodes, 
                relationships=lc_relationships,
                source=chunk
            )
            all_graph_documents.append(graph_document)

            print(f"-> Chunk {i+1}/{len(chunks)} extracted successfully.")

        except Exception as e:
            error_message = f"Chunk {i+1} FAILED: {e}"
            print(f"-> ❌ {error_message}")
            
            # Write failed chunks to a file
            with FAILED_CHUNKS_FILE.open("a", encoding="utf-8") as f:
                f.write("="*80 + "\n")
                f.write(f"FAILURE IN CHUNK {i+1} ({chunk.metadata.get('source', 'N/A')})\n")
                #f.write(f"Error: {e}\n")
                f.write("Content:\n")
                f.write(chunk.page_content + "\n\n")
                f.write("Dictionary:\n")
                f.write(str(kg_data_dict) + "\n\n")
            
            continue

    # 4. Store successful extractions in Neo4j
    if all_graph_documents:
        neo4j_graph.add_graph_documents(all_graph_documents) 
    
    print(f"Extracted and persisted {len(all_graph_documents)} graph documents.")
    print(f"Failed chunks were logged to {FAILED_CHUNKS_FILE.name}")
    print("✅ Knowledge Graph persistence complete.")

    return all_graph_documents
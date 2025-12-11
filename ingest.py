

import glob
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
#from LLMGraphTransformer import LLMGraphTransformer

#from kg_builder import neo4j_graph,llm_kg
#from prompt import DEFAULT_PROMPT


def load_and_chunk_documents(data_dir: str = "./data") -> list[Document]:
    """Loads and splits documents from a directory."""
    documents = []
    
    # Assuming PDF files for the technical documents
    for file_path in glob.glob(f"{data_dir}/*.pdf"):
        print(f"Loading {file_path}...")
        loader = PyPDFLoader(file_path)
        documents.extend(loader.load())

    # Text Splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1024, 
        chunk_overlap=50
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"Loaded {len(documents)} document(s) and split into {len(chunks)} chunks.")
    return chunks

'''
def extract_and_store_knowledge_graph(chunks: list[Document]):
    """Extracts KG and persists it to Neo4j."""
    print("Starting Knowledge Graph extraction ...")

    # Define the LLM-based Graph Transformer
    # This component uses the LLM to identify entities and relationships from the text chunks
    graph_transformer = LLMGraphTransformer(llm=llm_kg,prompt=DEFAULT_PROMPT)

    # Transform the documents into graph documents (nodes and relationships)
    graph_documents = graph_transformer.convert_to_graph_documents(chunks)

    print(f"Extracted {len(graph_documents)} graph documents.")
    
    # Store the graph documents in Neo4j
    neo4j_graph.add_graph_documents(
        graph_documents, 
        # Configure to include source file name in the metadata for context
        allow_duplicates=True 
    )
    
    print("✅ Knowledge Graph successfully persisted to Neo4j.")
'''
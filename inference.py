

import os

from langchain_core.documents import Document
from langchain_neo4j import GraphCypherQAChain, Neo4jVector
from kg_builder import llm_kg,neo4j_graph,langfuse_client
#from ingest import ollama_embedder
#from langfuse.model import CreateTrace
from prompt import cypher_prompt


def setup_rag_retrieval(chunks: list[Document] = None):
    """
    Sets up a combined Vector and Graph Retrieval mechanism.
    """
    '''


    vector_retriever = neo4j_vector_store.as_retriever()
    '''

    # 2. Graph QA Chain Setup (for querying the structural data)
    print("Setting up Graph QA Chain (Gemini 2.5 Flash + Neo4j)...")
    
    graph_qa_chain = GraphCypherQAChain.from_llm(
        cypher_llm=llm_kg, # Uses the LLM to generate Cypher queries
        qa_llm=llm_kg,     # Uses the LLM to synthesize the final answer
        graph=neo4j_graph,
        verbose=True,
        allow_dangerous_requests = True,
        # Allow the LLM to use any node/relationship type in the schema
        # This is fine for development but should be fine-tuned later.
        validate_cypher=True,
        cypher_prompt=cypher_prompt
    )
    
    print("✅ Graph Cypher QA Chain initialized.")
    
    print("✅ RAG components initialized. Ready for hybrid queries.")

    
    # Example Query (Adjusted to be relevant to your data sheets)
    print("\n--- Testing Graph QA Chain ---")
    questions = ["What is the relationship between 'KT 50' and 'KH 50' as described in the documents?",
                 "What accessories are compatible with the KT-20 datalogger?"]
    
    # 4. Test the Graph Chain
    print("\n--- Testing Graph Cypher QA Chain ---")
     
    #with langfuse_client.trace(name="KG_Query_Test", input=question):
    for question in questions:
        #with langfuse_client.trace(CreateTrace(name="KG_Query_Test", input={"question": question})) as trace:
        response = graph_qa_chain.invoke({"query": question})
        
        print(f"\nQuestion: {question}")
        print(f"Answer: {response['result']}")


    # The function should return the components to be used later
    #return vector_retriever, graph_qa_chain

if __name__ == "__main__":
    setup_rag_retrieval()
🚀 Pumps RAG Knowledge Graph Builder: Project Master Setup Guide

This document consolidates the setup for the entire Pumps RAG system, emphasizing cost efficiency, high performance, and rigorous observability.

Component

Technology

Rationale

Database

Neo4j (via Docker)

Optimal for Knowledge Graph storage and querying the structural data extracted by the LLM.

LLM Inference

Google Gemini 2.5 Flash

Cost-effective, high-speed model for complex Graph Transformation (as defined in llminfo.md).

Embedding

Ollama (Local/GPU)

Zero-cost embedding using local GPU resources (e.g., using nomic-embed-text) for the embedding step.

Observability

Langfuse Cloud

End-to-end tracing, latency visualization, and critical Prompt Versioning for iterative RAG development.

Dependency Mgmt

UV + TOML

Extremely fast dependency resolution and execution environment.

Code Quality

Ruff

Lightning-fast linter and formatter with automatic fixing capability.

0. Project Prerequisites and Structure

Operating System and Runtime Requirements

OS: Linux (e.g., Ubuntu/Debian) or macOS are recommended for best Docker and GPU (Ollama) support. Windows with WSL2 is also fully supported.

Python Version: Python 3.11 (as specified in pyproject.toml).

Tools: Docker Engine, Docker Compose, Git.

Project Folder Structure

The project is structured to separate configuration, data, source code, and deployment files clearly.

.
├── Data/                             # 1. Input: ONLY place technical PDF documents here.
│   └── pump_spec_cp100.pdf
├── neo4j/                            # 2. Database: Neo4j volumes for data persistence.
│   ├── data/
│   └── logs/
├── app_rag_service.py                # Core Python script (Pumps RAG domain logic)
├── docker-compose.yml                # Neo4j setup file.
├── graph_builder_pipeline.py         # The main script that orchestrates the PDF -> Graph process.
├── llminfo.md                        # Crucial documentation for the LLM's extraction task.
├── pyproject.toml                    # Project metadata and configuration (Ruff).
├── requirements.txt                  # List of dependencies for UV.
├── project_master_setup.md           # This comprehensive guide.
└── .github/                          # CI/CD: Git workflow definition.
    └── workflows/
        └── ci.yml


1. 🐳 Database Setup (Neo4j via Docker)

This step sets up the highly available Neo4j database container.

Prerequisite: Docker and Docker Compose installed.

Start the Database: Use the provided docker-compose.yml file.

docker compose up -d


(The database will be accessible at bolt://localhost:7687 with username neo4j and password your_secure_neo4j_password.)

Verify Setup: Access the Neo4j Browser at http://localhost:7474.

2. 🐍 Python Environment (UV and TOML)

The pyproject.toml and requirements.txt define all project dependencies (Neo4j driver, Langfuse, unstructured, etc.), managed by the high-performance package resolver, UV.

Install UV:

curl -LsSf [https://astral.sh/uv/install.sh](https://astral.sh/uv/install.sh) | sh


Setup Virtual Environment & Install Dependencies:

# Create and activate a venv
uv venv
source .venv/bin/activate 

# Install dependencies from requirements.txt
uv pip install -r requirements.txt


3. 🧹 Automatic Linting (Ruff)

Ruff is configured in pyproject.toml to enforce style standards (E, W, F) and manage imports (I), ensuring code quality from the start.

Execute Auto-Fix: Run this command any time to clean up and format all Python files in the directory:

uv run ruff check --fix .


4. 💰 Cost-Efficient AI Pipeline (Ollama)

To minimize operational costs, the memory-intensive embedding step is executed locally using Ollama on the available GPU (if present).

Install Ollama:
Ensure Ollama is installed and configured to leverage your GPU in Berlin.

Pull Embedding Model: Use a high-quality embedding model (e.g., Nomic Embed):

ollama pull nomic-embed-text
# Then run in background or use the API endpoint


The graph_builder_pipeline.py currently uses a mock function for ollama-embedding-mock which runs instantly, but the architecture is ready for a real HTTP call to your local Ollama server (http://localhost:11434).

LLM Call (Gemini):
The graph_builder_pipeline.py uses the gemini-2.5-flash model for the complex, creative Graph Extraction task, relying on the speed and competitive pricing of the Google API for this crucial, high-value step.

5. 👁️ Observability and Prompt Versioning (Langfuse)

Langfuse provides the visualization and version control necessary for production RAG systems.

Update Keys: Ensure your LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are updated in graph_builder_pipeline.py.

Execution Trace: Every run of the pipeline is tracked under the pump-graph-creation trace, showing the latency, input, and output of the Ollama mock and the Gemini Graph Extractor.

Prompt Management: The exact PUMPS_GRAPH_EXTRACTION_PROMPT used for Gemini is automatically versioned by Langfuse, allowing you to iterate on the prompt rules (defined in llminfo.md) and compare their extraction performance directly in the Langfuse Cloud UI.

6. ▶️ Running the Pipeline

Prepare Data: Place your technical PDF documents inside the ./Data folder.

Execute:

python graph_builder_pipeline.py


This script will:

Load and chunk the PDFs.

Run the Ollama embedding mock.

Call Gemini to extract graph segments (nodes and relationships).

Mock the final submission of the structured graph data to the Neo4j database.

7. 🧪 Testing and CI/CD Workflows (Production Readiness)

A. Testing Strategy

We will use pytest (which is often bundled with UV) for all testing.

Test Type

Description

Objective

Unit Tests

Verify individual functions (mock_ollama_embedding, call_gemini_api structure, etc.).

Ensure low-level code quality and correct data types/structure.

Integration Tests

Verify the entire flow without hitting live APIs (using mocks).

Ensure graph_builder_pipeline.py correctly handles document chunks and formats Neo4j payload.

Contract/E2E Tests

Verify live API calls (Gemini/Neo4j) and Langfuse logging.

Ensure the pipeline can successfully extract and submit a known, simple document to the Neo4j database and that the trace appears in Langfuse.

B. CI/CD Git Workflow (Recommended GitFlow)

For managing development and releases within your team, adopt a branch strategy like GitFlow:

main Branch: Always production-ready.

develop Branch: Latest stable development state.

feature/ Branches: Created for every new feature (e.g., feature/async-neo4j-submission).

release/ Branches: Used to finalize, test, and package production releases.

C. GitHub/GitLab CI Workflow (.github/workflows/ci.yml)

The ci.yml file is executed on every push to a feature branch and every pull request to develop.

name: CI Pipeline - Pumps RAG

on:
  push:
    branches:
      - main
      - develop
  pull_request:
    branches:
      - main
      - develop
      - 'feature/**'

jobs:
  build_and_test:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout Code
        uses: actions/checkout@v4

      - name: Install UV and Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'
          cache: 'uv'
          
      - name: Install Dependencies with UV
        run: uv pip install -r requirements.txt

      - name: 🧹 Run Code Quality Checks (Ruff)
        # Note: We run check here, not fix, as we want the CI to fail if code needs fixing.
        run: uv run ruff check .

      - name: 🧪 Run Pytest Unit Tests
        run: uv run pytest tests/unit

      # Optional: Add a step to start Neo4j in a test container here for Integration tests.


This comprehensive approach ensures code quality, maintainability, and full observability, ready for your AI engineering work in Berlin, buddy!
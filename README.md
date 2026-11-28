Copy and paste the Markdown below into your project's `README.md` file:

```markdown
# Knowledge Graph (KG) RAG Pipeline with LangChain

A beginner-friendly, end-to-end **Knowledge Graph Retrieval-Augmented Generation (KG RAG)** implementation built in Python using **LangChain** and **OpenAI (`gpt-4o-mini`)**. 

This project demonstrates how to transform unstructured text into a structured graph of entities and relationships, store them in both a cloud graph database (**Neo4j AuraDB**) and a local in-memory graph (**NetworkX**), and answer multi-hop relational questions.

---

## Architecture & Pipeline Stages

```text
Unstructured Text (.txt)
       │
       ▼
1. DocumentLoader       ──► Load & split text into chunks (RecursiveCharacterTextSplitter)
       │
       ▼
2. Entity Extraction    ──► Identify typed nodes: Person, Organization, Location (LLMGraphTransformer)
       │
       ▼
3. Relationship Mapping ──► Extract directed edges: WORKS_AT, REPORTS_TO, PARTNERED_WITH, etc.
       │
       ▼
4. Graph Storage        ──► Persist in Neo4j AuraDB OR local NetworkX DiGraph (.graphml)
       │
       ▼
5. GraphQuery           ──► Multi-hop retrieval via Cypher (Neo4j) or Ego-Graph traversal (NetworkX)

```

---

## Project Structure

```text
knowledge-graph/
├── company_notes.txt          # Sample unstructured input text
├── neo4j_kg_rag.py            # Part 1: Cloud KG RAG pipeline using Neo4j AuraDB
├── networkx_kg_rag.py         # Part 2: Local in-memory KG RAG pipeline using NetworkX
├── company_graph.graphml      # Exported NetworkX graph (generated on run)
├── .env                       # API keys & database credentials (not committed)
└── README.md                  # Project documentation

```

---

## Prerequisites

* **Python 3.12** (Recommended; avoids Pydantic type-evaluation conflicts present in Python 3.14/3.15)
* An **OpenAI API Key**
* A free **Neo4j AuraDB** instance ([console.neo4j.io](https://console.neo4j.io/)) for Part 1

---

## Setup & Installation

1. **Create and activate a Python 3.12 virtual environment:**
```bash
python3.12 -m venv venv
source venv/bin/activate

```


2. **Install dependencies:**
```bash
pip install langchain langchain-openai langchain-neo4j langchain-text-splitters python-dotenv networkx

```


3. **Configure environment variables:**
Create a `.env` file in the root directory and add your credentials:
```env
OPENAI_API_KEY="sk-proj-your-openai-api-key"
NEO4J_URI="neo4j+s://your-instance-id.databases.neo4j.io"
NEO4J_USERNAME="neo4j"
NEO4J_PASSWORD="your-aura-password"
NEO4J_DATABASE="your-instance-id"

```



---

## Usage

### 1. Run the Neo4j AuraDB Pipeline

Extracts entities/relationships, stores them in AuraDB, and uses `GraphCypherQAChain` to generate and execute a multi-hop Cypher query:

```bash
python neo4j_kg_rag.py

```

**Inspecting the Graph in Neo4j AuraDB Console:**
Open the **Query** tab in your AuraDB instance and run:

```cypher
MATCH (n:__Entity__)-[r]->(m:__Entity__) RETURN n, r, m

```

### 2. Run the NetworkX In-Memory Pipeline

Builds a local `nx.DiGraph`, exports it to `company_graph.graphml`, and retrieves a 2-hop subgraph (`nx.ego_graph`) to answer queries via an LCEL chain:

```bash
python networkx_kg_rag.py

```

---

## Neo4j AuraDB vs. NetworkX Comparison

| Feature | Neo4j AuraDB (`neo4j_kg_rag.py`) | NetworkX (`networkx_kg_rag.py`) |
| --- | --- | --- |
| **Storage Backend** | Cloud-hosted graph database | Local RAM + `.graphml` file export |
| **Query Mechanism** | LLM-generated Cypher queries (`GraphCypherQAChain`) | Subgraph neighborhood traversal (`nx.ego_graph`) + LCEL |
| **Multi-Hop Traversal** | Native graph pattern matching (`-[:REL]->`) | Configurable hop radius (`radius=2`) |
| **Best Used For** | Persistent, production-scale knowledge graphs | Fast local prototyping, offline testing, and graph analysis |

```

```
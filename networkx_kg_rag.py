from pathlib import Path
from dotenv import load_dotenv
import networkx as nx
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_neo4j import LLMGraphTransformer

load_dotenv(override=True)

# --- STAGE 1: DocumentLoader ---
raw_text = Path("company.txt").read_text(encoding="utf-8")
raw_docs = [Document(page_content=raw_text, metadata={"source": "company_notes.txt"})]

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
documents = splitter.split_documents(raw_docs)

# --- STAGE 2 & 3: Entity Extraction & Mapping Relationships ---
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

transformer = LLMGraphTransformer(
    llm=llm,
    allowed_nodes=["Person", "Organization", "Location"],
    allowed_relationships=["WORKS_AT", "REPORTS_TO", "PARTNERED_WITH", "HEADQUARTERED_IN", "OPERATES_IN"],
)
graph_documents = transformer.convert_to_graph_documents(documents)

# --- STAGE 4: Graph Storage (Native NetworkX DiGraph) ---
G = nx.DiGraph()

for doc in graph_documents:
    for node in doc.nodes:
        G.add_node(node.id, type=node.type)
    for rel in doc.relationships:
        G.add_edge(rel.source.id, rel.target.id, relation=rel.type)

# Save to disk as a GraphML file (supports node & edge attributes cleanly)
nx.write_graphml(G, "company_graph.graphml")
print("Stored Nodes:", list(G.nodes(data=True)))
print("Stored Edges:", list(G.edges(data=True)))

# --- STAGE 5: GraphQuery (Subgraph Retrieval + LCEL Answer Generation) ---
def query_networkx_graph(question: str, hops: int = 2) -> str:
    # 1. Match entities mentioned in the question (case-insensitive)
    q_lower = question.lower()
    matched_nodes = [n for n in G.nodes if n.lower() in q_lower]

    # 2. Traverse up to `hops` edges away from matched entities
    visited_edges = set()
    for start_node in matched_nodes:
        ego = nx.ego_graph(G, start_node, radius=hops, undirected=True)
        for u, v, data in ego.edges(data=True):
            visited_edges.add(f"({u}) -[{data['relation']}]-> ({v})")

    context = "\n".join(sorted(visited_edges)) if visited_edges else "No matching graph facts found."
    print("\n--- Retrieved Subgraph Context ---")
    print(context)

    # 3. Pass retrieved triples to the LLM via LCEL
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the question using ONLY the knowledge graph facts below.\n\nGraph Facts:\n{context}"),
        ("user", "{question}")
    ])
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"context": context, "question": question})

# Test the same 3-hop question you ran on Neo4j!
question = "Who does Vikram Menon report to, and where is their company headquartered?"
answer = query_networkx_graph(question, hops=2)
print("\nFinal Answer:", answer)
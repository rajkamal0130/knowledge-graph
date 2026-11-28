from pathlib import Path
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_neo4j import Neo4jGraph, LLMGraphTransformer, GraphCypherQAChain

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

print("Extracted Nodes:", graph_documents[0].nodes)
print("Extracted Relationships:", graph_documents[0].relationships)

# --- STAGE 4: Graph Storage (Neo4j AuraDB) ---
graph = Neo4jGraph()
graph.query("MATCH (n) DETACH DELETE n")
graph.add_graph_documents(graph_documents, baseEntityLabel=True, include_source=True)
graph.refresh_schema()

# --- STAGE 5: GraphQuery ---
chain = GraphCypherQAChain.from_llm(
    llm=llm,
    graph=graph,
    verbose=True,
    allow_dangerous_requests=True,
)

question = "Who does Vikram Menon report to, and where is their company headquartered?"
response = chain.invoke({"query": question})
print("\nFinal Answer:", response["result"])
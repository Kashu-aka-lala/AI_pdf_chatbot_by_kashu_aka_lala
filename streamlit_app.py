import streamlit as st
import os
import tempfile
from typing import Annotated, Sequence, TypedDict, Literal
from dotenv import load_dotenv

# LangChain and LangGraph imports
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import SupabaseVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from supabase import create_client

# Load environment variables
load_dotenv()

# Set up page config
st.set_page_config(
    page_title="AI PDF Chatbot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium Modern CSS Custom Styling
st.markdown("""
<style>
    /* Google Fonts import */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Outfit:wght@400;600;800&display=swap');
    
    /* Main Layout Tweaks */
    .reportview-container {
        font-family: 'Inter', sans-serif;
    }
    
    /* Custom headers styling */
    h1, h2, h3 {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        background: linear-gradient(135deg, #FF4B4B 0%, #FF8F8F 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    /* Premium Sidebar glassmorphic effect */
    section[data-testid="stSidebar"] {
        background-color: rgba(240, 242, 246, 0.3);
        backdrop-filter: blur(10px);
        border-right: 1px solid rgba(0, 0, 0, 0.05);
    }
    
    /* Style st.info / st.success alerts */
    .stAlert {
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        border: 1px solid rgba(0, 0, 0, 0.05);
    }

    /* Style source badges/cards */
    .source-card {
        background: #f9f9f9;
        border-left: 3px solid #FF4B4B;
        padding: 10px;
        margin: 5px 0;
        border-radius: 4px;
        font-size: 0.9em;
    }
    
    /* Custom animation for badges */
    .badge {
        display: inline-block;
        padding: 0.25em 0.6em;
        font-size: 75%;
        font-weight: 700;
        line-height: 1;
        text-align: center;
        white-space: nowrap;
        vertical-align: baseline;
        border-radius: 10px;
        background-color: #FF4B4B;
        color: white;
        margin-right: 5px;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- SIDEBAR CONFIGURATION -----------------
st.sidebar.markdown("# ⚙️ Settings")

# Check for environment variables, fallback to empty string
env_openai_key = os.getenv("OPENAI_API_KEY", "")
env_supabase_url = os.getenv("SUPABASE_URL", "")
env_supabase_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")

openai_key = st.sidebar.text_input("OpenAI API Key", value=env_openai_key, type="password")
supabase_url = st.sidebar.text_input("Supabase URL", value=env_supabase_url)
supabase_key = st.sidebar.text_input("Supabase Service Role Key", value=env_supabase_key, type="password")

# Model configuration
model_name = st.sidebar.selectbox("LLM Model", ["gpt-4o-mini", "gpt-4o"], index=0)
chunk_size = st.sidebar.slider("Chunk Size", 200, 2000, 1000, step=100)
chunk_overlap = st.sidebar.slider("Chunk Overlap", 0, 500, 200, step=50)

# Check if keys are configured
keys_configured = bool(openai_key and supabase_url and supabase_key)

# Document Uploader in Sidebar
st.sidebar.markdown("---")
st.sidebar.markdown("# 📂 PDF Ingestion")
uploaded_files = st.sidebar.file_uploader("Upload PDF Documents", type=["pdf"], accept_multiple_files=True)

# ----------------- DB AND EMBEDDING SETUP -----------------
@st.cache_resource
def get_supabase_vectorstore(_url, _key, _openai_key):
    try:
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=_openai_key
        )
        supabase_client = create_client(_url, _key)
        vectorstore = SupabaseVectorStore(
            client=supabase_client,
            embedding=embeddings,
            table_name="documents",
            query_name="match_documents"
        )
        return vectorstore
    except Exception as e:
        st.error(f"Failed to connect to Supabase: {str(e)}")
        return None

# Initialize vectorstore if keys are provided
vectorstore = None
if keys_configured:
    vectorstore = get_supabase_vectorstore(supabase_url, supabase_key, openai_key)

# Ingestion Processing
if uploaded_files and vectorstore:
    if st.sidebar.button("🚀 Ingest & Index PDFs", use_container_width=True):
        with st.sidebar.status("Processing documents...", expanded=True) as status:
            try:
                all_chunks = []
                for uploaded_file in uploaded_files:
                    status.write(f"Parsing `{uploaded_file.name}`...")
                    # Write uploaded file to temporary file
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name
                    
                    try:
                        loader = PyPDFLoader(tmp_path)
                        docs = loader.load()
                        # Add filename to metadata
                        for doc in docs:
                            doc.metadata["filename"] = uploaded_file.name
                        
                        # Split documents
                        text_splitter = RecursiveCharacterTextSplitter(
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap
                        )
                        chunks = text_splitter.split_documents(docs)
                        all_chunks.extend(chunks)
                    finally:
                        # Clean up temp file
                        if os.path.exists(tmp_path):
                            os.unlink(tmp_path)
                
                status.write(f"Uploading {len(all_chunks)} chunks to Supabase...")
                vectorstore.add_documents(all_chunks)
                status.update(label="Ingestion completed successfully!", state="complete", expanded=False)
                st.sidebar.success(f"Indexed {len(all_chunks)} document chunks!")
            except Exception as e:
                status.update(label="Ingestion failed!", state="error", expanded=True)
                st.sidebar.error(f"Error during ingestion: {str(e)}")

# ----------------- RETRIEVAL GRAPH DEFINITION -----------------
# Define state schema for LangGraph
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    query: str
    documents: list
    route: str  # 'retrieve' | 'direct'

# Define Pydantic Schema for Query Router structured output
class RouteQuery(BaseModel):
    route: Literal["retrieve", "direct"] = Field(
        description="Choose 'retrieve' if the user question requires consulting the uploaded PDFs/documents. Choose 'direct' if it is a general greeting or does not require specific document content."
    )

# Prompt Templates
ROUTER_SYSTEM_PROMPT = """You are a routing assistant. Your job is to determine if a question needs document retrieval or can be answered directly.

Respond with either:
'retrieve' - if the question requires retrieving documents
'direct' - if the question can be answered directly"""

RESPONSE_SYSTEM_PROMPT = """You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. 
If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.

question:
{question}

context:
{context}"""

def build_retrieval_graph(llm, retriever):
    # Node functions
    def check_query_type(state: AgentState):
        query = state["query"]
        structured_llm = llm.with_structured_output(RouteQuery)
        
        prompt = [
            ("system", ROUTER_SYSTEM_PROMPT),
            ("human", query)
        ]
        
        response = structured_llm.invoke(prompt)
        return {"route": response.route}

    def route_query(state: AgentState):
        if state["route"] == "retrieve":
            return "retrieve_documents"
        return "direct_answer"

    def retrieve_documents(state: AgentState):
        query = state["query"]
        retrieved_docs = retriever.invoke(query)
        return {"documents": retrieved_docs}

    def answer_query_directly(state: AgentState):
        query = state["query"]
        user_msg = HumanMessage(content=query)
        # Call LLM directly using existing conversation messages
        response = llm.invoke(state["messages"] + [user_msg])
        return {"messages": [user_msg, response]}

    def generate_response(state: AgentState):
        query = state["query"]
        retrieved_docs = state.get("documents", [])
        
        # Format context
        context = "\n\n".join([
            f"[Source: {doc.metadata.get('filename', 'Unknown')}]\n{doc.page_content}"
            for doc in retrieved_docs
        ])
        
        # Format prompt
        formatted_prompt = RESPONSE_SYSTEM_PROMPT.format(
            question=query,
            context=context
        )
        
        # Call LLM with formatted prompt as final user message
        formatted_message = HumanMessage(content=formatted_prompt)
        response = llm.invoke(state["messages"] + [formatted_message])
        
        # Return history correctly: user's query + AI response
        user_msg = HumanMessage(content=query)
        # Note: We must also return the response. But wait, we want to keep the original query in the message history, 
        # not the formatted prompt with context. So we append the clean user message and the AI response.
        return {"messages": [user_msg, response]}

    # Construct the graph
    builder = StateGraph(AgentState)
    builder.add_node("check_query_type", check_query_type)
    builder.add_node("retrieve_documents", retrieve_documents)
    builder.add_node("generate_response", generate_response)
    builder.add_node("direct_answer", answer_query_directly)

    builder.add_edge(START, "check_query_type")
    builder.add_conditional_edges(
        "check_query_type",
        route_query,
        {
            "retrieve_documents": "retrieve_documents",
            "direct_answer": "direct_answer"
        }
    )
    builder.add_edge("retrieve_documents", "generate_response")
    builder.add_edge("generate_response", END)
    builder.add_edge("direct_answer", END)

    return builder.compile()

# ----------------- MAIN UI -----------------
st.title("📚 AI PDF Chatbot & Agent")
st.markdown("##### Chat with your documents using LangGraph, Supabase Vector Store, and Streamlit.")

# Check for settings configuration warning
if not keys_configured:
    st.info("💡 **Welcome!** Please configure your **OpenAI API Key** and **Supabase Credentials** in the sidebar settings to get started.")

# Initialize chat session states
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message and message["sources"]:
            with st.expander("📚 View Sources", expanded=False):
                for idx, src in enumerate(message["sources"]):
                    st.markdown(f"**Source {idx+1}**: `{src['filename']}`")
                    st.caption(src["content"])

# User Chat Input
if prompt := st.chat_input("Ask a question about your uploaded documents...", disabled=not keys_configured):
    # Display user message in chat
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Store in history
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Prepare LangChain components
    llm = ChatOpenAI(
        model=model_name,
        temperature=0,
        openai_api_key=openai_key,
        streaming=True
    )
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4}) if vectorstore else None
    
    # Compile the LangGraph
    graph_agent = build_retrieval_graph(llm, retriever)
    
    # Convert chat history format for LangGraph input
    graph_messages = []
    for msg in st.session_state.messages[:-1]: # exclude the latest user message which will be passed as 'query'
        if msg["role"] == "user":
            graph_messages.append(HumanMessage(content=msg["content"]))
        else:
            graph_messages.append(AIMessage(content=msg["content"]))

    # Execute graph
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        sources_placeholder = st.empty()
        
        # Display loading spinner while processing graph decision
        with st.spinner("Analyzing query..."):
            initial_state = {
                "messages": graph_messages,
                "query": prompt,
                "documents": [],
                "route": "direct"
            }
            
            # Execute agent graph
            final_output = graph_agent.invoke(initial_state)
            
            # Retrieve final response text
            ai_response_msg = final_output["messages"][-1]
            response_text = ai_response_msg.content
            retrieved_docs = final_output.get("documents", [])
            route_selected = final_output.get("route", "direct")
            
        # Render final response
        message_placeholder.markdown(response_text)
        
        # Compile sources
        sources = []
        if route_selected == "retrieve" and retrieved_docs:
            for doc in retrieved_docs:
                sources.append({
                    "filename": doc.metadata.get("filename", "Unknown Document"),
                    "content": doc.page_content
                })
            
            # Display sources in expander
            with sources_placeholder.expander("📚 View Sources", expanded=False):
                for idx, src in enumerate(sources):
                    st.markdown(f"**Source {idx+1}**: `{src['filename']}`")
                    st.caption(src["content"])
        
        # Store in session state
        st.session_state.messages.append({
            "role": "assistant",
            "content": response_text,
            "sources": sources
        })

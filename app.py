"""
Streamlit Agentic RAG Application
Run with: streamlit run app.py
"""

import streamlit as st
import os
import warnings
from datetime import datetime
import time

# Suppress warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="🤖 Agentic RAG System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 2rem;
    }
    .step-header {
        font-size: 1.2rem;
        font-weight: bold;
        color: #2E7D32;
        margin-top: 1rem;
    }
    .route-badge {
        padding: 0.25rem 0.75rem;
        border-radius: 1rem;
        font-weight: bold;
        color: white;
    }
    .vectorstore-badge {
        background-color: #4CAF50;
    }
    .websearch-badge {
        background-color: #FF9800;
    }
    .info-box {
        padding: 1rem;
        border-left: 4px solid #1E88E5;
        background-color: #f8f9fa;
        margin: 1rem 0;
    }
    .success-box {
        padding: 1rem;
        border-left: 4px solid #4CAF50;
        background-color: #e8f5e9;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'rag_system_ready' not in st.session_state:
    st.session_state.rag_system_ready = False

@st.cache_resource
def initialize_system():
    """Initialize the RAG system components"""
    try:
        # Import required libraries
        from langchain_openai import ChatOpenAI
        from langchain.document_loaders import TextLoader
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        from langchain.embeddings import HuggingFaceEmbeddings
        from langchain.vectorstores import FAISS
        
        # Get API keys from sidebar
        groq_key = st.session_state.get('groq_api_key', '')
        tavily_key = st.session_state.get('tavily_api_key', '')
        
        if not groq_key:
            st.error("Please enter your Groq API key in the sidebar")
            return None
        
        # Initialize LLM
        llm = ChatOpenAI(
            openai_api_base="https://api.groq.com/openai/v1",
            openai_api_key=groq_key,
            model_name="llama3-8b-8192",
            temperature=0.1,
            max_tokens=1000,
        )
        
        # Create sample content
        sample_content = """
ARTIFICIAL INTELLIGENCE AND RAG SYSTEMS

Retrieval-Augmented Generation (RAG) is a powerful technique that combines 
the capabilities of large language models with external knowledge retrieval. 
This approach addresses the limitations of traditional language models by 
providing them with access to up-to-date and domain-specific information.

Key benefits of RAG systems include:
1. Reduced hallucinations by grounding responses in factual data
2. Access to current information beyond training data cutoffs
3. Domain-specific expertise without fine-tuning
4. Transparent source attribution for generated content

Implementation typically involves document ingestion, embedding generation,
vector storage, similarity search, and context-aware generation.

MACHINE LEARNING CONCEPTS

Machine Learning is a subset of artificial intelligence that provides systems 
the ability to automatically learn and improve from experience without being 
explicitly programmed. ML focuses on the development of computer programs 
that can access data and use it to learn for themselves.

Types of Machine Learning:
1. Supervised Learning: Learning with labeled training data
2. Unsupervised Learning: Finding patterns in unlabeled data  
3. Reinforcement Learning: Learning through interaction and rewards

Common ML Applications:
- Image and speech recognition
- Natural language processing
- Recommendation systems
- Predictive analytics
- Autonomous systems

LARGE LANGUAGE MODELS

Large Language Models (LLMs) are AI systems trained on vast amounts of text 
data to understand and generate human-like text. They use transformer 
architectures and attention mechanisms to process and generate language.

Popular LLMs include:
- GPT series (OpenAI)
- Claude (Anthropic)  
- LLaMA (Meta)
- PaLM (Google)

LLM capabilities include text generation, translation, summarization, 
question answering, code generation, and creative writing.
        """
        
        # Create temporary file
        os.makedirs("temp_data", exist_ok=True)
        with open("temp_data/knowledge_base.txt", "w") as f:
            f.write(sample_content)
        
        # Load and process documents
        loader = TextLoader("temp_data/knowledge_base.txt", encoding='utf-8')
        documents = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        texts = text_splitter.split_documents(documents)
        
        # Create embeddings and vector store
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = FAISS.from_documents(texts, embeddings)
        
        # Create RAG tool
        class SimpleRAGTool:
            def __init__(self, vectorstore, llm):
                self.vectorstore = vectorstore
                self.llm = llm
            
            def run(self, query):
                try:
                    docs = self.vectorstore.similarity_search(query, k=3)
                    context = "\n".join([doc.page_content for doc in docs])
                    
                    prompt = f"""Based on the following context, answer the question.

Context:
{context}

Question: {query}

Answer:"""
                    
                    response = self.llm.invoke(prompt)
                    return response.content
                except Exception as e:
                    return f"RAG error: {str(e)}"
        
        # Create web search tool
        class SimpleWebTool:
            def __init__(self, api_key):
                self.api_key = api_key
            
            def run(self, query):
                if self.api_key:
                    try:
                        # Try to use Tavily if available
                        from langchain_community.tools.tavily_search import TavilySearchResults
                        tavily_tool = TavilySearchResults(tavily_api_key=self.api_key, k=3)
                        results = tavily_tool.run(query)
                        
                        if isinstance(results, list):
                            formatted = []
                            for r in results[:3]:
                                if isinstance(r, dict):
                                    title = r.get('title', 'No title')
                                    content = r.get('content', 'No content')
                                    formatted.append(f"**{title}**\n{content[:200]}...")
                            return "\n\n".join(formatted)
                        return str(results)
                    except:
                        return f"Web search simulation for: '{query}' - Real Tavily integration would provide live results here."
                else:
                    return f"Web search simulation for: '{query}' - Add Tavily API key for real web search."
        
        rag_tool = SimpleRAGTool(vectorstore, llm)
        web_tool = SimpleWebTool(tavily_key)
        
        return {
            'llm': llm,
            'rag_tool': rag_tool,
            'web_tool': web_tool,
            'chunks_count': len(texts)
        }
        
    except Exception as e:
        st.error(f"Failed to initialize system: {e}")
        return None

def route_question(question):
    """Route question to appropriate tool"""
    vectorstore_keywords = [
        'rag', 'retrieval', 'augmented', 'generation', 'embedding', 'vector',
        'document', 'pdf', 'artificial intelligence', 'ai', 'machine learning',
        'llm', 'language model', 'nlp', 'natural language', 'chatbot', 'ml'
    ]
    
    question_lower = question.lower()
    
    for keyword in vectorstore_keywords:
        if keyword in question_lower:
            return 'vectorstore'
    
    return 'websearch'

def get_information(question, route_decision, rag_tool, web_tool):
    """Get information based on routing decision"""
    if route_decision == 'vectorstore':
        return rag_tool.run(question)
    else:
        return web_tool.run(question)

def run_rag_system(question, system_components):
    """Run the complete RAG system with progress tracking"""
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        llm = system_components['llm']
        rag_tool = system_components['rag_tool']
        web_tool = system_components['web_tool']
        
        # Step 1: Route the question
        status_text.text("🔀 Step 1: Routing question...")
        progress_bar.progress(20)
        time.sleep(0.5)
        
        route_decision = route_question(question)
        
        route_color = "vectorstore-badge" if route_decision == 'vectorstore' else "websearch-badge"
        st.markdown(f"""
        <div class="step-header">🔀 Routing Decision:</div>
        <span class="route-badge {route_color}">{route_decision.upper()}</span>
        """, unsafe_allow_html=True)
        
        # Step 2: Get information
        status_text.text("📚 Step 2: Retrieving information...")
        progress_bar.progress(40)
        time.sleep(0.5)
        
        retrieved_info = get_information(question, route_decision, rag_tool, web_tool)
        
        with st.expander("📄 Retrieved Information", expanded=False):
            st.write(retrieved_info[:500] + "..." if len(retrieved_info) > 500 else retrieved_info)
        
        # Step 3: Grade relevance
        status_text.text("⚖️ Step 3: Grading relevance...")
        progress_bar.progress(60)
        time.sleep(0.5)
        
        grading_prompt = f"""
Question: {question}
Retrieved Information: {retrieved_info}

Is the retrieved information relevant to answer the question? 
Respond with only 'yes' or 'no'.
"""
        
        try:
            relevance_response = llm.invoke(grading_prompt)
            relevance_grade = relevance_response.content.strip().lower()
        except:
            relevance_grade = 'yes'
        
        st.markdown(f"""
        <div class="step-header">⚖️ Relevance Grade:</div>
        <span class="route-badge {'vectorstore-badge' if 'yes' in relevance_grade else 'websearch-badge'}">{relevance_grade.upper()}</span>
        """, unsafe_allow_html=True)
        
        # Step 4: Check hallucinations
        status_text.text("🔍 Step 4: Checking for hallucinations...")
        progress_bar.progress(80)
        time.sleep(0.5)
        
        if 'yes' in relevance_grade:
            hallucination_prompt = f"""
Question: {question}
Information: {retrieved_info}

Is the information factual and grounded? Does it contain facts that can answer the question?
Respond with only 'yes' or 'no'.
"""
            
            try:
                hallucination_response = llm.invoke(hallucination_prompt)
                hallucination_grade = hallucination_response.content.strip().lower()
            except:
                hallucination_grade = 'yes'
        else:
            hallucination_grade = 'no'
        
        st.markdown(f"""
        <div class="step-header">🔍 Factual Grounding:</div>
        <span class="route-badge {'vectorstore-badge' if 'yes' in hallucination_grade else 'websearch-badge'}">{hallucination_grade.upper()}</span>
        """, unsafe_allow_html=True)
        
        # Step 5: Generate final answer
        status_text.text("✍️ Step 5: Generating final answer...")
        progress_bar.progress(100)
        time.sleep(0.5)
        
        if 'yes' in hallucination_grade:
            answer_prompt = f"""
Based on the following information, provide a clear and concise answer to the question.

Question: {question}
Information: {retrieved_info}

Answer:
"""
            
            try:
                final_response = llm.invoke(answer_prompt)
                final_answer = final_response.content
            except Exception as e:
                final_answer = f"Error generating answer: {e}"
        else:
            if route_decision == 'vectorstore':
                web_info = get_information(question, 'websearch', rag_tool, web_tool)
                answer_prompt = f"""
Based on the following web information, provide a clear and concise answer to the question.

Question: {question}
Information: {web_info}

Answer:
"""
                
                try:
                    fallback_response = llm.invoke(answer_prompt)
                    final_answer = fallback_response.content
                except:
                    final_answer = "Sorry! Unable to find a valid response."
            else:
                final_answer = "Sorry! Unable to find a valid response."
        
        # Clear progress indicators
        progress_bar.empty()
        status_text.empty()
        
        return final_answer.strip()
        
    except Exception as e:
        progress_bar.empty()
        status_text.empty()
        return f"Error: {e}"

# Main app
def main():
    st.markdown('<h1 class="main-header">🤖 Agentic RAG System</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
    <strong>🧠 Intelligent Question-Answering System</strong><br>
    This system combines local knowledge retrieval with web search capabilities, 
    using AI agents for routing, grading, and quality control.
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("🔧 Configuration")
        
        groq_api_key = st.text_input(
            "Groq API Key",
            type="password",
            value=st.session_state.get('groq_api_key', ''),
            help="Get your free API key from https://console.groq.com/"
        )
        st.session_state.groq_api_key = groq_api_key
        
        tavily_api_key = st.text_input(
            "Tavily API Key (Optional)",
            type="password",
            value=st.session_state.get('tavily_api_key', ''),
            help="For web search functionality. Get from https://tavily.com/"
        )
        st.session_state.tavily_api_key = tavily_api_key
        
        st.markdown("---")
        
        # System status
        if groq_api_key:
            if not st.session_state.rag_system_ready:
                if st.button("🚀 Initialize System", type="primary"):
                    with st.spinner("Initializing RAG system..."):
                        system_components = initialize_system()
                        if system_components:
                            st.session_state.system_components = system_components
                            st.session_state.rag_system_ready = True
                            st.success("✅ System ready!")
                            st.rerun()
            else:
                st.success("✅ System Ready")
                chunks_count = st.session_state.system_components.get('chunks_count', 0)
                st.info(f"📚 Knowledge base: {chunks_count} chunks loaded")
                
                if st.button("🔄 Reinitialize"):
                    st.session_state.rag_system_ready = False
                    st.rerun()
        else:
            st.warning("⚠️ Enter Groq API key to initialize")
        
        st.markdown("---")
        
        # Example questions
        st.subheader("💡 Example Questions")
        
        example_questions = [
            "What is RAG?",
            "How does machine learning work?",
            "What are large language models?",
            "Explain artificial intelligence",
            "What are the latest AI developments?"
        ]
        
        for i, question in enumerate(example_questions):
            if st.button(f"📝 {question}", key=f"example_{i}"):
                st.session_state.current_question = question
    
    # Main interface
    if st.session_state.rag_system_ready:
        # Chat interface
        st.subheader("💬 Ask a Question")
        
        # Input
        question = st.text_input(
            "Enter your question:",
            value=st.session_state.get('current_question', ''),
            placeholder="e.g., What is Retrieval-Augmented Generation?"
        )
        
        col1, col2, col3 = st.columns([1, 1, 2])
        
        with col1:
            ask_button = st.button("🚀 Ask", type="primary")
        
        with col2:
            clear_button = st.button("🗑️ Clear History")
        
        if clear_button:
            st.session_state.messages = []
            st.rerun()
        
        # Process question
        if ask_button and question:
            with st.container():
                st.markdown(f"**Question:** {question}")
                
                # Run RAG system
                answer = run_rag_system(question, st.session_state.system_components)
                
                # Display answer
                st.markdown(f"""
                <div class="success-box">
                <strong>🤖 Final Answer:</strong><br>
                {answer}
                </div>
                """, unsafe_allow_html=True)
                
                # Add to chat history
                timestamp = datetime.now().strftime("%H:%M:%S")
                st.session_state.messages.append({
                    'timestamp': timestamp,
                    'question': question,
                    'answer': answer
                })
        
        # Chat history
        if st.session_state.messages:
            st.markdown("---")
            st.subheader("📜 Chat History")
            
            for i, msg in enumerate(reversed(st.session_state.messages)):
                with st.expander(f"💬 {msg['timestamp']} - {msg['question'][:50]}...", expanded=i==0):
                    st.markdown(f"**Q:** {msg['question']}")
                    st.markdown(f"**A:** {msg['answer']}")
    
    else:
        st.info("👆 Please configure your API keys in the sidebar and initialize the system.")
        
        # System overview
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            ### 🔀 Intelligent Routing
            - Analyzes questions
            - Routes to best source
            - Vectorstore or web search
            """)
        
        with col2:
            st.markdown("""
            ### ⚖️ Quality Control
            - Relevance grading
            - Hallucination detection
            - Multi-step validation
            """)
        
        with col3:
            st.markdown("""
            ### 🤖 AI Agents
            - Router Agent
            - Retriever Agent  
            - Grader Agents
            """)

if __name__ == "__main__":
    main()

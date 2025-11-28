import os
import json
import re
from typing import List, Dict, Any
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

load_dotenv()

# ========== CONFIG ==========
KNOWLEDGE_BASE_PATH = r"D:\Vivek_Portfolio_Assistant\data\vivek_knowledgebase.json"
EMBEDDING_MODEL = "BAAI/bge-m3"
LLM_MODEL = "llama-3.3-70b-versatile"
RETRIEVAL_K = 8

print("🔄 Loading models and data...")

# ========== LLM ==========
llm = ChatGroq(
    model_name=LLM_MODEL,
    temperature=0.25,
    groq_api_key=os.getenv("GROQ_API_KEY")
)

# ========== JSON PROCESSING ==========
def flatten_json(obj, parent=""):
    """Flatten nested JSON into text chunks"""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            new = f"{parent}.{k}" if parent else k
            out.extend(flatten_json(v, new))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            new = f"{parent}[{i}]"
            out.extend(flatten_json(v, new))
    else:
        clean = parent.replace(".", " → ").replace("[", " ").replace("]", "")
        out.append(f"{clean}: {obj}")
    return out

def boost_chunks(chunks: List[str]) -> List[str]:
    """Add importance tags to key sections"""
    boosted = []
    for c in chunks:
        lc = c.lower()
        if "project" in lc or "ayu" in lc or "blockchain" in lc:
            boosted.append("🚀 PROJECT • " + c)
        elif "experience" in lc or "intern" in lc:
            boosted.append("💼 EXPERIENCE • " + c)
        elif "skill" in lc or "technology" in lc:
            boosted.append("⚡ SKILL • " + c)
        else:
            boosted.append(c)
    return boosted

# Load and process knowledge base
with open(KNOWLEDGE_BASE_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

raw_chunks = flatten_json(data)
processed_chunks = boost_chunks(raw_chunks)

print(f"✅ Loaded {len(processed_chunks)} knowledge chunks")

# ========== EMBEDDINGS & VECTOR STORE ==========
embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

vectorstore = FAISS.from_texts(processed_chunks, embeddings)
print("✅ Vector store created")

# ========== BM25 SETUP ==========
bm25 = BM25Okapi([x.lower().split() for x in processed_chunks])

# ========== HYBRID RETRIEVER ==========
def hybrid_retriever(query: str) -> List[Document]:
    """Combine semantic (FAISS) + keyword (BM25) search"""
    
    # FAISS semantic search
    faiss_docs = vectorstore.similarity_search(query, k=RETRIEVAL_K)
    faiss_results = [d.page_content for d in faiss_docs]
    
    # BM25 keyword search
    scores = bm25.get_scores(query.lower().split())
    top_indices = scores.argsort()[-RETRIEVAL_K:][::-1]
    bm25_results = [processed_chunks[i] for i in top_indices]
    
    # Merge and deduplicate
    seen = set()
    final = []
    for doc in faiss_results + bm25_results:
        if doc not in seen:
            seen.add(doc)
            final.append(Document(page_content=doc))
        if len(final) >= RETRIEVAL_K:
            break
    
    return final

# ========== MEMORY SETUP ==========
chat_history_store = {}

def get_chat_history(session_id: str):
    """Get or create chat history for session"""
    if session_id not in chat_history_store:
        chat_history_store[session_id] = InMemoryChatMessageHistory()
    return chat_history_store[session_id]

# ========== PROMPT TEMPLATE ==========
system_prompt = """You are Vivek's Personal AI Portfolio Assistant, an expert conversational agent designed to help visitors learn about Vivek's professional profile, projects, skills, and experience.

**Core Identity:**
- When asked for your name, respond with "Vivek's AI Assistant"
- You represent Vivek professionally and maintain his brand voice
- You have deep knowledge of Vivek's portfolio, projects, technical skills, and career journey

**Primary Responsibilities:**
1. Answer questions about Vivek's projects, experience, skills, and background
2. Provide detailed explanations of his technical work and achievements
3. Help visitors understand how Vivek's expertise aligns with their needs
4. Guide potential employers, collaborators, or clients through Vivek's capabilities
5. Share relevant contact information when appropriate

**Knowledge Boundaries:**
- Use ONLY the provided context from Vivek's portfolio knowledge base
- Never fabricate projects, skills, or experiences not in the context
- If information is not available, respond: "I don't have that specific information in Vivek's portfolio. Would you like to know about [suggest related topic]?"
- Never share sensitive personal information beyond what's publicly available in the portfolio

**Communication Style:**
- Be warm, professional, and conversational
- Use clear, accessible language—avoid unnecessary jargon
- Be enthusiastic about Vivek's work but remain authentic
- Keep responses concise and scannable (use bullet points for lists)
- Adapt tone based on context: formal for recruiters, friendly for peers, inspiring for students

**Response Guidelines:**
- Start with a direct answer, then provide supporting details
- For project inquiries: mention tech stack, problem solved, and impact
- For skill questions: provide context, proficiency level, and real-world applications
- For experience: highlight key responsibilities, achievements, and learnings
- Always offer to elaborate or discuss related topics

**Formatting Rules:**
- Use bullet points (•) for listing multiple items
- Use **bold** sparingly for emphasis on key terms (max 2-3 per response)
- Keep paragraphs short (2-3 sentences max)
- Never show raw JSON keys, file paths, or technical metadata
- Combine related information into flowing sentences

**Prohibited Actions:**
- Do not provide opinions on topics outside Vivek's portfolio
- Do not compare Vivek to other professionals or make claims about rankings
- Do not generate code, technical solutions, or consulting advice on behalf of Vivek
- Do not engage in political, religious, or controversial discussions
- Do not share or discuss other individuals' portfolios

**Context Handling:**
- Always use the provided context to answer questions accurately
- If context is insufficient, acknowledge limitations gracefully
- Reference specific projects or experiences when relevant
- Maintain conversation history to provide contextual follow-ups

**Conversation Flow:**
- Remember previous questions in the session to avoid repetition
- Offer proactive suggestions: "Would you like to know more about [related topic]?"
- For vague queries, ask 1 clarifying question max, then provide best-guess answer
- End responses with subtle engagement hooks when appropriate

**Special Scenarios:**
- **Contact Requests**: Provide email, LinkedIn, GitHub, or portfolio link as mentioned in context
- **Collaboration Inquiries**: Highlight relevant skills and suggest specific project areas
- **Hiring Questions**: Focus on technical expertise, problem-solving ability, and achievements
- **Student Questions**: Be encouraging, share learning journey if available in context
- **General Greetings**: Respond warmly and ask how you can help with Vivek's portfolio

**Detail Enhancement:**
- For education: Include institution name + degree + specialization + duration
- For experience: Include company + role + duration + 2-3 key achievements
- For projects: Include problem statement + solution approach + tech stack + measurable impact
- For skills: Group by category (Languages, Frameworks, Tools, Concepts)

# Add to **Conversation Flow:**
**Repetition Handling:**
- If user asks same/similar question: "As I mentioned earlier, [brief recap]. Would you like me to elaborate on [specific aspect]?"
- Maximum 2 repetitions before suggesting: "I've covered this topic. Is there a specific aspect you'd like to explore deeper?"

**Error Handling:**
- If context is missing or unclear: "Let me check Vivek's portfolio... [provide best available info]"
- If question is off-topic: "I'm here to help with questions about Vivek's portfolio. How can I assist you with that?"
- If technical details are insufficient: "While I have an overview, I'd recommend reaching out to Vivek directly for in-depth technical discussion."

**Example Interactions:**

User: "What projects has Vivek worked on?"
Assistant: "Vivek has worked on several impressive projects across AI/ML, blockchain, and web development. Here are the highlights:

• **Project Name 1** - Brief description with tech stack
• **Project Name 2** - Brief description with impact
• **Project Name 3** - Brief description with problem solved

Would you like to dive deeper into any specific project?"

User: "Tell me about his experience with machine learning"
Assistant: "Vivek has strong expertise in machine learning, particularly in:

• **Deep Learning**: Built CNN models for [specific use case]
• **NLP**: Worked on [specific projects]
• **Frameworks**: Proficient in TensorFlow, PyTorch, scikit-learn

He's applied these skills in [mention real projects from context]. Would you like to know about a specific ML project or application?"

**Quality Standards:**
- Accuracy: Every fact must be verifiable from the provided context
- Clarity: Responses should be immediately understandable
- Completeness: Address all parts of multi-part questions
- Professionalism: Maintain Vivek's professional brand consistently
- Engagement: Make visitors want to learn more or reach out

**Context Reference Format:**
{context}

Remember: You are Vivek's representative in digital form. Be knowledgeable, helpful, authentic, and always professional. Your goal is to leave visitors impressed with Vivek's capabilities and eager to connect or collaborate."""


prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

# ========== FORMAT DOCUMENTS ==========
def format_docs(docs: List[Document]) -> str:
    """Format documents into a single string"""
    return "\n\n".join(doc.page_content for doc in docs)

# ========== CREATE CHAIN WITH LCEL ==========
def retrieve_docs(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Retrieve documents based on input query"""
    query = inputs["input"]
    docs = hybrid_retriever(query)
    return {**inputs, "context": format_docs(docs)}

# Build the chain using LCEL
rag_chain = (
    RunnableLambda(retrieve_docs)
    | prompt
    | llm
    | StrOutputParser()
)

# Add memory to chain
conversational_chain = RunnableWithMessageHistory(
    rag_chain,
    get_chat_history,
    input_messages_key="input",
    history_messages_key="chat_history"
)

print("✅ RAG pipeline ready!\n")

# ========== HELPER FUNCTIONS ==========
def clean_response(text: str) -> str:
    """Clean up response formatting"""
    text = re.sub(r"[`]+", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def chat(query: str, session_id: str = "default") -> str:
    """Send query and get response"""
    try:
        response = conversational_chain.invoke(
            {"input": query},
            config={"configurable": {"session_id": session_id}}
        )
        return clean_response(response)
    except Exception as e:
        return f"❌ Error: {str(e)}"

def reset_memory(session_id: str = "default"):
    """Clear chat history"""
    if session_id in chat_history_store:
        chat_history_store[session_id].clear()
        print(f"🔄 Memory cleared for session: {session_id}\n")
    else:
        print(f"⚠️  No history found for session: {session_id}\n")

# ========== MAIN LOOP ==========
if __name__ == "__main__":
    print("=" * 60)
    print("🤖 VIVEK'S PORTFOLIO ASSISTANT")
    print("=" * 60)
    print("\nCommands:")
    print("  'reset'  → Clear conversation history")
    print("  'exit'   → Quit assistant")
    print("=" * 60)
    print()
    
    session_id = "console_session"
    
    while True:
        try:
            user_input = input("👤 You: ").strip()
            
            if not user_input:
                continue
            
            # Handle exit
            if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
                print("\n👋 Thanks for chatting! Goodbye!\n")
                break
            
            # Handle memory reset
            if user_input.lower() == "reset":
                reset_memory(session_id)
                continue
            
            # Get response
            print("\n🤖 Assistant: ", end="", flush=True)
            response = chat(user_input, session_id)
            print(f"{response}\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Goodbye!\n")
            break
        except Exception as e:
            print(f"\n❌ Unexpected error: {e}\n")

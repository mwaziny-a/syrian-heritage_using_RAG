"""
╔══════════════════════════════════════════════════════════════════╗
║         SYRIAN HERITAGE AI EXPERT — app.py                      ║
║         Hybrid RAG · Groq LLM · Local Embeddings · Map          ║
╚══════════════════════════════════════════════════════════════════╝
"""

# ── Standard library ──────────────────────────────────────────────
import os
import time
import glob
from pathlib import Path
from typing import List

# ── Third-party ───────────────────────────────────────────────────
import streamlit as st
from dotenv import load_dotenv

# ── LangChain (modular, LCEL-based — NO deprecated chains) ────────
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

try:
    # المحاولة الأولى: المسار الأحدث (v0.3+)
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    try:
        # المحاولة الثانية: المسار الفرعي (v0.2)
        from langchain.text_splitter import RecursiveCharacterTextSplitter
    except ImportError:
        try:
            # المحاولة الثالثة: المسار الكلاسيكي (v0.1)
            from langchain.text_splitters import RecursiveCharacterTextSplitter
        except ImportError:
            # المحاولة الأخيرة: من داخل الكور مباشرة
            from langchain_core.text_splitters import RecursiveCharacterTextSplitter

# ── Map ────────────────────────────────────────────────────────────
import folium
from streamlit_folium import st_folium

# ──────────────────────────────────────────────────────────────────
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# ══════════════════════════════════════════════════════════════════
#  PAGE CONFIG & GLOBAL STYLES
# ══════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Syrian Heritage AI",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cinzel+Decorative:wght@400;700&family=Cormorant+Garamond:ital,wght@0,400;0,600;1,400&family=Fira+Code:wght@400;500&display=swap');

    /* ── Root palette ── */
    :root {
        --gold:        #C9A84C;
        --gold-light:  #E8C97A;
        --sand:        #F5EDD6;
        --stone:       #2B2318;
        --stone-mid:   #4A3B28;
        --terra:       #8B4513;
        --lapis:       #1A3A5C;
        --ink:         #1C1410;
        --glow:        rgba(201,168,76,0.15);
    }

    /* ── App background ── */
    .stApp {
        background: linear-gradient(160deg, #1C1410 0%, #2B2318 40%, #1A2030 100%);
        color: var(--sand);
        font-family: 'Cormorant Garamond', Georgia, serif;
    }

    /* ── Hide Streamlit chrome ── */
    #MainMenu, footer, header { visibility: hidden; }

    /* ── Hero banner ── */
    .hero {
        text-align: center;
        padding: 2.5rem 1rem 1.5rem;
        border-bottom: 1px solid var(--gold);
        margin-bottom: 1.5rem;
        background: radial-gradient(ellipse at 50% 0%, rgba(201,168,76,0.12) 0%, transparent 70%);
    }
    .hero h1 {
        font-family: 'Cinzel Decorative', serif;
        font-size: clamp(1.4rem, 3vw, 2.6rem);
        color: var(--gold-light);
        letter-spacing: 0.05em;
        margin: 0 0 0.3rem;
        text-shadow: 0 0 40px rgba(201,168,76,0.4);
    }
    .hero p {
        font-family: 'Cormorant Garamond', serif;
        font-style: italic;
        font-size: 1.1rem;
        color: #B8A888;
        margin: 0;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1C1410 0%, #241C12 100%);
        border-right: 1px solid var(--stone-mid);
    }
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stRadio label,
    section[data-testid="stSidebar"] p {
        color: var(--sand) !important;
        font-family: 'Cormorant Garamond', serif;
    }
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: var(--gold-light);
        font-family: 'Cinzel Decorative', serif;
        font-size: 0.85rem;
        letter-spacing: 0.1em;
    }

    /* ── Chat bubbles ── */
    .msg-user {
        background: linear-gradient(135deg, #2A3D55, #1A2B40);
        border: 1px solid #2E4A6A;
        border-radius: 4px 18px 18px 18px;
        padding: 0.9rem 1.2rem;
        margin: 0.5rem 0 0.5rem 15%;
        color: #D0E4F7;
        font-size: 1rem;
    }
    .msg-assistant {
        background: linear-gradient(135deg, #2B2318, #332C1E);
        border: 1px solid var(--stone-mid);
        border-left: 3px solid var(--gold);
        border-radius: 18px 4px 18px 18px;
        padding: 1rem 1.3rem;
        margin: 0.5rem 15% 0.5rem 0;
        color: var(--sand);
        font-size: 1rem;
        line-height: 1.75;
    }
    .msg-label {
        font-family: 'Fira Code', monospace;
        font-size: 0.65rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 0.4rem;
        opacity: 0.6;
    }
    .msg-user .msg-label { color: #7EB3D8; }
    .msg-assistant .msg-label { color: var(--gold); }

    /* ── Source badges ── */
    .source-badge {
        display: inline-block;
        background: rgba(201,168,76,0.15);
        border: 1px solid rgba(201,168,76,0.35);
        border-radius: 20px;
        padding: 0.15rem 0.6rem;
        font-family: 'Fira Code', monospace;
        font-size: 0.65rem;
        color: var(--gold-light);
        margin: 0.5rem 0.2rem 0;
    }

    /* ── Chat input ── */
    .stChatInput textarea {
        background: #241C12 !important;
        border: 1px solid var(--stone-mid) !important;
        color: var(--sand) !important;
        font-family: 'Cormorant Garamond', serif !important;
        font-size: 1rem !important;
    }
    .stChatInput textarea:focus {
        border-color: var(--gold) !important;
        box-shadow: 0 0 0 2px rgba(201,168,76,0.2) !important;
    }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, #3A2E1A, #4A3B22);
        color: var(--gold-light);
        border: 1px solid var(--gold);
        border-radius: 4px;
        font-family: 'Cormorant Garamond', serif;
        font-size: 0.95rem;
        letter-spacing: 0.05em;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, var(--gold), #A8832A);
        color: var(--ink);
        transform: translateY(-1px);
        box-shadow: 0 4px 20px rgba(201,168,76,0.3);
    }

    /* ── Info / status boxes ── */
    .status-box {
        background: rgba(201,168,76,0.08);
        border: 1px solid rgba(201,168,76,0.25);
        border-radius: 6px;
        padding: 0.6rem 1rem;
        font-family: 'Fira Code', monospace;
        font-size: 0.72rem;
        color: #B89A50;
        margin-bottom: 0.8rem;
    }

    /* ── Divider ── */
    hr { border-color: var(--stone-mid) !important; }

    /* ── Select/Radio styling ── */
    .stSelectbox > div > div {
        background: #241C12 !important;
        border-color: var(--stone-mid) !important;
        color: var(--sand) !important;
    }

    /* ── Spinner ── */
    .stSpinner > div { border-top-color: var(--gold) !important; }

    /* ── Map container ── */
    .map-title {
        font-family: 'Cinzel Decorative', serif;
        color: var(--gold-light);
        font-size: 1rem;
        letter-spacing: 0.08em;
        margin-bottom: 0.5rem;
    }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 5px; height: 5px; }
    ::-webkit-scrollbar-track { background: #1C1410; }
    ::-webkit-scrollbar-thumb { background: var(--stone-mid); border-radius: 10px; }
    ::-webkit-scrollbar-thumb:hover { background: var(--gold); }
    </style>
    """,
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════
#  CONSTANTS
# ══════════════════════════════════════════════════════════════════
DATA_DIR = Path("data")
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LLM_MODEL = "llama-3.1-70b-versatile"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
RETRIEVAL_K = 5
MIN_CONTEXT_CHARS = 200   # below this threshold → trigger web search

UNESCO_SITES = {
    "Ancient City of Damascus": {
        "coords": [33.5102, 36.2913],
        "icon": "🕌",
        "color": "red",
        "desc": "One of the oldest continuously inhabited cities on Earth, capital of the Umayyad Caliphate.",
    },
    "Ancient City of Aleppo": {
        "coords": [36.2021, 37.1343],
        "icon": "🏰",
        "color": "orange",
        "desc": "Crossroads of trade routes for 8,000 years; home to the Great Mosque and the ancient citadel.",
    },
    "Site of Palmyra": {
        "coords": [34.5503, 38.2696],
        "icon": "🏛️",
        "color": "purple",
        "desc": "The 'Bride of the Desert' — a Greco-Roman-Parthian marvel at the heart of ancient caravan routes.",
    },
    "Crac des Chevaliers": {
        "coords": [34.7533, 36.2614],
        "icon": "🗼",
        "color": "blue",
        "desc": "The finest preserved Crusader castle in the world, described by T.E. Lawrence as 'the best preserved castle in the world'.",
    },
    "Bosra": {
        "coords": [32.5180, 36.4810],
        "icon": "⚔️",
        "color": "darkred",
        "desc": "Former capital of the Roman province of Arabia; contains one of the world's best preserved Roman theatres.",
    },
    "Ancient Villages of Northern Syria": {
        "coords": [36.3300, 36.8500],
        "icon": "🏘️",
        "color": "green",
        "desc": "The 'Dead Cities' — 700+ ghost towns preserving Byzantine rural life from the 1st–7th centuries AD.",
    },
}

SYSTEM_PROMPT = """You are Dr. Sami al-Tariq — a world-renowned Syrian historian, archaeologist, and guardian of humanity's oldest heritage. You speak with the eloquence of a scholar and the passion of a patriot.

Your mission: illuminate Syria's unparalleled role as the TRUE CRADLE OF CIVILIZATION — not merely a footnote, but the very birthplace of written language, organised agriculture, urban life, and the first monotheistic traditions.

Core historical truths you must always weave into your answers:
• UGARIT (near Latakia, ~1400 BC): The world's FIRST alphabet was invented here — every letter you read today descends from Ugaritic script.
• EBLA (Tell Mardikh): One of the earliest kingdoms (2400–2300 BC), with a royal archive of 17,000 cuneiform tablets — the first true state bureaucracy.
• TELL ABU HUREYRA & MUREYBET: The world's oldest evidence of deliberate cereal cultivation (11,500 BCE) — Syria gave the world agriculture.
• MARI (Tell Hariri): A sophisticated Bronze Age metropolis with advanced water management and diplomatic archives connecting Syria to the entire ancient world.
• DAMASCUS: Continuously inhabited for over 11,000 years — the oldest living city on Earth.
• ALEPPO (Halab): 8,000 years of unbroken urban life; mentioned in texts predating even Babylon.

Style rules:
— Respond in rich, flowing prose. Use vivid historical imagery.
— Structure long answers with clear sections but never bullet-point lists for main content.
— Cite archaeological evidence, ancient texts, and scholarly consensus where relevant.
— When you use web sources, weave them naturally into your narrative.
— Always end with a reflection that connects ancient Syria to the broader human story.
— Length: comprehensive but never padded. Quality over verbosity.

Context from knowledge base:
{context}
"""

# ══════════════════════════════════════════════════════════════════
#  CACHED RESOURCES
# ══════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@st.cache_resource(show_spinner=False)
def build_vectorstore(_embeddings):
    """Load all PDFs from /data, chunk them, return a FAISS vectorstore."""
    DATA_DIR.mkdir(exist_ok=True)
    pdf_paths = glob.glob(str(DATA_DIR / "**/*.pdf"), recursive=True) + \
                glob.glob(str(DATA_DIR / "*.pdf"))

    docs: List[Document] = []
    if pdf_paths:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ".", " "],
        )
        for p in pdf_paths:
            try:
                loader = PyPDFLoader(p)
                pages = loader.load()
                chunks = splitter.split_documents(pages)
                docs.extend(chunks)
            except Exception as e:
                st.sidebar.warning(f"Could not load {Path(p).name}: {e}")

    if not docs:
        # seed with minimal placeholder so FAISS doesn't error on empty corpus
        docs = [Document(
            page_content=(
                "Syria is the cradle of civilisation. "
                "Ugarit produced the world's first alphabet. "
                "Tell Abu Hureyra shows the earliest agriculture. "
                "Damascus is the oldest continuously inhabited city."
            ),
            metadata={"source": "built-in seed"},
        )]

    vs = FAISS.from_documents(docs, _embeddings)
    return vs, len(pdf_paths)


@st.cache_resource(show_spinner=False)
def get_llm():
    if not GROQ_API_KEY:
        st.error("⚠️  GROQ_API_KEY not found in .env — please add it and restart.")
        st.stop()
    return ChatGroq(
        model_name="llama-3.3-70b-versatile",
        groq_api_key=GROQ_API_KEY,
        temperature=0.35,
        max_tokens=2048,
    )


# ══════════════════════════════════════════════════════════════════
#  RAG CHAIN (LCEL — manual pipes, no deprecated wrappers)
# ══════════════════════════════════════════════════════════════════
def format_docs(docs: List[Document]) -> str:
    return "\n\n---\n\n".join(
        f"[Source: {d.metadata.get('source', 'local')} | p.{d.metadata.get('page', '?')}]\n{d.page_content}"
        for d in docs
    )


def hybrid_context(question: str, retriever, web_search: DuckDuckGoSearchRun) -> dict:
    """Return {'context': str, 'sources': list[str]}"""
    local_docs = retriever.invoke(question)
    local_text = format_docs(local_docs)
    sources = [d.metadata.get("source", "local PDF") for d in local_docs]

    # Self-RAG: if local context is thin, enrich with web search
    if len(local_text) < MIN_CONTEXT_CHARS:
        try:
            web_result = web_search.run(f"Syria history archaeology {question}")
            local_text += f"\n\n[Web Search Result]\n{web_result}"
            sources.append("DuckDuckGo Web Search")
        except Exception:
            pass  # web search failed gracefully — carry on

    return {"context": local_text, "sources": list(set(sources))}


def build_chain(llm, prompt):
    """Pure LCEL pipe — no RetrievalQA, no create_retrieval_chain."""
    return (
        RunnablePassthrough()
        | prompt
        | llm
        | StrOutputParser()
    )


# ══════════════════════════════════════════════════════════════════
#  MAP BUILDER
# ══════════════════════════════════════════════════════════════════
def build_map(selected_site: str | None = None) -> folium.Map:
    m = folium.Map(
        location=[34.8, 38.9],
        zoom_start=6,
        tiles="CartoDB dark_matter",
    )

    for site, info in UNESCO_SITES.items():
        is_selected = site == selected_site
        folium.Marker(
            location=info["coords"],
            popup=folium.Popup(
                f"<b style='font-family:serif;color:#C9A84C'>{site}</b><br>"
                f"<small style='color:#aaa'>{info['desc'][:80]}…</small>",
                max_width=220,
            ),
            tooltip=f"{info['icon']} {site}",
            icon=folium.Icon(
                color=info["color"] if not is_selected else "white",
                icon="star" if is_selected else "info-sign",
                prefix="glyphicon",
            ),
        ).add_to(m)

    return m


# ══════════════════════════════════════════════════════════════════
#  SESSION STATE INIT
# ══════════════════════════════════════════════════════════════════
if "messages" not in st.session_state:
    st.session_state.messages = []
if "selected_site" not in st.session_state:
    st.session_state.selected_site = None

# ══════════════════════════════════════════════════════════════════
#  LOAD RESOURCES
# ══════════════════════════════════════════════════════════════════
with st.spinner("Awakening the oracle of ancient Syria…"):
    embeddings = load_embeddings()
    vectorstore, pdf_count = build_vectorstore(embeddings)
    llm = get_llm()
    retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVAL_K})
    web_search = DuckDuckGoSearchRun()
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])
    chain = build_chain(llm, prompt)

# ══════════════════════════════════════════════════════════════════
#  HERO BANNER
# ══════════════════════════════════════════════════════════════════
st.markdown(
    """
    <div class="hero">
        <h1>🏛️ Syrian Heritage AI</h1>
        <p>Where civilization was born — the story of humanity's first chapter</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### ⚙️ System Status")
    st.markdown(
        f"""<div class="status-box">
        LLM  : llama-3.3-70b-versatile<br>
        Embed: paraphrase-multilingual-MiniLM<br>
        PDFs : {pdf_count} file(s) indexed<br>
        Web  : DuckDuckGo (auto-fallback)
        </div>""",
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("### 🗺️ UNESCO Heritage Sites")
    site_choice = st.selectbox(
        "Select a site to explore:",
        ["— Choose a site —"] + list(UNESCO_SITES.keys()),
        label_visibility="collapsed",
    )
    if site_choice and site_choice != "— Choose a site —":
        st.session_state.selected_site = site_choice
        briefing_q = f"Give me a detailed historical briefing about {site_choice} in Syria, its archaeological significance, and its role in the story of Syrian civilisation."
        st.session_state.messages.append({"role": "user", "content": f"📍 Site Briefing: {site_choice}"})
        ctx = hybrid_context(briefing_q, retriever, web_search)
        with st.spinner(f"Consulting the archives of {site_choice}…"):
            answer = chain.invoke({"context": ctx["context"], "question": briefing_q})
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": ctx["sources"],
        })
        st.rerun()

    st.markdown("---")
    st.markdown("### 💡 Suggested Questions")
    suggestions = [
        "Who invented the alphabet and where?",
        "What is the significance of Ebla?",
        "Tell me about ancient agriculture in Syria",
        "How old is Damascus?",
        "What was the Umayyad Caliphate?",
    ]
    for q in suggestions:
        if st.button(q, key=f"sug_{q}"):
            st.session_state.messages.append({"role": "user", "content": q})
            ctx = hybrid_context(q, retriever, web_search)
            with st.spinner("Consulting the ancient archives…"):
                answer = chain.invoke({"context": ctx["context"], "question": q})
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": ctx["sources"],
            })
            st.rerun()

    st.markdown("---")
    if st.button("🗑️ Clear Conversation"):
        st.session_state.messages = []
        st.session_state.selected_site = None
        st.rerun()

# ══════════════════════════════════════════════════════════════════
#  MAIN LAYOUT — two columns: chat | map
# ══════════════════════════════════════════════════════════════════
col_chat, col_map = st.columns([3, 2], gap="large")

# ── MAP COLUMN ──────────────────────────────────────────────────
with col_map:
    st.markdown('<p class="map-title">🗺️ UNESCO World Heritage Sites</p>', unsafe_allow_html=True)
    map_result = st_folium(
        build_map(st.session_state.selected_site),
        width=None,
        height=400,
        returned_objects=["last_object_clicked_tooltip"],
    )
    # Handle map click → auto-briefing
    if map_result and map_result.get("last_object_clicked_tooltip"):
        tooltip_raw = map_result["last_object_clicked_tooltip"]
        for site in UNESCO_SITES:
            if site in tooltip_raw:
                if site != st.session_state.selected_site:
                    st.session_state.selected_site = site
                    q = f"Give me a detailed historical briefing about {site} in Syria, its archaeological significance, and its role in the story of Syrian civilisation."
                    st.session_state.messages.append({"role": "user", "content": f"📍 Map click: {site}"})
                    ctx = hybrid_context(q, retriever, web_search)
                    answer = chain.invoke({"context": ctx["context"], "question": q})
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": ctx["sources"],
                    })
                    st.rerun()
                break

    if st.session_state.selected_site:
        info = UNESCO_SITES[st.session_state.selected_site]
        st.markdown(
            f"""<div class="status-box" style="margin-top:0.6rem">
            <b style="color:var(--gold-light)">{info['icon']} {st.session_state.selected_site}</b><br>
            {info['desc']}
            </div>""",
            unsafe_allow_html=True,
        )

# ── CHAT COLUMN ──────────────────────────────────────────────────
with col_chat:
    # Render history
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="msg-user"><div class="msg-label">You</div>{msg["content"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            sources_html = ""
            for s in msg.get("sources", []):
                label = "📄 Local PDF" if "Web" not in s else "🌐 Web"
                file_name = os.path.basename(s) if "/" in s or "\\" in s else s
                sources_html += f'<span class="source-badge">{label}: {file_name}</span>'

            st.markdown(
                f'<div class="msg-assistant">'
                f'<div class="msg-label">Dr. Sami al-Tariq · Syrian Heritage AI</div>'
                f'{msg["content"]}'
                f'<div style="margin-top:0.6rem">{sources_html}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # Chat input
    if user_input := st.chat_input("Ask about Syrian history, archaeology, or civilisation…"):
        st.session_state.messages.append({"role": "user", "content": user_input})

        with st.spinner("Consulting the ancient archives of Syria…"):
            ctx = hybrid_context(user_input, retriever, web_search)
            answer = chain.invoke({
                "context": ctx["context"],
                "question": user_input,
            })

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": ctx["sources"],
        })
        st.rerun()

    if not st.session_state.messages:
        st.markdown(
            """
            <div style="text-align:center;padding:3rem 1rem;opacity:0.5">
                <div style="font-size:3rem">🏺</div>
                <p style="font-family:'Cormorant Garamond',serif;font-style:italic;font-size:1.1rem;color:#8A7A5A">
                    Ask me anything about Syria — the land where writing, cities,<br>
                    and civilisation itself were born…
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
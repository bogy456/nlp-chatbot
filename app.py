"""Streamlit web interface for the Smart Knowledge Assistant.  Run:  streamlit run app.py"""
import streamlit as st

from chatbot import ChatBot, ConversationState, evaluate, SPACY_NLP, HAS_NLTK, llm_status
import os

st.set_page_config(page_title="Smart Knowledge Assistant", page_icon="🤖", layout="wide")


@st.cache_resource(show_spinner="Training the NLP models...")
def load_bot() -> ChatBot:
    return ChatBot()          # the models are shared, the conversation state is per user


bot = load_bot()

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content":
        "Hello! 👋 I'm the **Smart Knowledge Assistant**. Ask me about anything: facts, weather, maths, "
        "NLP concepts... in English or Arabic (العربية)."}]
    st.session_state.state = ConversationState()
    st.session_state.last = None

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("🤖 Smart Knowledge Assistant")
    st.caption("NLP project · intent classification · NER · sentiment · Wikipedia · weather API")

    with st.expander("🔑 AI model (for code, quizzes, any question)", expanded=not llm_status()):
        st.caption("Wikipedia can't solve code or quizzes. Add a FREE key from console.groq.com/keys "
                   "(no credit card) so the bot can use a language model.")
        provider = st.selectbox("Provider", ["Groq (free)", "Gemini (free)", "OpenAI", "Anthropic"])
        key = st.text_input("API key", type="password", placeholder="paste your key here")
        if key:
            var = {"Groq": "GROQ_API_KEY", "Gemini": "GEMINI_API_KEY", "OpenAI": "OPENAI_API_KEY",
                   "Anthropic": "ANTHROPIC_API_KEY"}[provider.split()[0]]
            for v in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
                os.environ.pop(v, None)
            os.environ[var] = key.strip()
        st.write("Status: " + (f"✅ {llm_status()}" if llm_status() else "❌ not connected"))

    st.subheader("Try these")
    examples = ["Who is Albert Einstein?", "Where was he born?", "Tell me more",
                "What's the weather in Cairo?", "What about London?", "What is 25 * 4 + 10?",
                "What is TF-IDF?", "How does this chatbot work?", "ما هو الذكاء الاصطناعي؟",
                "الطقس في القاهرة", "Write a Python function to reverse a string", "Tell me a joke", "I feel sad today"]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state.queued = ex

    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        for key in ("messages", "state", "last"):
            st.session_state.pop(key, None)
        st.rerun()
    if st.button("📊 Evaluate intent classifier", use_container_width=True):
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            evaluate(bot)
        st.code(buf.getvalue())

    st.caption(f"spaCy NER: {'on' if SPACY_NLP else 'fallback'} · NLTK: {'on' if HAS_NLTK else 'off'} · "
               f"LLM: {llm_status() or 'off'}")

# ------------------------------------------------------------------ chat logic (before drawing)
user_text = st.chat_input("Ask me anything...")
if not user_text and "queued" in st.session_state:
    user_text = st.session_state.pop("queued")

if user_text:
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.spinner("Thinking..."):
        reply = bot.respond(user_text, st.session_state.state)
    st.session_state.messages.append({"role": "assistant", "content": reply.text})
    st.session_state.last = reply

# ------------------------------------------------------------------ layout
chat_col, nlp_col = st.columns([3, 2])

with chat_col:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

with nlp_col:
    st.subheader("🔍 NLP pipeline inspector")
    last = st.session_state.last
    if not last:
        st.info("Send a message to see how the bot analysed it, step by step.")
    else:
        a = last.analysis
        c1, c2 = st.columns(2)
        c1.metric("Intent", last.intent)
        c2.metric("Confidence", f"{last.confidence:.0%}")
        st.write(f"**Answer source:** {last.source}")
        st.write(f"**1. Language:** {a.get('language')}")
        st.write(f"**2. Tokens:** {a.get('tokens')}")
        st.write(f"**3. Without stop words:** {a.get('without_stopwords')}")
        st.write(f"**4. Lemmas:** {a.get('lemmas')}")
        st.write(f"**5. POS tags:** {a.get('pos_tags') or 'install spaCy or NLTK tagger'}")
        st.write(f"**6. Named entities:** {a.get('entities') or 'none'}")
        st.write(f"**7. Sentiment:** {a.get('sentiment')}")

import streamlit as st
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# =============================
# BACKGROUND + STYLING
# =============================
def set_background(image_url):
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image:
                linear-gradient(rgba(0,0,0,0.75), rgba(0,0,0,0.85)),
                url("{image_url}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}

        .glass {{
            background: rgba(20,20,20,0.85);
            padding: 25px;
            border-radius: 18px;
            border: 1px solid rgba(255,255,255,0.08);
            box-shadow: 0 20px 40px rgba(0,0,0,0.6);
        }}

        h1, h2, h3, h4, p, label {{
            color: white !important;
        }}

        .stTextArea textarea {{
            background-color: rgba(22, 22, 24, 0.95) !important;
            color: #ffffff !important;
            border-radius: 10px !important;
        }}

        .stButton>button {{
            background: linear-gradient(90deg, #ff4b4b, #ff7b7b);
            color: #ffffff;
            border-radius: 999px;
            padding: 0.5rem 1.5rem;
            border: none;
            font-weight: 600;
        }}

        .response-box {{
            background-color: rgba(30, 30, 32, 0.98);
            padding: 18px 20px;
            border-radius: 12px;
            border: 1px solid rgba(255,255,255,0.1);
            color: #e5e5e5;
            font-size: 0.96rem;
            line-height: 1.6;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

background_url = "https://images.unsplash.com/photo-1504384308090-c894fdcc538d?q=80&w=1920"
set_background(background_url)

# =============================
# ENVIRONMENT VARIABLES (SAFE)
# =============================
openai_api_key = os.getenv("OPENAI_API_KEY")
langchain_api_key = os.getenv("LANGCHAIN_API_KEY")

# LangSmith tracing
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "OpenAI InsightOps"

# =============================
# PROMPT + LLM CHAIN
# =============================
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an advanced reasoning assistant used inside an MLOps platform. "
            "Explain answers step-by-step in a clear and logical way."
        ),
        ("user", "Question: {question}")
    ]
)

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    api_key= openai_api_key
)

chain = prompt | llm | StrOutputParser()

# =============================
# UI LAYOUT
# =============================
st.title("🧠 OpenAI InsightOps")
st.subheader("LLM Reasoning • LangSmith Tracing • MLOps Evaluation")

left, right = st.columns(2)

with left:
    st.markdown("<div class='glass'>", unsafe_allow_html=True)
    st.header("✍️ Input")
    user_input = st.text_area(
        "Enter your question:",
        height=350,
        placeholder="Write your test case here..."
    )
    run_button = st.button("🚀 Run Model")
    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown("<div class='glass'>", unsafe_allow_html=True)
    st.header("📤 Output")

    if run_button:
        if not user_input.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Model thinking..."):
                response = chain.invoke({"question": user_input})
            st.markdown(
                f"<div class='response-box'>{response}</div>",
                unsafe_allow_html=True
            )
    else:
        st.info("Response will appear here.")

    st.markdown("</div>", unsafe_allow_html=True)

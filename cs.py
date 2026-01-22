import streamlit as st
from snowflake.snowpark import Session
from snowflake.snowpark.context import get_active_session
import pandas as pd

# ========================================================
# SETTINGS
# ========================================================
# Ensure this matches your Database.Schema.Table in Snowflake
CS_TABLE_PATH = "CS.CS_SCHEMA.CS_TABLE"

@st.cache_resource
def init_connection():
    """Handles connection for both Internal Snowflake and Public Streamlit Cloud."""
    try:
        # Works when running natively inside Snowflake
        return get_active_session()
    except Exception:
        # Works when running on the Public Web using Streamlit Secrets
        return Session.builder.configs(st.secrets["snowflake"]).create()

session = init_connection()

# ========================================================
# APP HEADER
# ========================================================
st.set_page_config(page_title="CS AI Assistant", layout="centered")
st.title("💻 CS Department – AI Academic Assistant")
st.markdown("---")
st.caption("Using Snowflake Cortex & RAG for Real-Time Academic Support")

# ========================================================
# SEMANTIC RETRIEVAL (RAG ENGINE)
# ========================================================
def retrieve_context(user_input: str, top_k: int = 3) -> pd.DataFrame:
    """Uses 1024-dimension embeddings to search the 1,905 records."""
    safe_input = user_input.replace("'", "''")

    # We use multilingual-e5-large to match your database sync
    sql = f"""
        WITH q AS (
            SELECT SNOWFLAKE.CORTEX.EMBED_TEXT_1024(
                'multilingual-e5-large', 
                '{safe_input}'
            ) AS emb
        )
        SELECT
            QUESTION,
            ANSWER,
            VECTOR_COSINE_SIMILARITY(QUESTION_EMBED, q.emb) AS score
        FROM {CS_TABLE_PATH}, q
        ORDER BY score DESC
        LIMIT {top_k}
    """
    return session.sql(sql).to_pandas()

# ========================================================
# PROMPT BUILDER
# ========================================================
def build_prompt(context_df: pd.DataFrame, user_question: str) -> str:
    """Gives the AI the specific facts from your CSV files."""
    if context_df.empty:
        context_text = "No relevant department records were found."
    else:
        context_text = "\n\n".join(
            f"Fact {i+1}: {row['ANSWER']}"
            for i, row in context_df.iterrows()
        )

    return f"""
    You are a professional AI Assistant for the University Computer Science Department.
    Answer the student question using ONLY the official department facts provided below.
    If the answer is not in the facts, politely tell the student to contact the department office.

    DEPARTMENT FACTS:
    {context_text}

    STUDENT QUESTION:
    {user_question}
    """

# ========================================================
# CHAT INTERFACE
# ========================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

# Show previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User Input
if prompt := st.chat_input("Ask a question about the CS Department..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching department database..."):
            try:
                # 1. RETRIEVAL
                context_df = retrieve_context(prompt)
                
                # 2. AUGMENTATION
                ai_prompt = build_prompt(context_df, prompt).replace("'", "''")

                # 3. GENERATION
                query = f"SELECT SNOWFLAKE.CORTEX.COMPLETE('mistral-large2', '{ai_prompt}') AS RESPONSE"
                result = session.sql(query).collect()
                response = result[0]["RESPONSE"]

                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})

            except Exception as e:
                st.error(f"System Error: {e}")

"""
Streamlit frontend for the Agentic RAG system.
"""

import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Agentic RAG", page_icon="🤖", layout="wide")

st.title("🤖 Agentic RAG - Document Q&A")
st.markdown("Ask questions about your documents and get grounded answers with self-correction.")

question = st.text_input("Enter your question:", placeholder="What is the main argument in the essay?")

if st.button("Ask", type="primary"):
    if question.strip():
        with st.spinner("Processing your question... (this may take up to 3 minutes with retries)"):
            try:
                response = requests.post(
                    f"{API_URL}/ask",
                    json={"question": question},
                    timeout=180
                )

                if response.status_code == 200:
                    data = response.json()

                    st.success("Answer:")
                    st.write(data["answer"])

                    with st.expander("View Details"):
                        st.write(f"**Retry Count:** {data['retry_count']}")
                        st.write(f"**Relevance Score:** {data['relevance_score']:.2f}")
                else:
                    st.error(f"Error: {response.json().get('detail', 'Unknown error')}")
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to the backend API. Make sure the FastAPI server is running on port 8000.")
            except requests.exceptions.Timeout:
                st.error("Request timed out. The agent workflow is taking too long. Try a simpler question or check the backend logs.")
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")
    else:
        st.warning("Please enter a question.")

st.sidebar.header("About")
st.sidebar.info(
    """
    This is an Agentic RAG system that:
    - Retrieves relevant documents
    - Grades relevance and retries if needed
    - Generates answers from documents
    - Checks for hallucinations
    - Self-corrects instead of making things up
    """
)

st.sidebar.header("Instructions")
st.sidebar.markdown(
    """
    1. Make sure you have indexed documents:
       ```bash
       python retriever/vectorstore.py --docs data/documents/
       ```

    2. Start the FastAPI backend:
       ```bash
       uvicorn main:app --reload --port 8000
       ```

    3. Run this Streamlit app:
       ```bash
       streamlit run frontend/app.py
       ```
    """
)

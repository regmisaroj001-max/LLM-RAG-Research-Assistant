import streamlit as st
import os

from rag_pipeline import ask_question


# ==========================================
# PAGE TITLE
# ==========================================

st.title("LLM + RAG Research Assistant")


# ==========================================
# PDF UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload a PDF",
    type="pdf"
)


# ==========================================
# QUESTION INPUT
# ==========================================

query = st.text_input(
    "Ask a question about the PDF"
)


# ==========================================
# GENERATE ANSWER
# ==========================================

if st.button("Generate Answer"):

    if uploaded_file is not None and query != "":

        # ----------------------------------
        # SAVE PDF LOCALLY
        # ----------------------------------

        os.makedirs("data", exist_ok=True)

        file_path = os.path.join(
            "data",
            uploaded_file.name
        )

        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())


        # ----------------------------------
        # RUN RAG PIPELINE
        # ----------------------------------

        with st.spinner("Generating answer..."):

            answer = ask_question(
                file_path,
                query
            )


        # ----------------------------------
        # DISPLAY ANSWER
        # ----------------------------------

        st.subheader("Answer")

        st.write(answer)

    else:

        st.warning(
            "Please upload a PDF and enter a question."
        )
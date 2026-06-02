import streamlit as st
import os

from rag_pipeline import ask_question


st.title("LLM + RAG Research Assistant")


uploaded_file = st.file_uploader(
    "Upload a PDF",
    type="pdf"
)



query = st.text_input(
    "Ask a question about the PDF"
)



if st.button("Generate Answer"):

    if uploaded_file is not None and query != "":

        

        os.makedirs("data", exist_ok=True)

        file_path = os.path.join(
            "data",
            uploaded_file.name
        )

        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())


        

        with st.spinner("Generating answer..."):

            answer = ask_question(
                file_path,
                query
            )


       

        st.subheader("Answer")

        st.write(answer)

    else:

        st.warning(
            "Please upload a PDF and enter a question."
        )
import ollama

from retrieval_test import  (
    extract_text_from_pdf,
    chunk_text,
    create_embeddings,
    create_vector_store,
    retrieve_chunks
)


# ==========================================
# MAIN RAG FUNCTION
# ==========================================

def ask_question(pdf_path, query):

    print("\nProcessing PDF...")

    # --------------------------------------
    # STEP 1: EXTRACT TEXT
    # --------------------------------------

    text = extract_text_from_pdf(pdf_path)

    print("Text extraction complete.")


    # --------------------------------------
    # STEP 2: CHUNK TEXT
    # --------------------------------------

    chunks = chunk_text(text)

    print(f"Created {len(chunks)} chunks.")


    # --------------------------------------
    # STEP 3: CREATE EMBEDDINGS
    # --------------------------------------

    embeddings = create_embeddings(chunks)

    print("Embeddings generated.")


    # --------------------------------------
    # STEP 4: CREATE VECTOR STORE
    # --------------------------------------

    collection = create_vector_store(
        chunks,
        embeddings
    )

    print("Vector database created.")


    # --------------------------------------
    # STEP 5: RETRIEVE RELEVANT CHUNKS
    # --------------------------------------

    retrieved_chunks = retrieve_chunks(
        collection,
        query
    )

    print("Relevant chunks retrieved.")


    # --------------------------------------
    # STEP 6: BUILD CONTEXT
    # --------------------------------------

    context = "\n\n".join(retrieved_chunks)


    # --------------------------------------
    # STEP 7: CREATE PROMPT
    # --------------------------------------

    prompt = f"""
You are a research assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say that the information is not available.

Context:
{context}

Question:
{query}
"""


    # --------------------------------------
    # STEP 8: SEND TO LLAMA 3
    # --------------------------------------

    print("Generating answer with Llama 3...")

    response = ollama.chat(
        model='llama3',
        messages=[
            {
                'role': 'user',
                'content': prompt
            }
        ]
    )


    # --------------------------------------
    # STEP 9: RETURN FINAL ANSWER
    # --------------------------------------

    final_answer = response['message']['content']

    return final_answer


# ==========================================
# TESTING THE PIPELINE
# ==========================================

if __name__ == "__main__":

    pdf_path = "data/sample.pdf"

    query = input("\nAsk your question: ")

    answer = ask_question(
        pdf_path,
        query
    )

    print("\n===================================")
    print("FINAL ANSWER")
    print("===================================\n")

    print(answer)
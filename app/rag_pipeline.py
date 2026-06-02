import ollama

from retrieval_test import  (
    extract_text_from_pdf,
    chunk_text,
    create_embeddings,
    create_vector_store,
    retrieve_chunks
)



def ask_question(pdf_path, query):

    print("\nProcessing PDF...")

    text = extract_text_from_pdf(pdf_path)

    print("Text extraction complete.")



    chunks = chunk_text(text)

    print(f"Created {len(chunks)} chunks.")


    embeddings = create_embeddings(chunks)

    print("Embeddings generated.")


    

    collection = create_vector_store(
        chunks,
        embeddings
    )

    print("Vector database created.")


    

    retrieved_chunks = retrieve_chunks(
        collection,
        query
    )

    print("Relevant chunks retrieved.")


    context = "\n\n".join(retrieved_chunks)


  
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




if __name__ == "__main__":

    pdf_path = "data/sample.pdf"

    query = input("\nAsk your question: ")

    answer = ask_question(
        pdf_path,
        query
    )

    print()
    print("FINAL ANSWER")
    print()

    print(answer)
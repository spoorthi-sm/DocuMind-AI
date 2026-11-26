import os
import time
import numpy as np
import streamlit as st
import pymupdf as fitz
import re
import io

from dotenv import load_dotenv
from google import genai
from google.genai import types

from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load environment variables
load_dotenv()

# Get Google API key
API_KEY = os.getenv("GEMINI_API_KEY")

# Check API key
if not API_KEY:
    raise ValueError("Gemini API key not found!")

# Connect to Gemini API
client = genai.Client(api_key=API_KEY)
LLM_MODEL = "gemini-3.5-flash-lite"


def extract_text(file):
    filename = file.name.lower()

    if filename.endswith(".pdf"):
        pdf = fitz.open(
            stream=file.getvalue(),
            filetype="pdf"
        )

        pages = []

        for page_number, page in enumerate(pdf, start=1):
            page_text = page.get_text("text")

            if page_text.strip():
                pages.append(
                    f"[PAGE {page_number}]\n{page_text}"
                )

        pdf.close()

        return "\n".join(pages)

    elif filename.endswith(".docx"):
        document = Document(file)

        return "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        )

    elif filename.endswith(".txt"):
        return file.getvalue().decode("utf-8-sig")

    else:
        raise ValueError("Unsupported file format!")



def split_into_chunks(text, chunk_size=350, overlap=50):

    chunks = []

    pages = re.split(r"\[PAGE (\d+)\]\n", text)

    if len(pages) > 1:

        for i in range(1, len(pages), 2):

            page_number = pages[i]
            page_text = pages[i + 1]

            words = page_text.split()
            start = 0

            while start < len(words):

                end = min(start + chunk_size, len(words))

                chunk = " ".join(words[start:end])

                chunks.append(
                    f"[PAGE {page_number}]\n{chunk}"
                )

                if end == len(words):
                    break

                start = end - overlap

    else:

        words = text.split()
        start = 0

        while start < len(words):

            end = min(start + chunk_size, len(words))

            chunks.append(" ".join(words[start:end]))

            if end == len(words):
                break

            start = end - overlap

    return chunks


# Process document using TF-IDF

@st.cache_resource(show_spinner="Processing document...")
def process_document(file_bytes, filename):

    if filename.lower().endswith(".pdf"):

        pdf = fitz.open(
            stream=file_bytes,
            filetype="pdf"
        )

        pages = []

        for page_number, page in enumerate(pdf, start=1):

            page_text = page.get_text("text")

            if page_text.strip():
                pages.append(
                    f"[PAGE {page_number}]\n{page_text}"
                )

        pdf.close()

        text = "\n".join(pages)

    elif filename.lower().endswith(".docx"):

        document = Document(io.BytesIO(file_bytes))

        text = "\n".join(
            p.text for p in document.paragraphs
            if p.text.strip()
        )

    elif filename.lower().endswith(".txt"):

        text = file_bytes.decode("utf-8-sig")

    else:
        raise ValueError("Unsupported file format!")

    if not text.strip():
        raise ValueError("No readable text found.")

    # Divide document into chunks
    chunks = split_into_chunks(text)

    if not chunks:
        raise ValueError("No text chunks were generated.")

    # Create TF-IDF vectors
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=50000,
        ngram_range=(1, 2)
    )

    document_matrix = vectorizer.fit_transform(chunks)

    return vectorizer, document_matrix, chunks


# Retrieve relevant paragraphs

def retrieve_paragraphs(question, vectorizer, document_matrix, chunks):

    # Convert question into a TF-IDF vector
    question_vector = vectorizer.transform([question])

    # Calculate cosine similarity
    scores = cosine_similarity(
        question_vector,
        document_matrix
    ).flatten()

    # Retrieve the top 3 paragraphs
    top_indices = np.argsort(scores)[::-1][:3]

    results = []

    for idx in top_indices:

        if scores[idx] > 0:

            results.append({
                "paragraph": chunks[idx],
                "score": float(scores[idx])
            })

    return results


    

def generate_answer(question, retrieved_results):

    context = "\n\n".join(

        result["paragraph"]

        for result in retrieved_results

    )

    prompt = f"""

You are a document-based question answering assistant.

Answer the question using ONLY the retrieved context.

Rules:

1. Do not use outside knowledge.
2. Do not invent facts.
3. Do not make unsupported assumptions.
4. If the answer is unavailable, say:
   "The document does not contain sufficient information."
5. Give a clear and concise answer.

RETRIEVED CONTEXT:

{context}

QUESTION:

{question}

ANSWER:

"""

    response = client.models.generate_content(

        model=LLM_MODEL,

        contents=prompt,

        config=types.GenerateContentConfig(

            temperature=0.1

        )

    )

    return response.text

# Application configuration

st.set_page_config(

    page_title="DocuMind AI",

    page_icon="📚",

    layout="wide"

)


st.title("📚 DocuMind AI")

st.write(
    "Upload a document and ask questions "
    "to retrieve answers from its content."
)


# Document upload

uploaded_file = st.file_uploader(

    "Upload your document",

    type=["pdf", "docx", "txt"]

)


# Process document

if uploaded_file:

    if st.button("Process Document"):

        with st.spinner("Processing document..."):

            try:

                file_bytes = uploaded_file.getvalue()

                vectorizer, document_matrix, chunks = process_document(
                    file_bytes,
                    uploaded_file.name
                )

                st.session_state.vectorizer = vectorizer
                st.session_state.document_matrix = document_matrix
                st.session_state.chunks = chunks
                st.session_state.processed = True

                st.success("Document processed successfully!")

                st.write("Total chunks:", len(chunks))

            except Exception as e:

                st.error(f"Processing failed: {e}")

# Question answering

if st.session_state.get("processed", False):

    question = st.text_input(

        "Enter your question"

    )

    if st.button("Generate Answer"):

        if question.strip():

            with st.spinner("Searching document..."):

                results = retrieve_paragraphs(

                    question,

                    st.session_state.vectorizer,

                    st.session_state.document_matrix,

                    st.session_state.chunks

                )

                st.subheader("1. Question")

                st.write(question)

                st.subheader("2. Retrieved Paragraphs")

                for i, result in enumerate(results):

                    st.write(
                        f"**Paragraph {i + 1}**"
                    )

                    st.write(result["paragraph"])

                    st.caption(
                        f"TF-IDF Similarity Score: {result['score']:.4f}"
                    )

                st.subheader("3. Generated Answer")

                answer = generate_answer(

                    question,

                    results

                )

                st.success(answer)

                
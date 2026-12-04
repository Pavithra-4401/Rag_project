
import streamlit as st
import ollama
import fitz
import easyocr
import numpy as np
import os

# --------------------------------
# 1. Streamlit configuration
# --------------------------------

st.set_page_config(
    page_title="Bank Statement AI Chatbot",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Bank Statement")
st.write("Ask questions about your bank statement.")

PDF_PATH = r"E:\RAG_Project\Document\Banking\Bank_statement.pdf"


# --------------------------------
# 2. Initialize EasyOCR
# --------------------------------

@st.cache_resource
def get_ocr_reader():
    return easyocr.Reader(['en'], gpu=False)


# --------------------------------
# 3. Read scanned PDF using OCR
# --------------------------------

@st.cache_data
def load_pdf_with_ocr(path):

    pdf = fitz.open(path)
    pages = []

    reader = get_ocr_reader()

    for page_number, page in enumerate(pdf, start=1):

        st.write(f"Reading PDF page {page_number}...")

        # Convert PDF page into image
        pix = page.get_pixmap(
            matrix=fitz.Matrix(2, 2),
            alpha=False
        )

        image = np.frombuffer(
            pix.samples,
            dtype=np.uint8
        ).reshape(
            pix.height,
            pix.width,
            pix.n
        )

        # Extract text using EasyOCR
        extracted = reader.readtext(
            image,
            detail=0,
            paragraph=True
        )

        page_text = "\n".join(extracted)

        if page_text.strip():
            pages.append({
                "page": page_number,
                "text": page_text
            })

    pdf.close()

    return pages


# --------------------------------
# 4. Search relevant PDF pages
# --------------------------------

def search_pdf(question, pages):

    question_words = set(question.lower().split())

    results = []

    for page in pages:

        page_text = page["text"].lower()

        score = sum(
            1 for word in question_words
            if len(word) > 2 and word in page_text
        )

        if score > 0:
            results.append((score, page))

    results.sort(
        key=lambda x: x[0],
        reverse=True
    )

    selected = results[:10]

    context = ""

    for score, page in selected:

        context += (
            f"\nPDF Page {page['page']}:\n"
            f"{page['text']}\n"
        )

    source_pages = [
        page["page"] for score, page in selected
    ]

    return context, source_pages


# --------------------------------
# 5. Check PDF
# --------------------------------

if not os.path.exists(PDF_PATH):

    st.error(f"PDF not found: {PDF_PATH}")
    st.stop()


# --------------------------------
# 6. Extract PDF text
# --------------------------------

if "pdf_pages" not in st.session_state:

    with st.spinner(
        "Reading your bank statement using OCR..."
    ):

        try:
            st.session_state.pdf_pages = load_pdf_with_ocr(
                PDF_PATH
            )

        except Exception as e:
            st.error(f"OCR Error: {e}")
            st.stop()


pages = st.session_state.pdf_pages

if not pages:

    st.error("No text extracted from the PDF.")
    st.stop()

st.success(
    f"Bank statement loaded: {len(pages)} pages"
)


# --------------------------------
# 7. Show extracted text preview
# --------------------------------

with st.expander("View extracted PDF text"):

    for page in pages:

        st.markdown(
            f"**PDF Page {page['page']}**"
        )

        st.text(page["text"][:3000])


# --------------------------------
# 8. Chat history
# --------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# --------------------------------
# 9. Chat input
# --------------------------------

question = st.chat_input(
    "Ask about credit, debit, balance or transactions..."
)


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.write(question)


    with st.chat_message("assistant"):

        with st.spinner("Searching bank statement..."):

            context, source_pages = search_pdf(
                question,
                pages
            )

            if not context:

                answer = (
                    "I couldn't find matching information "
                    "in the extracted PDF text."
                )

            else:

                try:

                    response = ollama.chat(

                        model="llama3.2",

                        messages=[

                            {
                                "role": "system",

                                "content": """
You are a bank statement analysis assistant.

Answer only using the supplied bank statement.

Rules:
1. Never invent transaction amounts.
2. Preserve exact dates and amounts.
3. Clearly distinguish credit and debit.
4. Do not count opening or closing balances as transactions.
5. If information is missing, say so.
6. Mention the PDF page numbers.
7. Do not guess unclear OCR text.
8. Do not claim a total is exact unless all relevant
   transactions have been provided and checked.
"""
                            },

                            {
                                "role": "user",

                                "content": (
                                    f"Bank statement:\n{context}\n\n"
                                    f"Question: {question}"
                                )
                            }

                        ]
                    )

                    answer = response[
                        "message"
                    ]["content"]

                    answer += (
                        "\n\n**PDF pages checked:** "
                        + ", ".join(
                            map(str, source_pages)
                        )
                    )

                except Exception as e:

                    answer = f"Ollama Error: {e}"


            st.markdown(answer)


    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })

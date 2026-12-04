
import os
from pypdf import PdfReader
import chromadb

# 1. Folder configuration

BANK_FOLDER = "document\Banking"


DB_FOLDER = "chroma_db"


# 2. Initialize ChromaDB

client = chromadb.PersistentClient(
    path=DB_FOLDER
)

bank_collection = client.get_or_create_collection(
    name="Banking_docs"
)




# 3. Read PDF document

def read_pdf(pdf_path):

    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


# 4. Split text into chunks

def split_text(text, chunk_size=500, overlap=100):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# 5. PDF ingestion function

def ingest_pdf(folder, collection, domain):

    if not os.path.exists(folder):
        print(f"Folder not found: {folder}")
        return

    pdf_files = [
        file for file in os.listdir(folder)
        if file.lower().endswith(".pdf")
    ]

    for file in pdf_files:

        pdf_path = os.path.join(folder, file)

        print(f"Reading PDF: {file}")

        text = read_pdf(pdf_path)

        chunks = split_text(text)

        if not chunks:
            print(f"No extractable text found in {file}")
            continue

        ids = [
            f"{file}_{i}"
            for i in range(len(chunks))
        ]

        metadatas = [
            {
                "source": file,
                "domain": domain,
                "chunk": i
            }
            for i in range(len(chunks))
        ]

        collection.upsert(
            ids=ids,
            documents=chunks,
            metadatas=metadatas
        )

        print(f"Stored {len(chunks)} chunks from {file}")


# 6. Run PDF ingestion

if __name__ == "__main__":

    ingest_pdf(
        BANK_FOLDER,
        bank_collection,
        "Banking"
    )

    

    print("PDF ingestion completed!")

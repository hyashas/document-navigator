import os
import re
from pypdf import PdfReader

PDF_FOLDER = "data/pdfs"


def clean_text(text):
    text = text.replace("\n", " ")       # join broken lines
    text = re.sub(r"\s+", " ", text)     # collapse extra spaces
    return text.strip()


def load_pdfs(folder=PDF_FOLDER):
    pages = []
    for filename in sorted(os.listdir(folder)):
        if not filename.endswith(".pdf"):
            continue
        reader = PdfReader(os.path.join(folder, filename))
        for page_number, page in enumerate(reader.pages, start=1):
            text = clean_text(page.extract_text() or "")
            if text:
                pages.append({"file": filename, "page": page_number, "text": text})
    return pages


def chunk_text(text, chunk_size=300, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def make_chunks(pages, chunk_size=300, overlap=50):
    all_chunks = []
    for page in pages:
        pieces = chunk_text(page["text"], chunk_size, overlap)
        for i, piece in enumerate(pieces):
            all_chunks.append({
                "chunk_id": f"{page['file']}:{page['page']}:c{i}",
                "file": page["file"],
                "page": page["page"],
                "text": piece,
            })
    return all_chunks


if __name__ == "__main__":
    pages = load_pdfs()
    print(f"Loaded {len(pages)} pages")
    chunks = make_chunks(pages)
    print(f"Created {len(chunks)} chunks\n")
    for c in chunks[:3]:
        print(c["chunk_id"])
        print(c["text"])
        print("-" * 40)
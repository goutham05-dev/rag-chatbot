from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from pptx import Presentation
from pypdf import PdfReader

DOCS_DIR = Path("docs")
DB_DIR = "chroma_db"
COLLECTION = "module1"
CHUNK_SIZE = 800   # max characters per chunk
OVERLAP = 100      # characters shared between neighbouring pieces of a long text
MIN_CHARS = 20     # ignore units with almost no text (empty slides, page numbers)


# ---------- 1. Loading: every loader returns a list of (number, text) ----------

def shape_texts(shape):
    """Yield all text inside a slide shape (text boxes, tables, grouped shapes)."""
    if shape.shape_type == 6:  # group of shapes
        for inner in shape.shapes:
            yield from shape_texts(inner)
    if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
        yield shape.text_frame.text
    if getattr(shape, "has_table", False) and shape.has_table:
        for row in shape.table.rows:
            yield " | ".join(cell.text for cell in row.cells)


def load_pptx(path: Path):
    prs = Presentation(str(path))
    units = []
    for i, slide in enumerate(prs.slides, start=1):
        text = "\n".join(t for shape in slide.shapes for t in shape_texts(shape))
        units.append((i, text))
    return units


def load_pdf(path: Path):
    reader = PdfReader(str(path))
    return [(i, page.extract_text() or "") for i, page in enumerate(reader.pages, start=1)]


# ---------- 2. Chunking ----------

def split_long(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP):
    """Cut a long text into overlapping pieces."""
    pieces, start = [], 0
    while start < len(text):
        pieces.append(text[start:start + size])
        start += size - overlap
    return pieces


def make_chunks(units, source: str, unit_name: str):
    """Group short slides/pages together up to CHUNK_SIZE; split very long ones."""
    chunks = []
    buf, first, last = "", None, None

    def flush():
        nonlocal buf, first, last
        if buf.strip():
            loc = f"{unit_name} {first}" if first == last else f"{unit_name}s {first}-{last}"
            chunks.append({"source": source, "location": loc, "text": buf.strip()})
        buf, first, last = "", None, None

    for number, text in units:
        text = text.strip()
        if len(text) < MIN_CHARS:
            continue
        if len(text) > CHUNK_SIZE:
            flush()
            for piece in split_long(text):
                chunks.append({"source": source, "location": f"{unit_name} {number}", "text": piece})
            continue
        if buf and len(buf) + len(text) > CHUNK_SIZE:
            flush()
        if first is None:
            first = number
        last = number
        buf += text + "\n\n"
    flush()
    return chunks


def load_all_chunks():
    all_chunks = []
    for path in sorted(DOCS_DIR.iterdir()):
        ext = path.suffix.lower()
        if ext == ".pptx":
            units, unit_name = load_pptx(path), "slide"
        elif ext == ".pdf":
            units, unit_name = load_pdf(path), "page"
        elif ext == ".ppt":
            print(f"SKIPPED {path.name}: old .ppt format. Open it in PowerPoint and Save As .pptx.")
            continue
        else:
            continue
        chunks = make_chunks(units, path.name, unit_name)
        print(f"{path.name}: {len(units)} {unit_name}s -> {len(chunks)} chunks")
        if not chunks:
            print("   (no text found; the slides may be images only)")
        all_chunks.extend(chunks)
    return all_chunks


# ---------- 3. Embedding + storing ----------

def main():
    if not DOCS_DIR.exists():
        raise SystemExit("Create a 'docs' folder and put your PDF/PPTX files in it.")

    chunks = load_all_chunks()
    if not chunks:
        raise SystemExit("No text chunks found. Check the docs folder.")

    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        client.delete_collection(COLLECTION)  # start fresh so re-running never duplicates
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION,
        embedding_function=DefaultEmbeddingFunction(),  # small local model, no API key
        metadata={"hnsw:space": "cosine"},
    )

    print(f"\nEmbedding {len(chunks)} chunks (the first run downloads a small model)...")
    for start in range(0, len(chunks), 100):
        batch = chunks[start:start + 100]
        collection.add(
            ids=[f"chunk-{start + i}" for i in range(len(batch))],
            documents=[c["text"] for c in batch],
            metadatas=[{"source": c["source"], "location": c["location"]} for c in batch],
        )
    print(f"Done. Stored {collection.count()} chunks in '{DB_DIR}'.")


if __name__ == "__main__":
    main()

from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from pptx import Presentation
from pypdf import PdfReader

DOCS_DIR = Path("docs")
DB_DIR = "chroma_db"
COLLECTION = "module1"
CHUNK_SIZE = 800   
OVERLAP = 100     
MIN_CHARS = 20     
SUPPORTED = {".pptx", ".pdf", ".txt"}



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


def load_txt(path: Path):
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [(i, p) for i, p in enumerate(text.split("\n\n"), start=1)]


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


def chunks_for_file(path: Path):
    """Load one file and return its chunks ([] if unsupported or no text)."""
    ext = path.suffix.lower()
    if ext == ".pptx":
        return make_chunks(load_pptx(path), path.name, "slide")
    if ext == ".pdf":
        return make_chunks(load_pdf(path), path.name, "page")
    if ext == ".txt":
        return make_chunks(load_txt(path), path.name, "paragraph")
    return []


def load_all_chunks():
    all_chunks = []
    for path in sorted(DOCS_DIR.iterdir()):
        ext = path.suffix.lower()
        if ext == ".ppt":
            print(f"SKIPPED {path.name}: old .ppt format. Open it in PowerPoint and Save As .pptx.")
            continue
        if ext not in SUPPORTED:
            continue
        chunks = chunks_for_file(path)
        print(f"{path.name}: {len(chunks)} chunks")
        if not chunks:
            print("   (no text found; the slides may be images only)")
        all_chunks.extend(chunks)
    return all_chunks


def add_chunks(collection, chunks):
    """Store chunks. Re-adding a file replaces its old chunks instead of duplicating them."""
    for source in {c["source"] for c in chunks}:
        collection.delete(where={"source": source})

    counts, ids = {}, []
    for c in chunks:
        n = counts.get(c["source"], 0)
        counts[c["source"]] = n + 1
        ids.append(f"{c['source']}::{n}")

    for start in range(0, len(chunks), 100):
        batch = chunks[start:start + 100]
        collection.add(
            ids=ids[start:start + 100],
            documents=[c["text"] for c in batch],
            metadatas=[{"source": c["source"], "location": c["location"]} for c in batch],
        )


def main():
    if not DOCS_DIR.exists():
        raise SystemExit("Create a 'docs' folder and put your PDF/PPTX files in it.")

    chunks = load_all_chunks()
    if not chunks:
        raise SystemExit("No text chunks found. Check the docs folder.")

    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        client.delete_collection(COLLECTION)  
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION,
        embedding_function=DefaultEmbeddingFunction(),  
        metadata={"hnsw:space": "cosine"},
    )

    print(f"\nEmbedding {len(chunks)} chunks...")
    add_chunks(collection, chunks)
    print(f"Done. Stored {collection.count()} chunks in '{DB_DIR}'.")

if __name__ == "__main__":
    main()
"""PDF -> structure-aware chunks -> Qdrant (dense + BM25 sparse vectors)."""
import json
import re

import pdfplumber
from qdrant_client import QdrantClient, models

from . import config

CHAPTER_RE = re.compile(r"^CHAPTER\s+(\d{1,2})$")
PARA_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,3}){1,3})\.?(?:\s+(.*))?$")
FOOTER_RE = re.compile(r"^\(+[\divxl()]+\)+$")
ABBREV_RE = re.compile(r"^\d{1,3}\s+(\S+)\s+(.+)$")


def is_running_header(line):
    # Some pages overprint two headers, which extracts as e.g. "CDHPMAP -T 2E0R2 51".
    squeezed = re.sub(r"[\s\-]", "", line)
    # Requiring a "D" keeps real headings such as "CHAPTER 1" from being removed.
    return "D" in squeezed and len(squeezed) <= 20 and set(squeezed) <= set("DPMCHATER0251")


def read_pages(path):
    """Yield (pdf_page_number, lines) with running headers and page-number footers removed."""
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, 1):
            lines = [l.strip() for l in (page.extract_text() or "").split("\n")]
            lines = [l for l in lines if l and not FOOTER_RE.match(l)]
            lines = [l for i, l in enumerate(lines) if not (i < 2 and is_running_header(l))]
            yield number, lines


def parse_blocks(path):
    """Split a document into blocks, one per numbered paragraph.

    A document without 'CHAPTER n' headings simply becomes one block per page.
    """
    blocks, current = [], None
    chapter, chapter_title, heading = None, "", ""
    want_title = False

    def start(para, page, first_line=None):
        nonlocal current
        current = {"chapter": chapter, "chapter_title": chapter_title, "heading": heading,
                   "para": para, "lines": []}
        blocks.append(current)
        if first_line:
            current["lines"].append((page, first_line))

    for page, lines in read_pages(path):
        if chapter is None:
            current = None  # front matter / unstructured document: one block per page
        for line in lines:
            m = CHAPTER_RE.match(line)
            if m:
                chapter, chapter_title, heading = int(m.group(1)), "", ""
                current, want_title = None, True
                continue
            if want_title and not PARA_RE.match(line) and not line.startswith("SECTION"):
                chapter_title = f"{chapter_title} {line}".strip().title()
                continue
            want_title = False
            m = PARA_RE.match(line)
            # Requiring the chapter number to match rejects figures such as "1.5 lakh".
            if m and chapter is not None and int(m.group(1).split(".")[0]) == chapter:
                para, rest = m.group(1), (m.group(2) or "")
                if para.count(".") == 1:
                    heading = rest.split(". ")[0].strip(" .:-")[:100]
                start(para, page, line)
                continue
            if current is None:
                start(None, page)
            current["lines"].append((page, line))
    return [b for b in blocks if b["lines"]]


def split_long(lines):
    """Split an oversized paragraph at line boundaries, with a small overlap."""
    pieces, piece, words = [], [], 0
    for page, line in lines:
        n = len(line.split())
        if piece and words + n > config.MAX_WORDS:
            pieces.append(piece)
            tail, count = [], 0
            for item in reversed(piece):
                count += len(item[1].split())
                if count > config.OVERLAP_WORDS:
                    break
                tail.insert(0, item)
            piece, words = list(tail), sum(len(l.split()) for _, l in tail)
        piece.append((page, line))
        words += n
    if piece:
        pieces.append(piece)
    return pieces


def chunk_document(path):
    """Merge short neighbouring paragraphs of the same section; split long ones."""
    chunks, buffer = [], None

    def words(lines):
        return sum(len(l.split()) for _, l in lines)

    def flush():
        nonlocal buffer
        if not buffer:
            return
        for piece in split_long(buffer["lines"]):
            chunks.append({
                "doc": path.name,
                "chapter": buffer["chapter"],
                "chapter_title": buffer["chapter_title"],
                "heading": buffer["heading"],
                "paras": buffer["paras"],
                "page_start": piece[0][0],
                "page_end": piece[-1][0],
                "text": "\n".join(l for _, l in piece),
            })
        buffer = None

    for b in parse_blocks(path):
        section = (b["chapter"], b["para"].rsplit(".", b["para"].count(".") - 1)[0]) if b["para"] else None
        mergeable = (buffer and section and buffer["section"] == section
                     and words(buffer["lines"]) + words(b["lines"]) <= config.MAX_WORDS)
        if mergeable:
            buffer["lines"] += b["lines"]
            buffer["paras"].append(b["para"])
        else:
            flush()
            buffer = {**b, "section": section, "paras": [b["para"]] if b["para"] else []}
    flush()
    return chunks


def embed_input(c):
    """Prefix the breadcrumb so a chunk keeps its context when read in isolation."""
    crumb = f"Chapter {c['chapter']}: {c['chapter_title']} > {c['heading']}" if c["chapter"] else c["doc"]
    return f"{crumb}\n{c['text']}"


def extract_abbreviations(chunks):
    """Read the front-matter abbreviation list, used to expand acronyms in queries."""
    found = {}
    for c in chunks:
        if c["chapter"] is not None:
            continue
        for line in c["text"].split("\n"):
            m = ABBREV_RE.match(line)
            if m and sum(ch.isupper() for ch in m.group(1)) >= 2:
                found[m.group(1)] = m.group(2).strip()
    return found


def ingest():
    pdfs = sorted(config.DATA_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {config.DATA_DIR}")
    chunks = []
    for pdf in pdfs:
        print(f"Parsing {pdf.name} ...")
        chunks += chunk_document(pdf)
    for i, c in enumerate(chunks):
        c["id"] = i

    config.INDEX_DIR.mkdir(exist_ok=True)
    with config.CHUNKS_FILE.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    config.ABBREV_FILE.write_text(json.dumps(extract_abbreviations(chunks), indent=1), encoding="utf-8")

    print(f"Embedding {len(chunks)} chunks (CPU, takes a few minutes) ...")
    from fastembed import SparseTextEmbedding, TextEmbedding
    texts = [embed_input(c) for c in chunks]
    dense = list(TextEmbedding(config.DENSE_MODEL, cache_dir=config.MODEL_CACHE).embed(texts, batch_size=16))
    sparse = list(SparseTextEmbedding(config.SPARSE_MODEL, cache_dir=config.MODEL_CACHE).embed(texts))

    client = QdrantClient(path=str(config.QDRANT_DIR))
    if client.collection_exists(config.COLLECTION):
        client.delete_collection(config.COLLECTION)
    client.create_collection(
        config.COLLECTION,
        vectors_config={"dense": models.VectorParams(size=len(dense[0]), distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    client.upsert(config.COLLECTION, points=[
        models.PointStruct(
            id=c["id"],
            vector={"dense": d.tolist(),
                    "bm25": models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())},
            payload={"doc": c["doc"], "paras": c["paras"]},
        )
        for c, d, s in zip(chunks, dense, sparse)
    ])
    client.close()
    print(f"Indexed {len(chunks)} chunks from {len(pdfs)} document(s) into {config.INDEX_DIR}")

"""All tunable choices in one place."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "dataset"
INDEX_DIR = ROOT / "index"
QDRANT_DIR = INDEX_DIR / "qdrant"
CHUNKS_FILE = INDEX_DIR / "chunks.jsonl"
ABBREV_FILE = INDEX_DIR / "abbreviations.json"
MODEL_CACHE = str(ROOT / ".models")
COLLECTION = "procurement"

DENSE_MODEL = "BAAI/bge-base-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

MAX_WORDS = 280      # keeps a chunk inside bge's 512-token window
OVERLAP_WORDS = 40   # only used when one paragraph has to be split

CANDIDATES = 30      # per retriever, before fusion
RERANK_POOL = 24     # fused candidates sent to the cross-encoder
TOP_K = 8            # chunks passed to the LLM
# Cross-encoder logit. If even the best chunk is below this, refuse without calling the LLM.
# Deliberately very low: the prompt is the main "unanswerable" check.
MIN_RERANK_SCORE = -9.0

LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
API_KEY = os.getenv("GOOGLE_GEMINI_API_KEY")

# tests/conftest.py
# ──────────────────────────────────────────────────────────────────────────────
# Pytest configuration and dependency stubs for TranscriptAI test suite.
#
# Root causes of previous failures this file corrects:
#
# STUB-FIX-1: japanese_names was absent or stubbed without required attributes.
#   speaker_normalizer.py:
#     from japanese_names import ROMAJI_TO_KANJI as _ROMAJI_TO_KANJI_FULL, KANJI_TO_ROMAJI
#   An empty stub → AttributeError → speaker_detector's import chain breaks →
#   all 7 TestSpeakerDetector tests silently skipped.
#   Fix: stub WITH the correct attributes at module level, before collection.
#
# STUB-FIX-2: transcription.speaker_normalizer was stubbed as an empty module.
#   transcription/__init__.py imports unify_speakers_in_result from it at startup.
#   Empty stub → ImportError: cannot import name 'unify_speakers_in_result'.
#   Fix: DO NOT stub speaker_normalizer — it is a valid import after v3.2 fixes.
#
# STUB-FIX-3: Optional heavy packages (MeCab, MLflow, ChromaDB,
#   sentence-transformers) are stubbed so the test suite runs in CI without
#   those system packages installed. Each stub tries the real package first.
#
# Stubs are registered at MODULE LEVEL (not in fixtures) so they are in
# sys.modules before pytest collects any test module. Test modules that do
#   from utils.speaker_detector import detect_speakers
# at import time need japanese_names already registered.
# ──────────────────────────────────────────────────────────────────────────────

import sys
import types

import pytest


# ══════════════════════════════════════════════════════════════════════════════
# STUB-FIX-1: japanese_names
# Must be first — speaker_normalizer and speaker_detector both depend on it.
# ══════════════════════════════════════════════════════════════════════════════

if "japanese_names" not in sys.modules:
    try:
        import japanese_names  # noqa: F401 — real package takes priority
    except ImportError:
        _jn = types.ModuleType("japanese_names")
        # Attributes required by speaker_normalizer.py:
        #   from japanese_names import ROMAJI_TO_KANJI as _ROMAJI_TO_KANJI_FULL, KANJI_TO_ROMAJI
        _jn.KANJI_TO_ROMAJI = {
            "田中": "tanaka",    "鈴木": "suzuki",
            "山本": "yamamoto",  "佐藤": "sato",
            "高橋": "takahashi", "伊藤": "ito",
            "渡辺": "watanabe",  "中村": "nakamura",
            "小林": "kobayashi", "加藤": "kato",
            "吉田": "yoshida",   "山田": "yamada",
            "佐々木": "sasaki",  "松本": "matsumoto",
            "井上": "inoue",     "木村": "kimura",
            "林": "hayashi",     "清水": "shimizu",
        }
        _jn.ROMAJI_TO_KANJI = {v: k for k, v in _jn.KANJI_TO_ROMAJI.items()}
        sys.modules["japanese_names"] = _jn


# ══════════════════════════════════════════════════════════════════════════════
# MeCab — optional Japanese NLP system package
# ══════════════════════════════════════════════════════════════════════════════
# When MeCab is not installed, analysis/japanese_tokenizer.py sets
# MECAB_AVAILABLE = False and tests that require it are skipped.
# The stub prevents the ImportError from leaking into unrelated test classes.

if "MeCab" not in sys.modules:
    try:
        import MeCab  # noqa: F401
    except ImportError:
        _mecab = types.ModuleType("MeCab")

        class _MeCabNode:
            surface = ""
            feature = "unknown,*,*,*,*,*,*,*,*"
            stat    = 3   # MECAB_EOS_NODE
            next    = None

        class _MeCabTagger:
            def parse(self, text: str) -> str:
                return "EOS\n"
            def parseToNode(self, text: str) -> "_MeCabNode":
                n       = _MeCabNode()
                n.stat  = 3
                return n

        _mecab.Tagger         = _MeCabTagger
        _mecab.Node           = _MeCabNode
        _mecab.MECAB_EOS_NODE = 3
        sys.modules["MeCab"]  = _mecab


# ══════════════════════════════════════════════════════════════════════════════
# MLflow — optional experiment tracking
# ══════════════════════════════════════════════════════════════════════════════

if "mlflow" not in sys.modules:
    try:
        import mlflow  # noqa: F401
    except ImportError:
        _mlflow = types.ModuleType("mlflow")
        _mlflow.start_run        = lambda *a, **kw: None
        _mlflow.end_run          = lambda *a, **kw: None
        _mlflow.log_metric       = lambda *a, **kw: None
        _mlflow.log_param        = lambda *a, **kw: None
        _mlflow.set_tag          = lambda *a, **kw: None
        _mlflow.set_tracking_uri = lambda *a, **kw: None
        _mlflow.set_experiment   = lambda *a, **kw: None
        _mlflow.active_run       = lambda: None
        _mlflow.MlflowClient     = None   # used in mlflow.tracking imports

        _mlflow_tracking = types.ModuleType("mlflow.tracking")
        _mlflow.tracking = _mlflow_tracking

        sys.modules["mlflow"]          = _mlflow
        sys.modules["mlflow.tracking"] = _mlflow_tracking


# ══════════════════════════════════════════════════════════════════════════════
# ChromaDB — optional vector store
# ══════════════════════════════════════════════════════════════════════════════

if "chromadb" not in sys.modules:
    try:
        import chromadb  # noqa: F401
    except ImportError:
        _chroma = types.ModuleType("chromadb")

        class _FakeCollection:
            def add(self, *a, **kw):        pass
            def query(self, *a, **kw):
                return {"documents": [[]], "distances": [[]], "ids": [[]]}
            def get(self, *a, **kw):
                return {"documents": [], "ids": []}
            def count(self) -> int:         return 0
            def delete(self, *a, **kw):     pass

        class _FakeChromaClient:
            def get_or_create_collection(self, *a, **kw): return _FakeCollection()
            def list_collections(self):                   return []
            def delete_collection(self, *a, **kw):        pass

        _chroma.Client           = _FakeChromaClient
        _chroma.PersistentClient = lambda *a, **kw: _FakeChromaClient()
        _chroma.EphemeralClient  = lambda *a, **kw: _FakeChromaClient()
        _chroma.Collection       = _FakeCollection

        _chroma_tele = types.ModuleType("chromadb.telemetry")
        _chroma.telemetry = _chroma_tele

        sys.modules["chromadb"]           = _chroma
        sys.modules["chromadb.telemetry"] = _chroma_tele


# ══════════════════════════════════════════════════════════════════════════════
# Sentence-Transformers — optional embedding model
# ══════════════════════════════════════════════════════════════════════════════

if "sentence_transformers" not in sys.modules:
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        _st = types.ModuleType("sentence_transformers")

        class _FakeSentenceTransformer:
            def __init__(self, *a, **kw):
                pass
            def encode(self, texts, *a, **kw):
                try:
                    import numpy as _np
                    n = len(texts) if isinstance(texts, list) else 1
                    return _np.zeros((n, 384), dtype="float32")
                except ImportError:
                    n = len(texts) if isinstance(texts, list) else 1
                    return [[0.0] * 384] * n

        _st.SentenceTransformer = _FakeSentenceTransformer
        sys.modules["sentence_transformers"] = _st


# ══════════════════════════════════════════════════════════════════════════════
# STUB-FIX-2 reminder — intentionally NOT stubbing these:
# ══════════════════════════════════════════════════════════════════════════════
#   transcription.speaker_normalizer  — real import, v3.2 fixes applied
#   analysis.action_item_extractor    — real import, v4 fixes applied
#   analysis.hallucination_guard      — real import, v2.1
#   analysis.soft_rejection_detector  — real import


# ══════════════════════════════════════════════════════════════════════════════
# Shared fixtures
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def bilingual_transcript() -> str:
    """JP/EN mixed transcript used across multiple test classes."""
    return (
        "Tanaka: ご提案いただいた内容、拝見いたしました。品質面については評価しております。\n"
        "Sharma: Thank you. We're committed to meeting your Q1 delivery requirements.\n"
        "Tanaka: 予算の部分が、少々難しい状況でございます。社内で確認が必要かと思われます。\n"
        "Sharma: I understand. Can we schedule a follow-up call next week?\n"
        "Tanaka: そうですね、来週の火曜日はいかがでしょうか。検討させていただきます。\n"
        "Kumar: I'll send the revised proposal by Friday and loop in our finance team.\n"
        "Sharma: Perfect. Kumar will also prepare a risk analysis document before the Tuesday call.\n"
        "Tanaka: ありがとうございます。引き続きよろしくお願いいたします。\n"
    )


@pytest.fixture
def english_transcript() -> str:
    """Plain EN transcript for English-only module tests."""
    return (
        "Tanaka: We need to submit the Q3 report by Friday.\n"
        "Sato: I will prepare the budget overview by Thursday.\n"
        "Tanaka: Great. Let's confirm with the client on Friday morning.\n"
    )


@pytest.fixture
def masked_transcript() -> str:
    """PII-masked transcript using [NAME_N] placeholders."""
    return (
        "[NAME_1]: ご提案いただいた内容、拝見いたしました。品質面については評価しております。\n"
        "[NAME_2]: Thank you. We're committed to meeting your Q1 delivery requirements.\n"
        "[NAME_1]: 予算の部分が、少々難しい状況でございます。\n"
        "[NAME_3]: I'll send the revised proposal by Friday.\n"
        "[NAME_2]: Perfect. [NAME_3] will also prepare a risk analysis document before the Tuesday call.\n"
    )


@pytest.fixture
def termination_transcript() -> str:
    """High-risk JP termination transcript for soft rejection tests."""
    return (
        "Tanaka: 誠に遺憾ながら、契約を解除させていただきます。\n"
        "Sato: 今後のお取引はお断りさせていただく所存でございます。\n"
    )
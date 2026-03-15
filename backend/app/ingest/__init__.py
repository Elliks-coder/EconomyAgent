"""
Ingestion subsystem: connectors -> parsers -> chunkers -> entity extraction -> stores.

Phase 1 focuses on storing documents into Qdrant with rich metadata and
dual-storing PDF tables into Postgres for precise queries.
"""


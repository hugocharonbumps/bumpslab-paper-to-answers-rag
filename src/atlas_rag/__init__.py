"""Atlas RAG: ingestion and retrieval over industrial documents, served over MCP."""

from importlib.metadata import version

#: Read from the installed distribution: ``pyproject.toml`` is the one place
#: where the version is written.
__version__ = version("atlas-industrial-rag")

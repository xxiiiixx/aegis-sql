"""AegisSQL package and command-line entry point."""

from __future__ import annotations


def main() -> None:
    """Start the local FastAPI service."""
    import uvicorn

    uvicorn.run(
        "aegis_sql.api.app:create_app",
        factory=True,
        host="127.0.0.1",
        port=8000,
    )

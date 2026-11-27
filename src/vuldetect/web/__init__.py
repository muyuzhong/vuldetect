"""VulDetect Web workbench: FastAPI REST + SSE service, history DB, diff scanner and LLM explainer.

Entry points:
    * ``vuldetect.web.app.create_app(...)`` - FastAPI app factory.
    * ``vuldetect.web.app.app`` - lazily-initialised module-level app (model loads at startup).
    * ``scripts/run_web.py`` - uvicorn launcher (forces CPU).
"""

__version__ = "1.0.0"

__all__ = ["__version__"]

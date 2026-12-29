
import logging
import os
from logging.handlers import RotatingFileHandler


def setup_logger(name: str = "PolicyQA", log_file: str = "logs/rag_app.log") -> logging.Logger:
    """Configure a logger that writes to both console and a rotating file (Stack Overflow pattern)."""
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    # Prevent duplicate handlers when imported across modules or Streamlit reruns
    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s [%(name)s.%(funcName)s:%(lineno)d] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def log_rag_interaction(
    logger: logging.Logger,
    query: str,
    citations: list[str],
    retrieval_latency: float,
    generation_latency: float = 0.0,
) -> None:
    """Log query, retrieved citations, and step latencies."""
    logger.info(
        f"Query: '{query}' | Citations: {citations} | "
        f"Retrieval: {retrieval_latency:.3f}s | Generation: {generation_latency:.3f}s"
    )


if __name__ == "__main__":
    log = setup_logger()
    log.info("Logger initialized successfully (console + rotating file).")

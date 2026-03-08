import logging
import os
import sys
import threading
import traceback


LOG_PATH = os.path.abspath("deepwatch.log")


def setup_logging() -> logging.Logger:
    logger = logging.getLogger("deepwatch")
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(threadName)s %(name)s: %(message)s"
    )

    file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    def excepthook(exc_type, exc_value, exc_tb):
        logger.critical(
            "Unhandled exception",
            exc_info=(exc_type, exc_value, exc_tb),
        )

    def thread_excepthook(args):
        logger.critical(
            "Unhandled thread exception",
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = excepthook
    threading.excepthook = thread_excepthook
    logger.info("Logging initialized: %s", LOG_PATH)
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger("deepwatch")

import logging
import sys
import json
from datetime import datetime

class StructuredLogger:
    @staticmethod
    def setup():
        logger = logging.getLogger("fiba-uao")
        logger.setLevel(logging.INFO)
        
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            '{"timestamp": "%(asctime)s", "level": "%(levelname)s", "module": "%(name)s", "message": "%(message)s"}'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        return logger

def get_logger(name: str):
    return logging.getLogger(f"fiba-uao.{name}")

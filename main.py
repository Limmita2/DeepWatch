"""
Video Object Detector - Main Entry Point
Запуск: python main.py
"""

import sys
from PyQt6.QtWidgets import QApplication
from app_logging import setup_logging
from main_window import MainWindow


def main():
    logger = setup_logging()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    logger.info("Main window shown")
    sys.exit(app.exec())


if __name__ == "__main__":
    main()


import sys
from PyQt6.QtWidgets import QApplication
from gui.main_window import MainWindow
from gui.theme import DARK_THEME


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("HighRespect")
    app.setOrganizationName("HighRespect")
    app.setStyleSheet(DARK_THEME)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()

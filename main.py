"""Ponto de entrada do COE / POF modularizado."""

from ui.main_window import AppMain


def main() -> None:
    app = AppMain()
    app.mainloop()


if __name__ == "__main__":
    main()

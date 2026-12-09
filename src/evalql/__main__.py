"""Terminal application entry point: ``python -m evalql`` or ``evalql``."""
from evalql.ui.terminal import EvalQLApp


def main() -> None:
    EvalQLApp().run()


if __name__ == "__main__":
    main()

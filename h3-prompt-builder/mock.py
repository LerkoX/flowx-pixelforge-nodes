"""h3-prompt-builder Mock。"""
from flowx_client import emit


def main():
    emit(prompt="Slow dolly-in on a young woman in a flowing red silk gown "
                "with realistic fabric folds, dancing gracefully. "
                "Soft orchestral music.",
         warnings="", scene="t2v")


if __name__ == "__main__":
    main()

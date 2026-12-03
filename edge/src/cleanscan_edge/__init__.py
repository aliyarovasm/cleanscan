"""CleanScan edge worker: reads kitchen camera video and detects hygiene violations."""


def main() -> None:
    from cleanscan_edge.cli import app

    app()

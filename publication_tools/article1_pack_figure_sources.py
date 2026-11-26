"""Make small, exact-member source archives for reproducing Figure 1."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "article1_springer_figures_EN_20261020" / "source_data"
RELEASE = "20261016_154317_b6e22e42d245"
DOWNLOADS = Path.home() / "Downloads" / "Telegram Desktop"


def copy_members(source: Path, destination: Path, members: list[str]) -> None:
    with ZipFile(source) as original, ZipFile(destination, "w", ZIP_DEFLATED) as reduced:
        for member in members:
            reduced.writestr(member, original.read(member))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    copy_members(
        DOWNLOADS / f"{RELEASE}_tables_code_figures.zip",
        OUT / "fig1_repro_tables.zip",
        [f"{RELEASE}/05_processed/map_runs.csv"],
    )
    copy_members(
        DOWNLOADS / f"{RELEASE}_traces_map.zip",
        OUT / "fig1_repro_traces.zip",
        [
            f"{RELEASE}/traces/survey/I20_20_s110019_relative.npz",
            f"{RELEASE}/traces/diag/I36_36_s120099_relative.npz",
            f"{RELEASE}/traces/diag/I42_42_s120049_relative.npz",
        ],
    )
    print(OUT / "fig1_repro_tables.zip")
    print(OUT / "fig1_repro_traces.zip")


if __name__ == "__main__":
    main()

"""Package only transitive compilation inputs; never bundle private results."""

from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile


REPORT_DIR = Path(__file__).resolve().parent
DESTINATION = REPORT_DIR.parent / "results/report-collaborative-20261206/report-overleaf.zip"


def collect_inputs(path: Path, files: set[Path]) -> None:
    path = path.resolve()
    if path in files:
        return
    if not path.is_relative_to(REPORT_DIR) or not path.is_file():
        raise ValueError(f"Missing or out-of-report compilation input: {path}")
    files.add(path)
    text = re.sub(r"(?<!\\)%[^\n]*", "", path.read_text(encoding="utf-8"))
    for name in re.findall(r"\\input\{([^}]+)\}", text):
        include = REPORT_DIR / name
        collect_inputs(include if include.suffix else include.with_suffix(".tex"), files)
    for name in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", text):
        figure = (REPORT_DIR / name).resolve()
        if not figure.is_relative_to(REPORT_DIR) or not figure.is_file():
            raise ValueError(f"Missing or out-of-report figure: {figure}")
        files.add(figure)


def main() -> None:
    files = set()
    collect_inputs(REPORT_DIR / "main.tex", files)
    files.update(REPORT_DIR / name for name in ("references.bib", "IEEEtran.cls", "IEEEtran.bst"))
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(DESTINATION, "w", compression=ZIP_DEFLATED) as package:
        for path in sorted(files):
            package.write(path, path.relative_to(REPORT_DIR).as_posix())
    with ZipFile(DESTINATION) as package:
        if package.testzip() is not None:
            raise ValueError("ZIP integrity check failed")
        assert "main.tex" in package.namelist()
        assert "sections/evidence_appendix.tex" not in package.namelist()
        assert all(Path(name).suffix in {".tex", ".bib", ".cls", ".bst", ".pdf"} for name in package.namelist())
    print(f"Packaged {len(files)} compilation inputs: {DESTINATION}")


if __name__ == "__main__":
    main()

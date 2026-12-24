"""Build the EnCode Round 1 ZIP from your team's GitHub URL and presentation.

Usage: python package_round1.py GITHUB_REPO_URL PRESENTATION.pdf
Creates EnCode_Round1.zip in the current directory.
"""
import argparse
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="Full https://github.com/owner/repository URL")
    parser.add_argument("presentation", type=Path, help="Your final PDF slides")
    parser.add_argument("--output", type=Path, default=Path("EnCode_Round1.zip"))
    args = parser.parse_args()
    if not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+/?", args.repo, re.ASCII):
        parser.error("Use the HTTPS link to the GitHub repository.")
    with args.presentation.open("rb") as slides:
        if not slides.read(8).startswith(b"%PDF-"):
            parser.error("The presentation must be exported as a PDF.")
        slides.seek(0)
        data = slides.read()
    try:
        with ZipFile(args.output, "x", compression=ZIP_DEFLATED) as submission:
            submission.writestr("github_link.txt", args.repo.strip("/") + "\n")
            submission.writestr("presentation.pdf", data)
    except FileExistsError:
        parser.error("The output already exists. Choose a new name with --output.")
    print(f"Created {args.output}")


if __name__ == "__main__":
    main()

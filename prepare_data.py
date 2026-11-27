import argparse
import csv
import random
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


STANFORD_ARCHIVE = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "data" / "generated" / "imdb_balanced_10k.csv"
REVIEWS_PER_LABEL = 5_000
SEED = 42


def sample_reviews(archive_path):
    rng = random.Random(SEED)
    reviews = []
    with tarfile.open(archive_path, "r:gz") as archive:
        files = archive.getmembers()
        selected = {}
        for label, folder in (("negative", "neg"), ("positive", "pos")):
            prefix = f"aclImdb/train/{folder}/"
            candidates = sorted(
                (member for member in files if member.isfile() and member.name.startswith(prefix)),
                key=lambda member: member.name,
            )
            if len(candidates) < REVIEWS_PER_LABEL:
                raise ValueError(f"The archive contains too few {label} training reviews.")
            selected.update({member.name: label for member in rng.sample(candidates, REVIEWS_PER_LABEL)})

        # Read in archive order to avoid repeated seeks through the compressed file.
        for member in files:
            if member.name in selected:
                with archive.extractfile(member) as review:
                    reviews.append((review.read().decode("utf-8"), selected[member.name]))
    rng.shuffle(reviews)
    return reviews


def main():
    parser = argparse.ArgumentParser(description="Build a balanced 10,000-review CSV from Stanford IMDb.")
    parser.add_argument("--archive", type=Path, help="Use an existing aclImdb_v1.tar.gz.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        parser.exit(1, f"Dataset already exists: {args.output}\n")

    if args.archive:
        reviews = sample_reviews(args.archive)
    else:
        with TemporaryDirectory() as temp_dir:
            archive = Path(temp_dir) / "aclImdb_v1.tar.gz"
            with urlopen(STANFORD_ARCHIVE, timeout=60) as response, archive.open("wb") as output:
                shutil.copyfileobj(response, output)
            reviews = sample_reviews(archive)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("review", "sentiment"))
        writer.writerows(reviews)
    print(f"Saved {len(reviews):,} reviews to {args.output}")


if __name__ == "__main__":
    main()

"""Read the public MovieLens 100K research benchmark without extracting the archive."""

import argparse
import hashlib
import ssl
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import certifi
import numpy as np

ARCHIVE = Path("data/ml-100k.zip")
URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DIGEST = "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"


def verify(data):
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unexpected archive. Check the source before continuing.")


def fetch():
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    with urlopen(URL, timeout=60, context=context) as response:
        content = response.read(12_000_000)
    verify(content)
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    ARCHIVE.write_bytes(content)


def read(path=ARCHIVE):
    verify(path.read_bytes())
    with ZipFile(path) as z:
        ratings = np.loadtxt(z.open("ml-100k/u.data"), dtype=np.int64)
        rows = [
            s.split("|")
            for s in z.read("ml-100k/u.item").decode("latin-1").splitlines()
        ]
    ratings[:, :2] -= 1
    rows.sort(key=lambda r: int(r[0]))
    genres = np.asarray([r[5:] for r in rows], dtype=float)
    months = {
        v: i
        for i, v in enumerate(
            [
                "Jan",
                "Feb",
                "Mar",
                "Apr",
                "May",
                "Jun",
                "Jul",
                "Aug",
                "Sep",
                "Oct",
                "Nov",
                "Dec",
            ],
            1,
        )
    }
    release = []
    for row in rows:
        if not row[2]:
            release.append(0)
            continue
        d, m, y = row[2].split("-")
        release.append(datetime(int(y), months[m], int(d), tzinfo=UTC).timestamp())
    return ratings, genres, np.array(release)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", action="store_true", help="Fetch after reading GroupLens terms"
    )
    if parser.parse_args().download:
        fetch()
    print("Ratings, genre and release shapes:", [a.shape for a in read()])

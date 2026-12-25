"""Measure atlas storage and check surviving historical beds."""

import sys
import zipfile
from pathlib import Path
import numpy as np
from terrain import Terrain
import strata
from deposition import SHORE, OFFSHORE, ROCK


def inspect(path):
    w = Terrain(path)
    a = w.data
    axis = (np.arange(w.n) + 0.5) * w.h
    x, y = axis, axis[:, None]
    bed = a["z"] - a["sediment"]
    r, u = strata.column(w, x, y)(bed)
    np.testing.assert_array_equal(r, a["lithology"])
    epoch, src = strata.provenance(w, x, y, bed)
    assert np.array_equal(epoch > 0, src >= 0)
    np.testing.assert_array_equal(ROCK[src[src >= 0]], r[src >= 0])
    marine = ((src == SHORE) | (src == OFFSHORE)) & ~a["sea"] & ~a["lake"]
    print(
        "Marine substrate beneath dry terrain",
        marine.sum(),
        "cover <1m",
        (marine & (a["sediment"] < 1)).sum(),
        "cover <5cm",
        (marine & (a["sediment"] < 0.05)).sum(),
    )
    with np.load(path) as data, zipfile.ZipFile(path) as archive:
        indices = data["bed_cell"]
        sediment = data["bed_source"] >= SHORE
        thickness = np.bincount(indices[sediment], weights=data["bed_height"][sediment])
        print(
            "Epochs",
            len(data["history"]),
            "rows",
            len(indices),
            "sedimentary cells",
            np.count_nonzero(thickness),
            "max m",
            thickness.max(initial=0),
        )
        total = Path(path).stat().st_size
        extra = sum(
            v.compress_size for v in archive.infolist() if v.filename.startswith("bed")
        )
        print("File bytes", total, "history payload bytes", extra)
        print("Array bytes before compression", sum(data[k].nbytes for k in data.files))
        for n in [256, 512, 1024]:
            print(
                n,
                "measured" if w.n == n else "area extrapolation",
                total * (n / w.n) ** 2 / 2**20,
                "MiB",
            )


if __name__ == "__main__":
    inspect(sys.argv[1])

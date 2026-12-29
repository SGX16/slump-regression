"""Create artificial rows for a pipeline check, without any production records."""
from pathlib import Path
import csv
import json
from random import Random

from table_slump_predict import GROUPS


def rows(rng, group, count):
    for i in range(count):
        temperature = rng.uniform(10, 36)
        distance = rng.uniform(1, 30)
        delta = rng.gauss(0, 3)
        materials = [
            dict(materialName="A", design=100, act=100 + delta, max=120),
            dict(materialName="B", design=200, act=200 - delta, max=220),
        ]
        yield dict(
            docket_no=f"demo-{i}",
            mixdecription=group,
            mixcode=f"M{i % 3}",
            temperature=temperature,
            roadmile=distance,
            cubicmetres=rng.uniform(3, 9),
            materials=json.dumps(materials),
            lab_slump=int(group[-3:]) + delta * 2 - distance * 0.5 + rng.gauss(0, 5),
        )


if __name__ == "__main__":
    out = Path("demo")
    out.mkdir(exist_ok=True)
    rng = Random(408)
    for group in GROUPS:
        for split, n in [("train", 80), ("test", 16)]:
            data = list(rows(rng, group, n))
            with (out / f"{group}{split}.csv").open("w", newline="", encoding="utf8") as f:
                writer = csv.DictWriter(f, fieldnames=data[0].keys())
                writer.writeheader()
                writer.writerows(data)

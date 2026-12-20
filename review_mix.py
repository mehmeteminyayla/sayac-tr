"""Reweight two sets of published exact-match counts. Python 3.10+, standard library."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path

RELEASE = Path(__file__).resolve().parent / "release"


def read_test_rows():
    with (RELEASE / "metrics.csv").open(newline="", encoding="utf-8") as source:
        return {r["model"]: r for r in csv.DictReader(source) if r["split"] == "test"}


def rates(row):
    """Probabilities of a correct final outcome, conditional on the expected type."""
    return (Fraction(int(row["num_ok"]), int(row["numeric_n"])),
            Fraction(int(row["rev_ok"]), int(row["review_n"])))


def expected_score(row, share):
    """Keep the observed mix within each type fixed. The share is in [0, 1]."""
    if not 0 <= share <= 1:
        raise ValueError("Review share must be in [0, 1]")
    numeric, review = rates(row)
    return numeric * (1 - share) + review * share


def crossover(first, second):
    """Return the interior intersection, if the two weighted means cross."""
    a, b = rates(first)
    c, d = rates(second)
    slope = (b - d) - (a - c)
    if not slope:
        return None
    p = (c - a) / slope
    return p if 0 < p < 1 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Fraction, default=Fraction(30),
                        help="Percent of records where review is required, from 0 to 100")
    share = parser.parse_args().review / 100
    if not 0 <= share <= 1:
        parser.error("--review must be between 0 and 100")
    rows = read_test_rows()
    b, n = rows["bf16"], rows["nf4"]
    left, right = expected_score(b, share), expected_score(n, share)
    p = crossover(b, n)
    print("Review share      %6.2f%%" % (100 * share))
    print("BF16 LoRA         %6.2f%%" % (100 * left))
    print("NF4 QLoRA         %6.2f%%" % (100 * right))
    print("BF16 minus NF4    %+6.2f pp" % (100 * (left - right)))
    if p is not None:
        print("Break-even share  %6.2f%%" % (100 * p))
    print("Descriptive sensitivity analysis with fixed within-group rates.")
    print("Only the original 30% mix was evaluated in the locked test.")


if __name__ == "__main__":
    main()

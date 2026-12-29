"""Budget arithmetic for independent Gaussian retention working points."""

from fractions import Fraction


def target_count(n, fraction):
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise ValueError("Positive integer source count required")
    r = Fraction(str(fraction))
    if not 0 < r <= 1:
        raise ValueError("Retention must be in (0, 1]")
    return (n * r.numerator + r.denominator - 1) // r.denominator


def ply_bytes(k):
    if not isinstance(k, int) or k <= 0:
        raise ValueError("Positive deployment count required")
    return k * 248 + 1525 + len(str(k))

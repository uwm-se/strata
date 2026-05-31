from dataclasses import dataclass


@dataclass(frozen=True)
class All:
    comps: tuple


@dataclass(frozen=True)
class Exact:
    comps: tuple


def all(*comps):
    return All(tuple(comps))


def exact(*comps):
    return Exact(tuple(comps))

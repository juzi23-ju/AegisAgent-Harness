"""Shared configuration lookup for the AEGIS_ namespace."""
import os


def env_candidates(names: tuple[str, ...]) -> tuple[str, ...]:
    return tuple("AEGIS_" + name.removeprefix("AEGIS_") for name in names)


def get_env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(env_candidates((name,))[0], default)

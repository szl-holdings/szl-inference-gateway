"""Export the reviewed CPython origin-shadow wheel closure only. No resolution."""

import re
import sys
import tomllib
from pathlib import Path


def requirements(lock: dict) -> str:
    roots = {"pyjwt", "cryptography"}
    allowed = roots | {"cffi", "pycparser"}
    entries = {}
    for p in lock["package"]:
        name = p.get("name")
        if not isinstance(name, str) or name in entries:
            raise ValueError("duplicate or invalid package")
        entries[name] = p
    project = entries.get("szl-inference-gateway")
    if not project or project.get("source") != {"editable": "."} or project.get("dependencies"):
        raise ValueError("unexpected project source or base dependencies")
    deps = project.get("optional-dependencies", {}).get("origin-shadow", [])
    if {d.get("name") for d in deps} != roots or len(deps) != len(roots):
        raise ValueError("unexpected origin-shadow requirements")
    if not allowed <= entries.keys():
        raise ValueError("incomplete runtime closure")
    expected = {"pyjwt": set(), "cryptography": {"cffi"}, "cffi": {"pycparser"}, "pycparser": set()}
    lines = []
    for name in sorted(allowed):
        p = entries[name]
        if p.get('source') != {'registry': 'https://pypi.org/simple'}:
            raise ValueError('unexpected runtime registry')
        if {d.get("name") for d in p.get("dependencies", [])} != expected[name]:
            raise ValueError("dependency mismatch")
        version = p.get("version", "")
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)*", version):
            raise ValueError("nonnumeric pin")
        wheels = p.get("wheels")
        if not wheels:
            raise ValueError("empty wheels")
        hashes = set()
        for w in wheels:
            h = w.get("hash", "")
            if not re.fullmatch(r"sha256:[0-9a-f]{64}", h):
                raise ValueError("bad hash")
            hashes.add(h)
        options = " ".join(f"--hash={h}" for h in sorted(hashes))
        lines.append(f"{name}=={version} {options}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    with Path(sys.argv[1]).open("rb") as stream:
        sys.stdout.write(requirements(tomllib.load(stream)))

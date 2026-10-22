"""Clone the official LatentMAS repository at the pinned commit used by this project. The script prints each action and leaves the upstream checkout unmodified under external/LatentMAS."""

from __future__ import annotations

import subprocess
from pathlib import Path

from latentmas_official import UPSTREAM_COMMIT


def run(command: list[str]) -> None:
    print("    " + " ".join(command))
    subprocess.run(command, check=True)


def main() -> None:
    target = Path("external/LatentMAS").resolve()
    print(f"[1/3] Preparing official repository at {target}")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "https://github.com/Gen-Verse/LatentMAS.git", str(target)])
    print(f"[2/3] Checking out pinned commit {UPSTREAM_COMMIT}")
    safe = f"safe.directory={target.as_posix()}"
    run(["git", "-c", safe, "-C", str(target), "fetch", "origin", UPSTREAM_COMMIT])
    run(["git", "-c", safe, "-C", str(target), "checkout", "--detach", UPSTREAM_COMMIT])
    print("[3/3] Official LatentMAS is ready and remains unmodified")


if __name__ == "__main__":
    main()


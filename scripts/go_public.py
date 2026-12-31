"""Let search engines find the website. One command, and it asks first.

Usage:  make go-public

It switches "launched" on in web/lib/site.ts, runs the tests and builds the site, then commits and pushes.
Vercel publishes the push. If anything fails, the switch goes back and nothing is pushed.
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from utils.config import resolve_path

SITE = "web/lib/site.ts"
OFF, ON = "launched: false", "launched: true"


def switch_on(text: str) -> str:
    if text.count(OFF) != 1:
        raise ValueError(f'Expected exactly one "{OFF}" in {SITE}. Is the site public already?')
    return text.replace(OFF, ON)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--yes", action="store_true", help="don't ask")
    args = parser.parse_args()
    root = resolve_path(".")

    def run(*command: str, cwd=root) -> str:
        return subprocess.run(command, cwd=cwd, check=True, text=True, stdout=subprocess.PIPE).stdout.strip()

    if run("git", "status", "--porcelain"):
        print("There are uncommitted changes. Commit or undo them first.")
        return 1
    if run("git", "branch", "--show-current") != "main":
        print("Switch to the main branch first.")
        return 1
    if not args.yes and input("Let search engines list the website? Type yes: ").strip().lower() != "yes":
        print("Nothing changed.")
        return 1
    path = root / SITE
    before = path.read_text()
    path.write_text(switch_on(before))
    try:
        run(sys.executable, "-m", "pytest", "-q")
        run("npm", "run", "build", cwd=root / "web")
        run("npm", "run", "test:ui", cwd=root / "web")
    except (subprocess.CalledProcessError, KeyboardInterrupt):
        path.write_text(before)
        print("A check failed, so nothing was published.")
        return 1
    run("git", "commit", "-m", "Go public: let search engines list the website", "--", SITE)
    run("git", "push", "origin", "main")
    print("Pushed. Vercel needs a few minutes, and search engines a few days.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

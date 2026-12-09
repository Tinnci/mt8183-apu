#!/usr/bin/env python3
"""Check and bump the mt8183-apu VERSION file for semver releases."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import NoReturn

REPO_ROOT = Path(__file__).resolve().parents[1]
VERSION_PATH = REPO_ROOT / "VERSION"
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")


def fail(message: str) -> NoReturn:
    if "GITHUB_ACTIONS" in os.environ:
        print(f"::error::{message}", file=sys.stderr)
    else:
        print(f"error: {message}", file=sys.stderr)
    sys.exit(1)


def read_version() -> str:
    if not VERSION_PATH.exists():
        fail("VERSION file not found")
    version = VERSION_PATH.read_text(encoding="utf-8").strip()
    if not VERSION_RE.fullmatch(version):
        fail(f"VERSION must look like X.Y.Z (got {version!r})")
    return version


def infer_bump_from_commits() -> str:
    try:
        latest_tag = subprocess.check_output(
            ["git", "describe", "--tags", "--match", "v*", "--abbrev=0"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        rev_range = f"{latest_tag}..HEAD"
    except subprocess.CalledProcessError:
        rev_range = "HEAD"

    log = subprocess.check_output(
        ["git", "log", rev_range, "--format=%s%n%b"],
        cwd=REPO_ROOT,
        text=True,
    )
    if "BREAKING CHANGE" in log or re.search(r"(?m)^[a-z]+(?:\([^)]+\))?!:", log):
        return "major"
    if re.search(r"(?m)^feat(?:\([^)]+\))?:", log):
        return "minor"
    return "patch"


def bump_version(version: str, segment: str) -> str:
    major, minor, patch = (int(part) for part in version.split("."))
    if segment == "major":
        major, minor, patch = major + 1, 0, 0
    elif segment == "minor":
        minor, patch = minor + 1, 0
    elif segment == "patch":
        patch += 1
    else:
        fail(f"Unsupported bump type: {segment}")
    return f"{major}.{minor}.{patch}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="only validate VERSION (and optional --with-tag)")
    parser.add_argument("--with-tag", metavar="TAG", help="verify VERSION matches TAG (with or without v)")
    parser.add_argument("--bump", choices=["auto", "major", "minor", "patch"], default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    current = read_version()
    if args.check:
        if args.with_tag:
            tag = args.with_tag.removeprefix("v")
            if not VERSION_RE.fullmatch(tag):
                fail(f"Tag {args.with_tag!r} must look like vX.Y.Z")
            if current != tag:
                fail(f"Tag {args.with_tag} does not match VERSION {current}")
        print(f"OK: VERSION={current}")
        return 0

    segment = infer_bump_from_commits() if args.bump == "auto" else args.bump
    next_version = bump_version(current, segment)
    next_tag = f"v{next_version}"
    existing_tags = subprocess.check_output(
        ["git", "tag", "--list", next_tag],
        cwd=REPO_ROOT,
        text=True,
    ).splitlines()
    if existing_tags:
        fail(f"Tag {next_tag} already exists")

    if args.dry_run:
        print(f"{current} -> {next_version} ({next_tag}, segment={segment})")
        return 0

    VERSION_PATH.write_text(f"{next_version}\n", encoding="utf-8")
    output_path = os.environ.get("GITHUB_OUTPUT")
    if output_path:
        with Path(output_path).open("a", encoding="utf-8") as handle:
            handle.write(f"version={next_version}\n")
            handle.write(f"tag={next_tag}\n")
    print(f"Bumped {current} -> {next_version} ({next_tag}, segment={segment})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

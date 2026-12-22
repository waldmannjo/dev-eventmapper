"""Compute the next Eventmapper version from commits since the last release tag.

Rule: the highest-ranked commit since the last `vX.Y.Z` tag decides the bump.

    BREAKING CHANGE footer or `type!:`  -> major  (output/CSV format, removed features)
    feat                                -> minor
    fix, harden, ui, refactor, perf     -> patch  (also any non-conventional subject)
    docs, test, chore, ci, build, style -> no release

A commit and its `git revert` ("This reverts commit <hash>.") in the same range
cancel out: neither counts for the bump or the changelog. A revert of a commit
from before the last tag is a real change and counts (as patch).

Usage:
    python scripts/release.py              # dry run: show commits, bump and changelog draft
    python scripts/release.py --apply      # write VERSION + draft CHANGELOG entry into app.py
    python scripts/release.py --set 1.0.0  # explicit version instead of the computed one
    python scripts/release.py --publish    # after tagging: GitHub release from the top CHANGELOG entry
"""
import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent.parent / "app.py"

LEVELS = ["none", "patch", "minor", "major"]
NO_RELEASE_TYPES = {"docs", "test", "chore", "ci", "build", "style"}
MINOR_TYPES = {"feat"}
CHANGELOG_TYPES = {"feat", "fix", "harden", "ui", "perf"}

_SUBJECT = re.compile(r"^(?P<type>[a-z]+)(?:\([^)]*\))?(?P<bang>!)?:\s*(?P<desc>.+)$")
_VERSION_LINE = re.compile(r'^VERSION = "(\d+\.\d+\.\d+)"$', re.M)
_PR_SUFFIX = re.compile(r"\s*\(#\d+\)$")
_REVERTS = re.compile(r"^This reverts commit ([0-9a-f]{7,40})\b", re.M)


def classify(subject, body=""):
    """Return (level, type, description) for one commit."""
    m = _SUBJECT.match(subject.strip())
    if not m:
        return "patch", None, subject.strip()
    ctype, desc = m["type"], m["desc"]
    if m["bang"] or re.search(r"^BREAKING[ -]CHANGE:", body, re.M):
        return "major", ctype, desc
    if ctype in MINOR_TYPES:
        return "minor", ctype, desc
    if ctype in NO_RELEASE_TYPES:
        return "none", ctype, desc
    return "patch", ctype, desc


def drop_reverted(commits):
    """Split (hash, subject, body) commits, newest first, into (remaining, cancelled).

    A revert cancels its target when the target is in the list; a revert that is
    itself reverted is cancelled first and no longer cancels its own target."""
    cancelled_hashes = set()
    for sha, _, body in commits:
        if sha in cancelled_hashes:
            continue
        m = _REVERTS.search(body)
        target = next((c[0] for c in commits if m and c[0].startswith(m[1]) and c[0] != sha), None)
        if target:
            cancelled_hashes.update({sha, target})
    remaining = [c for c in commits if c[0] not in cancelled_hashes]
    cancelled = [c for c in commits if c[0] in cancelled_hashes]
    return remaining, cancelled


def bump(version, level):
    """Apply a bump level to 'X.Y.Z'. While major is 0, breaking changes bump minor."""
    major, minor, patch = map(int, version.split("."))
    if level == "major" and major == 0:
        level = "minor"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return version


def changelog_draft(commits):
    """User-facing draft lines from (level, type, desc) tuples; to be curated by hand."""
    lines = []
    for level, ctype, desc in commits:
        if level == "major" or ctype in CHANGELOG_TYPES:
            desc = _PR_SUFFIX.sub("", desc)
            lines.append(desc[:1].upper() + desc[1:])
    return lines


def insert_release(source, version, items):
    """Return app.py source with VERSION set and a new CHANGELOG entry on top."""
    source, n = _VERSION_LINE.subn(f'VERSION = "{version}"', source, count=1)
    if n != 1:
        raise ValueError("VERSION line not found in app.py")
    entry = f'    "{version}": [\n' + "".join(f"        {json.dumps(item, ensure_ascii=False)},\n" for item in items) + "    ],\n"
    marker = "CHANGELOG = {\n"
    if marker not in source:
        raise ValueError("CHANGELOG dict not found in app.py")
    return source.replace(marker, marker + entry, 1)


def read_app_release(source):
    """Return (VERSION, CHANGELOG) as literal values from app.py source, without importing it."""
    found = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in ("VERSION", "CHANGELOG"):
                    found[t.id] = ast.literal_eval(node.value)
    return found["VERSION"], found["CHANGELOG"]


def release_notes(changelog, version):
    """Markdown release notes from the CHANGELOG entry for `version`."""
    items = changelog.get(version)
    if not items:
        raise ValueError(f"no CHANGELOG entry for {version}")
    if any(item.startswith("TODO") for item in items):
        raise ValueError(f"CHANGELOG entry for {version} still has a TODO placeholder")
    return "".join(f"- {item}\n" for item in items)


def gh_release_cmd(version, notes):
    """`gh release create` for an already pushed tag vX.Y.Z."""
    return ["gh", "release", "create", f"v{version}", "--verify-tag", "--latest",
            "--title", f"Eventmapper {version}", "--notes", notes]


def publish(source):
    version, changelog = read_app_release(source)
    try:
        notes = release_notes(changelog, version)
    except ValueError as e:
        sys.exit(str(e))
    print(f"Publishing GitHub release v{version}:\n\n{notes}")
    result = subprocess.run(gh_release_cmd(version, notes))
    if result.returncode != 0:
        sys.exit(f"gh release create failed — is v{version} tagged and pushed?")
    return 0


def _git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def last_tag():
    try:
        return _git("describe", "--tags", "--abbrev=0", "--match", "v[0-9]*").strip()
    except subprocess.CalledProcessError:
        return None


def commits_since(tag):
    rev = f"{tag}..HEAD" if tag else "HEAD"
    raw = _git("log", rev, "--no-merges", "--format=%H%x1f%s%x1f%b%x1e")
    out = []
    for record in raw.split("\x1e"):
        if record.strip():
            sha, subject, body = record.strip("\n").split("\x1f", 2)
            out.append((sha, subject, body))
    return out


def _version_key(v):
    return tuple(map(int, v.split(".")))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="write VERSION and CHANGELOG draft into app.py")
    ap.add_argument("--set", metavar="X.Y.Z", help="use this version instead of the computed one")
    ap.add_argument("--publish", action="store_true",
                    help="create the GitHub release for the pushed tag of the current VERSION")
    args = ap.parse_args(argv)
    if args.publish and (args.apply or args.set):
        ap.error("--publish cannot be combined with --apply or --set")

    source = APP.read_text(encoding="utf-8")
    if args.publish:
        return publish(source)
    current = _VERSION_LINE.search(source).group(1)
    tag = last_tag()
    if tag and tag != f"v{current}":
        print(f"warning: app.py VERSION {current} does not match last tag {tag}", file=sys.stderr)

    remaining, cancelled = drop_reverted(commits_since(tag))
    classified = [(*classify(s, b), s) for _, s, b in remaining]
    print(f"Last release: {tag or '(no tag)'}  current VERSION: {current}\n")
    for level, _, _, subject in classified:
        print(f"  [{level:5}] {subject}")
    for _, subject, _ in cancelled:
        print(f"  [revrt] {subject}  (cancelled by a revert pair)")
    level = max((c[0] for c in classified), key=LEVELS.index, default="none")

    if args.set:
        if not re.fullmatch(r"\d+\.\d+\.\d+", args.set) or _version_key(args.set) <= _version_key(current):
            sys.exit(f"--set must be X.Y.Z and greater than {current}")
        nxt = args.set
    else:
        nxt = bump(current, level)
    print(f"\nBump: {'set' if args.set else level}  ->  {nxt}")
    if nxt == current:
        print("Nothing to release (only docs/test/chore commits or reverted pairs).")
        return 0

    items = changelog_draft([c[:3] for c in classified]) or ["TODO: describe this release"]
    print("\nChangelog draft:")
    for item in items:
        print(f"  - {item}")

    if not args.apply:
        print("\nDry run. Re-run with --apply to write app.py.")
        return 0
    APP.write_text(insert_release(source, nxt, items), encoding="utf-8")
    print(f"\nWrote VERSION {nxt} to app.py. Next steps:")
    print("  1. Curate the CHANGELOG lines (user-facing, English, merge related commits)")
    print(f"  2. git commit -am 'chore: release {nxt}'  -> PR -> merge into main")
    print(f"  3. git switch main && git pull && git tag v{nxt} && git push origin v{nxt}")
    print("  4. python scripts/release.py --publish")
    return 0


if __name__ == "__main__":
    sys.exit(main())

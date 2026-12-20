#!/usr/bin/env python3
"""
Synchronize a local GitHub repository collection with an account's repository list.

Default behavior is a dry run. Pass --apply to make changes.

Safety properties:
- Never resets, checks out, pulls, merges, rebases, or deletes repositories.
- Moves a repository only when its destination does not already exist.
- Preserves a mismatched origin URL as a secondary remote before correcting origin.
- Fetches remote refs only; local commits and working-tree changes are not overwritten.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote
import time


@dataclass(frozen=True)
class Repository:
    name: str
    is_fork: bool
    ssh_url: str
    default_branch: str
    parent_full_name: str = ""
    parent_ssh_url: str = ""
    parent_default_branch: str = ""


@dataclass(frozen=True)
class ForkComparison:
    status: str
    parent_sha: str
    fork_sha: str


@dataclass
class Plan:
    repository: Repository
    source: Path | None
    destination: Path
    actions: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    remote_head: str | None = None
    local_head: str | None = None
    blocked: bool = False


def run(
    command: list[str],
    *,
    timeout: int = 15,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run one external command, keeping subprocess effects at the boundary."""
    result = subprocess.run(
        command,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )
    if check and result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(
            f"Command failed ({result.returncode}): {shlex.join(command)}" +
            (f"\n{detail}" if detail else ""))
    return result


def run_with_retry(
    command: list[str],
    *,
    timeout: int,
    attempts: int = 5,
    base_delay: int = 5,
) -> subprocess.CompletedProcess[str]:
    """Retry transient network failures with capped exponential backoff."""

    transient_errors = (
        "connection timed out",
        "operation timed out",
        "could not resolve host",
        "failed to connect",
        "connection reset",
        "connection closed",
        "remote end hung up",
        "early eof",
        "http/2 stream",
        "unexpected disconnect",
        "the remote end hung up unexpectedly",
        "unable to access",
    )

    for attempt in range(attempts):
        try:
            return run(command, timeout=timeout)

        except subprocess.TimeoutExpired:
            if attempt == attempts - 1:
                raise

        except RuntimeError as error:
            message = str(error).lower()

            if not any(term in message for term in transient_errors):
                raise

            if attempt == attempts - 1:
                raise

        delay = min(base_delay * (2**attempt), 120)

        print(
            f"Retrying after {delay}s "
            f"({attempt + 1}/{attempts}): {shlex.join(command)}",
            file=sys.stderr,
            flush=True,
        )

        time.sleep(delay)

    raise RuntimeError("Retry loop exhausted unexpectedly.")


def discover_repositories(
    owner: str,
    timeout: int,
    workers: int = 8,
) -> list[Repository]:
    fields = "name,isFork,sshUrl,defaultBranchRef"

    result = run(
        [
            "gh",
            "repo",
            "list",
            owner,
            "--limit",
            "1000",
            "--json",
            fields,
        ],
        timeout=timeout,
    )

    payload = json.loads(result.stdout)

    def make_repository(item: dict[str, Any]) -> Repository:
        branch_ref = item.get("defaultBranchRef") or {}

        return Repository(
            name=item["name"],
            is_fork=bool(item.get("isFork")),
            ssh_url=item["sshUrl"],
            default_branch=branch_ref.get("name") or "",
        )

    repositories = [
        make_repository(item) for item in payload
        if item.get("name") and item.get("sshUrl")
    ]

    forks = [repo for repo in repositories if repo.is_fork]

    print(
        f"Found {len(repositories)} repositories, "
        f"including {len(forks)} forks. "
        f"Resolving upstream parents...",
        flush=True,
    )

    def fetch_parent(repo: Repository) -> Repository:
        result = run(
            [
                "gh",
                "api",
                f"repos/{owner}/{repo.name}",
                "--jq",
                '[.parent.full_name // "", .parent.ssh_url // "", .parent.default_branch // ""] | @tsv',
            ],
            timeout=timeout,
            check=False,
        )

        if result.returncode != 0:
            return repo

        values = result.stdout.strip().split("\t")

        if len(values) != 3 or not all(values):
            return repo

        parent_full_name, parent_ssh_url, parent_default_branch = values

        return Repository(
            name=repo.name,
            is_fork=repo.is_fork,
            ssh_url=repo.ssh_url,
            default_branch=repo.default_branch,
            parent_full_name=parent_full_name,
            parent_ssh_url=parent_ssh_url,
            parent_default_branch=parent_default_branch,
        )

    completed = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_parent, repo): repo for repo in forks}

        resolved: dict[str, Repository] = {}

        for future in as_completed(futures):
            repo = futures[future]
            completed += 1

            try:
                resolved[repo.name] = future.result()
            except (RuntimeError, subprocess.TimeoutExpired):
                resolved[repo.name] = repo

            print(
                f"\rResolved upstream parents: "
                f"{completed}/{len(forks)}",
                end="",
                flush=True,
            )

    if forks:
        print()

    repositories = [resolved.get(repo.name, repo) for repo in repositories]

    return sorted(
        repositories,
        key=lambda repo: repo.name.casefold(),
    )


def git_output(path: Path, *args: str, timeout: int = 15) -> str:
    return run(["git", "-C", str(path), *args], timeout=timeout).stdout.strip()


def local_remote_head(
    path: Path,
    remote: str,
    branch: str,
    timeout: int,
) -> str | None:
    """Return a locally cached remote-tracking branch SHA, if available."""
    if not branch:
        return None

    result = run(
        [
            "git",
            "-C",
            str(path),
            "rev-parse",
            "--verify",
            f"refs/remotes/{remote}/{branch}",
        ],
        timeout=timeout,
        check=False,
    )

    if result.returncode != 0:
        return None

    sha = result.stdout.strip()
    return sha or None


def is_git_repository(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    result = run(
        ["git", "-C",
         str(path), "rev-parse", "--is-inside-work-tree"],
        check=False,
    )
    return result.returncode == 0 and result.stdout.strip() == "true"


def repository_paths(repo: Repository, source_root: Path) -> tuple[Path, Path]:
    regular_root = source_root
    fork_root = source_root / "forks"
    expected_root = fork_root if repo.is_fork else regular_root
    other_root = regular_root if repo.is_fork else fork_root
    return other_root / repo.name, expected_root / repo.name


def remote_head(owner: str, repo: Repository, timeout: int) -> str | None:
    """Read the default-branch commit SHA through GitHub CLI."""
    if not repo.default_branch:
        return None
    endpoint = (f"repos/{owner}/{repo.name}/commits/"
                f"{repo.default_branch}")
    result = run(
        ["gh", "api", endpoint, "--jq", ".sha"],
        timeout=timeout,
        check=False,
    )
    if result.returncode != 0:
        return None
    sha = result.stdout.strip()
    return sha if sha else None


def fork_sync_status(
    owner: str,
    repo: Repository,
    timeout: int,
) -> ForkComparison | None:
    """Compare the fork with its parent and retrieve both branch SHAs."""
    if not all((
            repo.parent_full_name,
            repo.parent_default_branch,
            repo.default_branch,
    )):
        return None

    comparison_ref = quote(
        f"{repo.parent_default_branch}...{owner}:{repo.default_branch}",
        safe=".:",
    )

    comparison = run(
        [
            "gh",
            "api",
            f"repos/{repo.parent_full_name}/compare/{comparison_ref}",
            "--jq",
            '{status: .status, parent_sha: .base_commit.sha}',
        ],
        timeout=timeout,
        check=False,
    )

    if comparison.returncode != 0:
        return None

    try:
        payload = json.loads(comparison.stdout)
        status = payload["status"]
        parent_sha = payload["parent_sha"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None

    if status not in {"identical", "ahead", "behind", "diverged"}:
        return None

    if not parent_sha:
        return None

    fork_branch = quote(repo.default_branch, safe="")
    fork_result = run(
        [
            "gh",
            "api",
            f"repos/{owner}/{repo.name}/commits/{fork_branch}",
            "--jq",
            ".sha",
        ],
        timeout=timeout,
        check=False,
    )

    if fork_result.returncode != 0:
        return None

    fork_sha = fork_result.stdout.strip()

    if not fork_sha:
        return None

    return ForkComparison(
        status=status,
        parent_sha=parent_sha,
        fork_sha=fork_sha,
    )


def inspect_repository(
    owner: str,
    repo: Repository,
    source_root: Path,
    timeout: int,
) -> Plan:
    source, destination = repository_paths(repo, source_root)
    plan = Plan(repository=repo, source=None, destination=destination)
    comparison = (fork_sync_status(owner, repo, timeout)
                  if repo.is_fork else None)
    needs_sync = (comparison is not None
                  and comparison.status in {"behind", "diverged"})

    if destination.exists():
        if not is_git_repository(destination):
            plan.blocked = True
            plan.notes.append(
                f"Destination exists but is not a Git repository: {destination}"
            )
            return plan
        plan.source = destination
    elif source.exists():
        if not is_git_repository(source):
            plan.blocked = True
            plan.notes.append(
                f"Source exists but is not a Git repository: {source}")
            return plan
        plan.source = source
        plan.actions.append(f"MOVE {source} -> {destination}")
    else:
        plan.actions.append(f"CLONE {repo.ssh_url} -> {destination}")

        if repo.is_fork and repo.parent_ssh_url:
            if comparison is None:
                plan.notes.append("Could not compare GitHub fork and parent; "
                                  "synchronization decision unavailable.")
                plan.actions.append("FETCH_UPSTREAM --prune")
            else:
                if needs_sync:
                    plan.actions.append(f"SYNC_UPSTREAM {repo.default_branch}")
                    plan.actions.append("FETCH_ORIGIN --prune")
                else:
                    plan.notes.append("GitHub fork already contains upstream; "
                                      "synchronization skipped.")

                plan.actions.append("FETCH_UPSTREAM --prune")

        return plan

    local = plan.source
    assert local is not None

    remotes = run(
        ["git", "-C", str(local), "remote"],
        timeout=timeout,
    ).stdout.split()

    if "origin" not in remotes:
        plan.actions.append(f"ADD_ORIGIN {repo.ssh_url}")
    else:
        current_origin = git_output(
            local,
            "remote",
            "get-url",
            "origin",
            timeout=timeout,
        )

        if normalize_github_url(current_origin) != normalize_github_url(
                repo.ssh_url):
            backup_name = "previous-origin"

            if backup_name in remotes:
                previous_url = git_output(
                    local,
                    "remote",
                    "get-url",
                    backup_name,
                    timeout=timeout,
                )

                if previous_url != current_origin:
                    plan.blocked = True
                    plan.notes.append(
                        "Origin differs and previous-origin already "
                        "contains a different URL.")
                    return plan
            else:
                plan.actions.append(
                    f"PRESERVE_ORIGIN {current_origin} as {backup_name}")

            plan.actions.append(f"CHANGE_ORIGIN {repo.ssh_url}")

    if repo.is_fork:
        if not repo.parent_ssh_url:
            plan.notes.append(
                "Could not identify upstream parent; fork synchronization unavailable."
            )
        else:
            if "upstream" not in remotes:
                plan.actions.append(f"ADD_UPSTREAM {repo.parent_ssh_url}")
            else:
                current_upstream = git_output(
                    local,
                    "remote",
                    "get-url",
                    "upstream",
                    timeout=timeout,
                )

                if normalize_github_url(
                        current_upstream) != normalize_github_url(
                            repo.parent_ssh_url):
                    if normalize_github_url(
                            current_upstream) == normalize_github_url(
                                repo.ssh_url):
                        plan.actions.append(
                            f"CHANGE_UPSTREAM {repo.parent_ssh_url}")
                    else:
                        plan.blocked = True
                        plan.notes.append(
                            "Existing upstream remote points to an "
                            "unrecognized repository; refusing to overwrite it."
                        )
                        return plan

            if comparison is None:
                plan.notes.append("Could not compare GitHub fork and parent; "
                                  "synchronization decision unavailable.")
                needs_origin_fetch = False
                needs_upstream_fetch = False
            else:
                needs_origin_fetch = (needs_sync or local_remote_head(
                    local, "origin", repo.default_branch, timeout)
                                      != comparison.fork_sha)

                needs_upstream_fetch = (local_remote_head(
                    local, "upstream", repo.parent_default_branch, timeout)
                                        != comparison.parent_sha)

                if needs_sync:
                    plan.actions.append(f"SYNC_UPSTREAM {repo.default_branch}")
                else:
                    plan.notes.append("GitHub fork already contains upstream; "
                                      "synchronization skipped.")

            if needs_origin_fetch:
                plan.actions.append("FETCH_ORIGIN --prune")

            if needs_upstream_fetch:
                plan.actions.append("FETCH_UPSTREAM --prune")
    else:
        plan.remote_head = remote_head(owner, repo, timeout)
        local_origin_head = local_remote_head(local, "origin",
                                              repo.default_branch, timeout)

        if plan.remote_head is None:
            plan.notes.append(
                "Could not determine GitHub default-branch HEAD.")
        elif local_origin_head != plan.remote_head:
            plan.actions.append("FETCH_ORIGIN --prune")
        else:
            plan.notes.append("Origin tracking branch already current.")

    return plan


def normalize_github_url(url: str) -> str:
    value = url.strip()
    if value.startswith("git@github.com:"):
        value = value[len("git@github.com:"):]
    elif value.startswith("ssh://git@github.com/"):
        value = value[len("ssh://git@github.com/"):]
    elif value.startswith("https://github.com/"):
        value = value[len("https://github.com/"):]
    elif value.startswith("http://github.com/"):
        value = value[len("http://github.com/"):]
    value = value.removesuffix(".git").strip("/")
    return value.casefold()


def describe(plan: Plan) -> str:
    status = "BLOCKED" if plan.blocked else (", ".join(
        action.split()[0] for action in plan.actions) or "SKIP")
    return f"{status:18} {plan.repository.name}"


def apply_plan(plan: Plan, *, owner: str, fetch_timeout: int,
               partial_fetch: bool) -> list[str]:
    """Apply repository organization and upstream synchronization."""
    outcomes: list[str] = []

    if plan.blocked:
        return ["BLOCKED: " + "; ".join(plan.notes)]

    repo = plan.repository
    local = plan.source

    # Clone repositories that do not yet exist locally.
    if local is None:
        plan.destination.parent.mkdir(parents=True, exist_ok=True)

        run(
            [
                "git",
                "clone",
                "--origin",
                "origin",
                repo.ssh_url,
                str(plan.destination),
            ],
            timeout=fetch_timeout,
        )

        local = plan.destination
        outcomes.append(f"CLONED {repo.name}")

    # Move repositories into their expected directory.
    elif local != plan.destination:
        if plan.destination.exists():
            return outcomes + [
                f"BLOCKED: destination already exists: {plan.destination}"
            ]

        plan.destination.parent.mkdir(parents=True, exist_ok=True)
        local.rename(plan.destination)
        local = plan.destination
        outcomes.append(f"MOVED {repo.name}")

    # Configure origin.
    remotes = run(["git", "-C", str(local), "remote"]).stdout.split()

    if "origin" not in remotes:
        run(["git", "-C", str(local), "remote", "add", "origin", repo.ssh_url])
        outcomes.append("ADDED origin")

    else:
        current_origin = git_output(local, "remote", "get-url", "origin")

        if normalize_github_url(current_origin) != normalize_github_url(
                repo.ssh_url):
            backup_name = "previous-origin"

            if backup_name in remotes:
                previous_url = git_output(local, "remote", "get-url",
                                          backup_name)

                if previous_url != current_origin:
                    return outcomes + [
                        "BLOCKED: refusing to overwrite previous-origin"
                    ]

            else:
                run([
                    "git",
                    "-C",
                    str(local),
                    "remote",
                    "add",
                    backup_name,
                    current_origin,
                ])
                outcomes.append("PRESERVED previous origin")

            run([
                "git",
                "-C",
                str(local),
                "remote",
                "set-url",
                "origin",
                repo.ssh_url,
            ])
            outcomes.append("UPDATED origin")

    # Synchronize fork with its GitHub parent.
    if repo.is_fork:
        if not repo.parent_ssh_url:
            outcomes.append("SKIPPED upstream: parent unavailable")
            return outcomes

        if not repo.default_branch:
            outcomes.append("SKIPPED upstream: default branch unavailable")
            return outcomes

        remotes = run(["git", "-C", str(local), "remote"]).stdout.split()

        if "upstream" not in remotes:
            run([
                "git",
                "-C",
                str(local),
                "remote",
                "add",
                "upstream",
                repo.parent_ssh_url,
            ])
            outcomes.append("ADDED upstream")

        else:
            current_upstream = git_output(local, "remote", "get-url",
                                          "upstream")

            if normalize_github_url(current_upstream) != normalize_github_url(
                    repo.parent_ssh_url):
                if normalize_github_url(
                        current_upstream) != normalize_github_url(
                            repo.ssh_url):
                    return outcomes + [
                        "BLOCKED: upstream points to an unrecognized repository"
                    ]

                run([
                    "git",
                    "-C",
                    str(local),
                    "remote",
                    "set-url",
                    "upstream",
                    repo.parent_ssh_url,
                ])
                outcomes.append("UPDATED upstream")

        sync_requested = any(
            action.startswith("SYNC_UPSTREAM ") for action in plan.actions)

        fetch_origin = any(
            action.startswith("FETCH_ORIGIN ") for action in plan.actions)

        fetch_upstream = any(
            action.startswith("FETCH_UPSTREAM ") for action in plan.actions)

        if sync_requested:
            try:
                run(
                    [
                        "gh",
                        "api",
                        "--method",
                        "POST",
                        f"repos/{owner}/{repo.name}/merge-upstream",
                        "-f",
                        f"branch={repo.default_branch}",
                    ],
                    timeout=fetch_timeout,
                )

                outcomes.append(
                    f"SYNCHRONIZED GitHub fork ({repo.default_branch})")

            except RuntimeError as error:
                if "HTTP 409" in str(error) or "merge conflicts" in str(
                        error).lower():
                    outcomes.append(
                        "SKIPPED GitHub synchronization (merge conflicts require resolution)"
                    )
                else:
                    raise

        else:
            comparison_unavailable = any(
                "Could not compare GitHub fork and parent" in note
                for note in plan.notes)

            if comparison_unavailable:
                outcomes.append(
                    "SKIPPED GitHub fork synchronization (comparison unavailable)"
                )
            else:
                outcomes.append(
                    "SKIPPED GitHub fork synchronization (already current)")

        if fetch_origin:
            fetch_remote(local, "origin", fetch_timeout, partial_fetch)
            outcomes.append("FETCHED origin")
        else:
            outcomes.append("SKIPPED origin fetch (already current)")

        if fetch_upstream:
            fetch_remote(local, "upstream", fetch_timeout, partial_fetch)
            outcomes.append("FETCHED upstream")
        else:
            outcomes.append("SKIPPED upstream fetch (already current)")

    else:
        fetch_origin = any(
            action.startswith("FETCH_ORIGIN ") for action in plan.actions)

        if fetch_origin:
            run(
                [
                    "git",
                    "-C",
                    str(local),
                    "fetch",
                    "origin",
                    "--prune",
                ],
                timeout=fetch_timeout,
            )
            outcomes.append("FETCHED origin")
        else:
            outcomes.append(
                "SKIPPED origin fetch (already current or unavailable)")

    return outcomes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Safely organize and fetch your GitHub repositories.")
    parser.add_argument("--owner",
                        default="dbpiper",
                        help="GitHub account or organization.")
    parser.add_argument("--src",
                        type=Path,
                        default=Path.home() / "src",
                        help="Local source root (default: ~/src).")
    parser.add_argument("--workers",
                        type=int,
                        default=8,
                        help="Concurrent GitHub HEAD checks (default: 8).")
    parser.add_argument(
        "--timeout",
        type=int,
        default=15,
        help="Timeout in seconds for GitHub and short Git commands.")
    parser.add_argument(
        "--fetch-timeout",
        type=int,
        default=1800,
        help="Timeout in seconds for clone and fetch operations.")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Execute changes. Without this flag, only show the plan.")
    parser.add_argument(
        "--partial-fetch",
        action="store_true",
        help="Use blob:none partial fetching for large repositories.",
    )
    parser.add_argument(
        "--apply-workers",
        type=int,
        default=2,
        help="Number of repositories to synchronize concurrently.",
    )

    return parser.parse_args()


def fetch_remote(
    path: Path,
    remote: str,
    timeout: int,
    partial: bool,
) -> None:
    if partial:
        run([
            "git",
            "-C",
            str(path),
            "config",
            f"remote.{remote}.promisor",
            "true",
        ])

        run([
            "git",
            "-C",
            str(path),
            "config",
            f"remote.{remote}.partialclonefilter",
            "blob:none",
        ])

    command = [
        "git",
        "-C",
        str(path),
        "fetch",
        remote,
        "--prune",
        "--no-tags",
    ]

    if partial:
        command.append("--filter=blob:none")

    run_with_retry(command, timeout=timeout)


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        print("ERROR: --workers must be at least 1.", file=sys.stderr)
        return 2
    if args.apply_workers < 1:
        print("ERROR: --apply-workers must be at least 1.", file=sys.stderr)
        return 2

    source_root = args.src.expanduser().resolve()
    print(f"Discovering repositories for {args.owner}...")
    try:
        repositories = discover_repositories(args.owner, args.timeout)
    except (RuntimeError, json.JSONDecodeError,
            subprocess.TimeoutExpired) as error:
        print(f"ERROR: repository discovery failed: {error}", file=sys.stderr)
        return 1

    print(
        f"Found {len(repositories)} repositories. Checking local state and remote HEADs..."
    )
    plans: list[Plan] = []
    completed = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                inspect_repository,
                args.owner,
                repo,
                source_root,
                args.timeout,
            ):
            repo
            for repo in repositories
        }
        for future in as_completed(futures):
            repo = futures[future]
            completed += 1
            try:
                plans.append(future.result())
            except (RuntimeError, subprocess.TimeoutExpired, OSError) as error:
                destination = (source_root /
                               ("forks" if repo.is_fork else "") / repo.name)
                failed = Plan(repo, None, destination, blocked=True)
                failed.notes.append(str(error))
                plans.append(failed)

            print(
                f"\rChecked {completed}/{len(repositories)} repositories",
                end="",
                flush=True,
            )

    print()
    plans.sort(key=lambda plan: plan.repository.name.casefold())

    print("\nPlan:")
    for plan in plans:
        print(f"{describe(plan)}")
        for action in plan.actions:
            print(f"    {action}")
        for note in plan.notes:
            print(f"    NOTE: {note}")

    blocked = sum(plan.blocked for plan in plans)
    actionable = sum(bool(plan.actions) and not plan.blocked for plan in plans)
    print(
        f"\nSummary: {len(plans)} total, {actionable} with planned actions, {blocked} blocked."
    )

    if not args.apply:
        print(
            "\nDry run only. No changes made. Re-run with --apply to execute.")
        return 0

    print("\nApplying plan...")
    failures = 0
    applicable = [(index, plan) for index, plan in enumerate(plans, start=1)
                  if not plan.blocked and plan.actions]

    completed = 0
    with ThreadPoolExecutor(max_workers=args.apply_workers) as pool:
        futures = {
            pool.submit(
                apply_plan,
                plan,
                owner=args.owner,
                fetch_timeout=args.fetch_timeout,
                partial_fetch=args.partial_fetch,
            ): (index, plan)
            for index, plan in applicable
        }

        for future in as_completed(futures):
            _, plan = futures[future]
            completed += 1

            try:
                outcomes = future.result()
                print(f"[{completed}/{len(applicable)}] "
                      f"{plan.repository.name}: {'; '.join(outcomes)}")
            except (RuntimeError, subprocess.TimeoutExpired, OSError) as error:
                failures += 1
                print(f"[{completed}/{len(applicable)}] "
                      f"{plan.repository.name}: ERROR: {error}")

    print(f"\nFinished. {failures} repository operation(s) failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

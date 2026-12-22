#!/usr/bin/env python3
"""
Synchronize a local GitHub repository collection with an account's repository list.

Default behavior is a dry run. Pass --apply to make changes.

Safety properties:
- Synchronizes GitHub fork default branches with their upstream repositories when --apply is specified.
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
import time
import random


@dataclass(frozen=True)
class Repository:
    name: str
    is_fork: bool
    ssh_url: str
    default_branch: str
    default_branch_sha: str = ""
    parent_full_name: str = ""
    parent_ssh_url: str = ""
    parent_default_branch: str = ""
    parent_default_branch_sha: str = ""


@dataclass
class Plan:
    repository: Repository
    source: Path | None
    destination: Path
    actions: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    blocked: bool = False
    fork_sync_needed: bool = False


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
    attempts: int | None = None,
    base_delay: int = 5,
) -> subprocess.CompletedProcess[str]:
    """Retry transient command failures with exponential backoff.

    By default, transient failures are retried indefinitely.
    Pass attempts to impose an explicit retry limit.
    """

    transient_errors = (
        "http 408",
        "http 429",
        "http 500",
        "http 502",
        "http 503",
        "http 504",
        "bad gateway",
        "service unavailable",
        "gateway timeout",
        "rate limit",
        "secondary rate limit",
        "timed out",
        "timeout",
        "connection reset",
        "connection refused",
        "connection aborted",
        "temporary failure",
        "could not resolve host",
        "network is unreachable",
        "remote end closed connection",
        "tls handshake",
        "broken pipe",
        "early eof",
        "unexpected disconnect",
        "fetch-pack",
        "index-pack",
    )

    attempt = 0
    delay = base_delay

    while attempts is None or attempt < attempts:
        attempt += 1

        try:
            return run(command, timeout=timeout)

        except subprocess.TimeoutExpired:
            error = "Command timed out"

        except RuntimeError as exc:
            error = str(exc)

            if not any(marker in error.lower() for marker in transient_errors):
                raise

        if attempts is not None and attempt >= attempts:
            raise RuntimeError(
                f"Command failed after {attempt} attempts: {error}")

        wait = random.uniform(delay * 0.8, delay * 1.2)

        print(
            f"Transient failure on attempt {attempt}: {error}\n"
            f"Retrying in {wait:.1f} seconds...",
            file=sys.stderr,
        )

        time.sleep(wait)
        delay = min(delay * 2, 120)

    raise RuntimeError("Retry loop exited unexpectedly")


def discover_repositories(
    owner: str,
    timeout: int,
) -> list[Repository]:
    """Retrieve owned repositories and fork-parent metadata through GraphQL."""

    query = """
    query($owner: String!, $cursor: String) {
      repositoryOwner(login: $owner) {
        repositories(
          first: 50
          after: $cursor
          affiliations: [OWNER]
          orderBy: { field: NAME, direction: ASC }
        ) {
          nodes {
            name
            isFork
            sshUrl
            defaultBranchRef {
                name
                target {
                    ... on Commit {
                        oid
                    }
                }
            }
            parent {
              nameWithOwner
              sshUrl
              defaultBranchRef {
                name
                target {
                    ... on Commit {
                        oid
                    }
                }
              }
            }
          }
          pageInfo {
            hasNextPage
            endCursor
          }
        }
      }
    }
    """

    def fetch_page(cursor: str | None) -> dict[str, Any]:
        command = [
            "gh",
            "api",
            "graphql",
            "-f",
            f"query={query}",
            "-F",
            f"owner={owner}",
        ]

        if cursor is not None:
            command.extend(["-F", f"cursor={cursor}"])

        result = run_with_retry(command, timeout=timeout)
        payload = json.loads(result.stdout)

        if payload.get("errors"):
            raise RuntimeError(f"GitHub GraphQL errors: {payload['errors']}")

        connection = (payload.get("data", {}).get("repositoryOwner",
                                                  {}).get("repositories"))

        if connection is None:
            raise RuntimeError(
                f"GitHub returned no repository connection for {owner}.")

        return connection

    def make_repository(item: dict[str, Any]) -> Repository:
        branch_ref = item.get("defaultBranchRef") or {}
        branch_target = branch_ref.get("target") or {}
        parent = item.get("parent") or {}
        parent_branch = parent.get("defaultBranchRef") or {}
        parent_branch_target = parent_branch.get("target") or {}

        return Repository(
            name=item["name"],
            is_fork=bool(item.get("isFork")),
            ssh_url=item["sshUrl"],
            default_branch=branch_ref.get("name") or "",
            default_branch_sha=branch_target.get("oid") or "",
            parent_full_name=parent.get("nameWithOwner") or "",
            parent_ssh_url=parent.get("sshUrl") or "",
            parent_default_branch=parent_branch.get("name") or "",
            parent_default_branch_sha=(parent_branch_target.get("oid") or ""),
        )

    repositories: list[Repository] = []
    cursor: str | None = None
    page_count = 0

    while True:
        connection = fetch_page(cursor)
        nodes = connection.get("nodes") or []

        repositories.extend(
            make_repository(item) for item in nodes
            if item.get("name") and item.get("sshUrl"))

        page_count += 1
        page_info = connection["pageInfo"]

        print(
            f"\rRetrieved {len(repositories)} repositories "
            f"({page_count} GraphQL page(s))",
            end="",
            flush=True,
        )

        if not page_info["hasNextPage"]:
            break

        next_cursor = page_info.get("endCursor")

        if not next_cursor or next_cursor == cursor:
            raise RuntimeError(
                "GitHub pagination did not return a valid next cursor.")

        cursor = next_cursor

    if page_count:
        print()

    forks = [repo for repo in repositories if repo.is_fork]

    print(
        f"Found {len(repositories)} repositories, "
        f"including {len(forks)} forks. "
        f"Parent metadata retrieved with repository inventory.",
        flush=True,
    )

    return sorted(
        repositories,
        key=lambda repo: repo.name.casefold(),
    )


def git_output(path: Path, *args: str, timeout: int = 15) -> str:
    return run(["git", "-C", str(path), *args], timeout=timeout).stdout.strip()


def local_fork_sync_status(
    local: Path,
    repo: Repository,
    timeout: int,
) -> str:
    """Compare fetched fork and upstream branches using Git ancestry."""

    fork_ref = f"refs/remotes/origin/{repo.default_branch}"
    upstream_ref = f"refs/remotes/upstream/{repo.parent_default_branch}"

    def resolve_ref(ref: str) -> str:
        result = run(
            [
                "git",
                "-C",
                str(local),
                "rev-parse",
                "--verify",
                ref,
            ],
            timeout=timeout,
            check=False,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"Cannot compare fork: tracking ref {ref} is missing. "
                "Check the remote default branches and fetch refspecs.")

        return result.stdout.strip()

    fork_sha = resolve_ref(fork_ref)
    upstream_sha = resolve_ref(upstream_ref)

    if fork_sha == upstream_sha:
        return "identical"

    def is_ancestor(ancestor: str, descendant: str) -> bool:
        result = run(
            [
                "git",
                "-C",
                str(local),
                "merge-base",
                "--is-ancestor",
                ancestor,
                descendant,
            ],
            timeout=timeout,
            check=False,
        )

        if result.returncode not in (0, 1):
            detail = result.stderr.strip()
            raise RuntimeError(f"Git ancestry comparison failed: {detail}")

        return result.returncode == 0

    if is_ancestor(fork_ref, upstream_ref):
        return "behind"

    if is_ancestor(upstream_ref, fork_ref):
        return "ahead"

    return "diverged"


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


def get_remote_urls(local_repo: Path, timeout: int) -> dict[str, str]:
    result = run(
        ["git", "-C", str(local_repo), "remote", "-v"],
        timeout=timeout,
    )

    remote_urls = {}

    for line in result.stdout.splitlines():
        name, url, direction = line.split()
        if direction == "(fetch)":
            remote_urls[name] = url

    return remote_urls


def inspect_fork_sync(
    plan: Plan,
    timeout: int,
) -> None:
    """Determine whether a fork needs synchronization and inspect its tracking refs."""

    repo = plan.repository

    branches_match = (
        bool(repo.default_branch)
        and bool(repo.parent_default_branch)
        and repo.default_branch == repo.parent_default_branch
    )

    shas_available = (
        bool(repo.default_branch_sha)
        and bool(repo.parent_default_branch_sha)
    )

    plan.fork_sync_needed = (
        not branches_match
        or not shas_available
        or repo.default_branch_sha != repo.parent_default_branch_sha
    )

    if not plan.fork_sync_needed:
        plan.notes.append("Fork and upstream already have the same commit.")
        return

    if plan.source is None:
        plan.notes.append(
            "Fork synchronization required; clone will populate origin "
            "and upstream will be fetched during synchronization."
        )
        return

    plan.actions.append("CHECK_FORK_ANCESTRY")

    branches = (
        ("origin", repo.default_branch, repo.default_branch_sha),
        ("upstream", repo.parent_default_branch,
         repo.parent_default_branch_sha),
    )

    for remote, branch, github_sha in branches:
        if not branch:
            plan.notes.append(
                f"Cannot inspect {remote}: default branch unavailable."
            )
            continue

        local_sha = get_local_tracking_sha(
            plan.source,
            remote,
            branch,
            timeout,
        )

        if not github_sha or local_sha != github_sha:
            plan.actions.append(f"FETCH_{remote.upper()}")

    plan.notes.append(
        "Fork and upstream differ; stale tracking branches will be fetched "
        "before ancestry comparison."
    )


def resolve_repository_location(
    repo: Repository,
    source_root: Path,
) -> Plan:
    """Determine where a repository belongs and whether it can be used."""

    source, destination = repository_paths(repo, source_root)
    plan = Plan(
        repository=repo,
        source=None,
        destination=destination,
    )

    if source.exists() and destination.exists():
        plan.blocked = True
        plan.notes.append(
            f"Both source and destination exist: {source}; {destination}")
        return plan

    local = destination if destination.exists() else source

    if local.exists():
        if not is_git_repository(local):
            plan.blocked = True
            plan.notes.append(
                f"Repository path exists but is not a Git repository: {local}")
            return plan

        plan.source = local

        if local == source:
            plan.actions.append(f"MOVE {source} -> {destination}")

        return plan

    plan.actions.append(f"CLONE {repo.ssh_url} -> {destination}")


    return plan


def inspect_origin_configuration(
    plan: Plan,
    remote_urls: dict[str, str],
) -> None:
    """Plan safe origin configuration changes."""

    repo = plan.repository
    current_origin = remote_urls.get("origin")

    if current_origin is None:
        plan.actions.append(f"ADD_ORIGIN {repo.ssh_url}")
        return

    if normalize_github_url(current_origin) == normalize_github_url(
            repo.ssh_url):
        return

    backup_name = "previous-origin"

    if backup_name in remote_urls:
        previous_url = remote_urls[backup_name]

        if previous_url != current_origin:
            plan.blocked = True
            plan.notes.append(
                "Origin differs and previous-origin already contains "
                "a different URL.")
            return
    else:
        plan.actions.append(
            f"PRESERVE_ORIGIN {current_origin} as {backup_name}")

    plan.actions.append(f"CHANGE_ORIGIN {repo.ssh_url}")


def inspect_upstream_configuration(
    plan: Plan,
    remote_urls: dict[str, str],
) -> None:
    """Plan safe upstream configuration changes."""

    repo = plan.repository

    if not repo.parent_ssh_url:
        plan.notes.append("Could not identify upstream parent; "
                          "fork synchronization unavailable.")
        return

    current_upstream = remote_urls.get("upstream")

    if current_upstream is None:
        plan.actions.append(f"ADD_UPSTREAM {repo.parent_ssh_url}")
        return

    if normalize_github_url(current_upstream) == normalize_github_url(
            repo.parent_ssh_url):
        return

    if normalize_github_url(current_upstream) == normalize_github_url(
            repo.ssh_url):
        plan.actions.append(f"CHANGE_UPSTREAM {repo.parent_ssh_url}")
        return

    plan.blocked = True
    plan.notes.append(
        "Existing upstream remote points to an unrecognized repository; "
        "refusing to overwrite it.")


def inspect_regular_repository_freshness(
    plan: Plan,
    remote_urls: dict[str, str],
    timeout: int,
) -> None:
    """Determine whether a regular repository needs an origin fetch."""

    repo = plan.repository

    if not repo.default_branch:
        plan.notes.append("Default branch unavailable.")
        return

    if "origin" not in remote_urls:
        plan.actions.append("FETCH_ORIGIN --prune")
        return

    if not repo.default_branch_sha:
        plan.notes.append("Could not determine GitHub default-branch HEAD.")
        plan.actions.append("FETCH_ORIGIN --prune")
        return

    result = run(
        [
            "git",
            "-C",
            str(plan.source),
            "rev-parse",
            "--verify",
            f"refs/remotes/origin/{repo.default_branch}",
        ],
        timeout=timeout,
        check=False,
    )

    if (result.returncode != 0
            or result.stdout.strip() != repo.default_branch_sha):
        plan.actions.append("FETCH_ORIGIN --prune")
    else:
        plan.notes.append("Origin tracking branch already current.")






def inspect_repository(
    repo: Repository,
    source_root: Path,
    timeout: int,
) -> Plan:
    """Build a safe action plan for one repository."""

    plan = resolve_repository_location(repo, source_root)

    if plan.blocked:
        return plan

    if plan.source is None:
        if repo.is_fork and repo.parent_ssh_url:
            inspect_fork_sync(plan, timeout)
        return plan

    remote_urls = get_remote_urls(plan.source, timeout)

    inspect_origin_configuration(plan, remote_urls)

    if plan.blocked:
        return plan

    if repo.is_fork:
        inspect_upstream_configuration(plan, remote_urls)

        if plan.blocked:
            return plan

        if repo.parent_ssh_url:
            inspect_fork_sync(plan, timeout)
    else:
        inspect_regular_repository_freshness(
            plan,
            remote_urls,
            timeout,
        )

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
    status = ("BLOCKED" if plan.blocked else
              (", ".join(action.split()[0]
                         for action in plan.actions) or "SKIP"))
    return f"{status:18} {plan.repository.name}"


def merge_upstream(
    owner: str,
    repo: Repository,
    timeout: int,
) -> bool:
    """Synchronize a GitHub fork. Return False for merge conflicts."""

    try:
        run_with_retry([
            "gh",
            "api",
            "--method",
            "POST",
            f"repos/{owner}/{repo.name}/merge-upstream",
            "-f",
            f"branch={repo.default_branch}",
        ],
            timeout=timeout)

        return True

    except RuntimeError as error:
        if "HTTP 409" in str(error):
            return False
        raise


def get_local_tracking_sha(
    local: Path,
    remote: str,
    branch: str,
    timeout: int,
) -> str | None:
    """Return a local remote-tracking SHA, or None if it is missing."""

    ref = f"refs/remotes/{remote}/{branch}"

    result = run(
        [
            "git",
            "-C",
            str(local),
            "rev-parse",
            "--verify",
            ref,
        ],
        timeout=timeout,
        check=False,
    )

    if result.returncode != 0:
        return None

    return result.stdout.strip()


def fetch_default_branch(
    local: Path,
    remote: str,
    branch: str,
    timeout: int,
    partial: bool,
) -> None:
    """Fetch only one remote branch, updating its tracking ref."""

    if partial:
        run([
            "git",
            "-C",
            str(local),
            "config",
            f"remote.{remote}.promisor",
            "true",
        ])

        run([
            "git",
            "-C",
            str(local),
            "config",
            f"remote.{remote}.partialclonefilter",
            "blob:none",
        ])

    refspec = (f"+refs/heads/{branch}:refs/remotes/{remote}/{branch}")

    command = [
        "git",
        "-C",
        str(local),
        "fetch",
        "--no-tags",
        remote,
        refspec,
    ]

    if partial:
        command.append("--filter=blob:none")

    run_with_retry(command, timeout=timeout)


def synchronize_fork(
    local: Path,
    owner: str,
    repo: Repository,
    timeout: int,
    partial_fetch: bool,
    origin_already_fetched: bool = False,
) -> list[str]:
    """Fetch stale default branches, compare ancestry, and synchronize."""

    outcomes = []

    if not repo.default_branch or not repo.parent_default_branch:
        return ["SKIPPED synchronization (default branch unavailable)"]

    branches = [
        (
            "origin",
            repo.default_branch,
            repo.default_branch_sha,
            origin_already_fetched,
        ),
        (
            "upstream",
            repo.parent_default_branch,
            repo.parent_default_branch_sha,
            False,
        ),
    ]

    for remote, branch, github_sha, already_fetched in branches:
        local_sha = get_local_tracking_sha(
            local,
            remote,
            branch,
            timeout,
        )

        if github_sha and local_sha == github_sha:
            outcomes.append(f"SKIPPED {remote} fetch (already current)")
            continue

        if not github_sha and already_fetched and local_sha is not None:
            outcomes.append(
                f"SKIPPED {remote} fetch (clone already populated tracking ref)"
            )
            continue

        fetch_default_branch(
            local,
            remote,
            branch,
            timeout,
            partial_fetch,
        )
        outcomes.append(f"FETCHED {remote}")

    status = local_fork_sync_status(local, repo, timeout)

    if status in {"behind", "diverged"}:
        synchronized = merge_upstream(owner, repo, timeout)

        if synchronized:
            outcomes.append(
                f"SYNCHRONIZED GitHub fork ({repo.default_branch})")
        else:
            outcomes.append("SKIPPED GitHub synchronization (merge conflict)")

    elif status == "ahead":
        outcomes.append("SKIPPED GitHub synchronization (fork is ahead)")

    else:
        outcomes.append("SKIPPED GitHub synchronization (already current)")

    return outcomes


def apply_plan(plan: Plan, *, owner: str, fetch_timeout: int,
               partial_fetch: bool) -> list[str]:
    """Apply repository organization and upstream synchronization."""
    outcomes: list[str] = []

    if plan.blocked:
        return ["BLOCKED: " + "; ".join(plan.notes)]

    repo = plan.repository
    local = plan.source
    origin_already_fetched = local is None

    # Clone repositories that do not yet exist locally.
    if local is None:
        plan.destination.parent.mkdir(parents=True, exist_ok=True)

        command = [
            "git",
            "clone",
            "--origin",
            "origin",
            "--no-tags",
        ]

        if partial_fetch:
            command.append("--filter=blob:none")

        command.extend([
            repo.ssh_url,
            str(plan.destination),
        ])

        run_with_retry(command, timeout=fetch_timeout)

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

    remote_urls = get_remote_urls(local, fetch_timeout)

    if "origin" not in remote_urls:
        run(["git", "-C", str(local), "remote", "add", "origin", repo.ssh_url])
        outcomes.append("ADDED origin")

    else:
        current_origin = remote_urls["origin"]

        if normalize_github_url(current_origin) != normalize_github_url(
                repo.ssh_url):
            backup_name = "previous-origin"

            if backup_name in remote_urls:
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

    if repo.is_fork:
        if not repo.parent_ssh_url:
            return outcomes + ["SKIPPED upstream: parent unavailable"]

        remote_urls = get_remote_urls(local, fetch_timeout)

        if "upstream" not in remote_urls:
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

        elif normalize_github_url(
                remote_urls["upstream"]) != normalize_github_url(
                    repo.parent_ssh_url):

            if normalize_github_url(
                    remote_urls["upstream"]) != normalize_github_url(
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

        if repo.is_fork:
            if not plan.fork_sync_needed:
                outcomes.append("SKIPPED GitHub synchronization "
                                "(GitHub SHAs already match)")
                return outcomes

            outcomes.extend(
                synchronize_fork(local, owner, repo, fetch_timeout,
                                 partial_fetch, origin_already_fetched))

        return outcomes

    else:
        fetch_origin = any(
            action.startswith("FETCH_ORIGIN ") for action in plan.actions)

        if fetch_origin:
            fetch_remote(local, "origin", fetch_timeout, partial_fetch)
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
    parser.add_argument(
        "--src",
        type=Path,
        default=Path.home() / "src",
        help="Local source root (default: ~/src).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Concurrent repository inspection tasks (default: 8).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=15,
        help="Timeout in seconds for GitHub and short Git commands.",
    )
    parser.add_argument(
        "--fetch-timeout",
        type=int,
        default=1800,
        help="Timeout in seconds for clone and fetch operations.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Execute changes. Without this flag, only show the plan.",
    )
    parser.add_argument(
        "--partial-fetch",
        action="store_true",
        help="Use blob:none partial fetching for large repositories.",
    )
    parser.add_argument(
        "--apply-workers",
        type=int,
        default=4,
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
        repositories = discover_repositories(
            args.owner,
            args.timeout,
        )
    except (RuntimeError, json.JSONDecodeError,
            subprocess.TimeoutExpired) as error:
        print(f"ERROR: repository discovery failed: {error}", file=sys.stderr)
        return 1

    print(f"Found {len(repositories)} repositories. "
          "Checking local repository state...")
    plans: list[Plan] = []
    completed = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                inspect_repository,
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
    applicable = [
        (index, plan) for index, plan in enumerate(plans, start=1)
        if not plan.blocked and (plan.actions or plan.fork_sync_needed)
    ]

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

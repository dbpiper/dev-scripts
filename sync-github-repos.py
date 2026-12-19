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


@dataclass(frozen=True)
class Repository:
    name: str
    is_fork: bool
    ssh_url: str
    default_branch: str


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
            f"Command failed ({result.returncode}): {shlex.join(command)}"
            + (f"\n{detail}" if detail else "")
        )
    return result


def discover_repositories(owner: str, timeout: int) -> list[Repository]:
    fields = "name,isFork,sshUrl,defaultBranchRef"
    result = run(
        [
            "gh", "repo", "list", owner,
            "--limit", "1000",
            "--json", fields,
        ],
        timeout=timeout,
    )
    payload = json.loads(result.stdout)
    repositories: list[Repository] = []

    for item in payload:
        branch_ref = item.get("defaultBranchRef") or {}
        name = item.get("name")
        ssh_url = item.get("sshUrl")
        branch = branch_ref.get("name")
        if not name or not ssh_url:
            continue
        repositories.append(
            Repository(
                name=name,
                is_fork=bool(item.get("isFork")),
                ssh_url=ssh_url,
                default_branch=branch or "",
            )
        )

    return sorted(repositories, key=lambda repo: repo.name.casefold())


def git_output(path: Path, *args: str, timeout: int = 15) -> str:
    return run(["git", "-C", str(path), *args], timeout=timeout).stdout.strip()


def is_git_repository(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    result = run(
        ["git", "-C", str(path), "rev-parse", "--is-inside-work-tree"],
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
    endpoint = (
        f"repos/{owner}/{repo.name}/commits/"
        f"{repo.default_branch}"
    )
    result = run(
        ["gh", "api", endpoint, "--jq", ".sha"],
        timeout=timeout,
        check=False,
    )
    if result.returncode != 0:
        return None
    sha = result.stdout.strip()
    return sha if sha else None


def inspect_repository(
    owner: str,
    repo: Repository,
    source_root: Path,
    timeout: int,
) -> Plan:
    source, destination = repository_paths(repo, source_root)
    plan = Plan(repository=repo, source=None, destination=destination)

    if destination.exists():
        if not is_git_repository(destination):
            plan.blocked = True
            plan.notes.append(f"Destination exists but is not a Git repository: {destination}")
            return plan
        plan.source = destination
    elif source.exists():
        if not is_git_repository(source):
            plan.blocked = True
            plan.notes.append(f"Source exists but is not a Git repository: {source}")
            return plan
        plan.source = source
        plan.actions.append(f"MOVE {source} -> {destination}")
    else:
        plan.actions.append(f"CLONE {repo.ssh_url} -> {destination}")
        return plan

    local = plan.source
    assert local is not None

    remotes = run(["git", "-C", str(local), "remote"], timeout=timeout).stdout.split()
    if "origin" not in remotes:
        plan.actions.append(f"ADD_ORIGIN {repo.ssh_url}")
    else:
        current_origin = git_output(local, "remote", "get-url", "origin", timeout=timeout)
        if normalize_github_url(current_origin) != normalize_github_url(repo.ssh_url):
            backup_name = "upstream" if "upstream" not in remotes else "previous-origin"
            if backup_name in remotes:
                previous_url = git_output(
                    local, "remote", "get-url", backup_name, timeout=timeout
                )
                if previous_url != current_origin:
                    plan.blocked = True
                    plan.notes.append(
                        f"Origin differs, and remote '{backup_name}' already exists "
                        "with a different URL; refusing to overwrite it."
                    )
                    return plan
            plan.actions.append(
                f"PRESERVE_ORIGIN {current_origin} as {backup_name}"
            )
            plan.actions.append(f"CHANGE_ORIGIN {repo.ssh_url}")

    plan.local_head = run(
        ["git", "-C", str(local), "rev-parse", "HEAD"],
        timeout=timeout,
        check=False,
    ).stdout.strip() or None

    plan.remote_head = remote_head(owner, repo, timeout)
    if plan.remote_head is None:
        plan.notes.append("Could not determine GitHub default-branch HEAD; fetch decision deferred.")
    elif plan.local_head == plan.remote_head:
        plan.notes.append("Local HEAD matches GitHub default-branch HEAD; no fetch needed.")
    else:
        plan.actions.append("FETCH --all --prune (fetch only; no merge or reset)")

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
    status = "BLOCKED" if plan.blocked else (
        ", ".join(action.split()[0] for action in plan.actions) or "SKIP"
    )
    return f"{status:18} {plan.repository.name}"


def apply_plan(plan: Plan, *, fetch_timeout: int) -> list[str]:
    """Apply one plan. Returns human-readable outcomes."""
    outcomes: list[str] = []
    if plan.blocked:
        return ["BLOCKED: " + "; ".join(plan.notes)]

    repo = plan.repository
    local = plan.source

    if local is None:
        plan.destination.parent.mkdir(parents=True, exist_ok=True)
        run(
            ["git", "clone", "--origin", "origin", repo.ssh_url, str(plan.destination)],
            timeout=fetch_timeout,
        )
        return [f"CLONED {repo.name}"]

    if local != plan.destination:
        if plan.destination.exists():
            return [f"BLOCKED: destination already exists: {plan.destination}"]
        plan.destination.parent.mkdir(parents=True, exist_ok=True)
        local.rename(plan.destination)
        local = plan.destination
        outcomes.append(f"MOVED {repo.name}")

    remotes = run(["git", "-C", str(local), "remote"]).stdout.split()
    if "origin" not in remotes:
        run(["git", "-C", str(local), "remote", "add", "origin", repo.ssh_url])
        outcomes.append("ADDED origin")
    else:
        current_origin = git_output(local, "remote", "get-url", "origin")
        if normalize_github_url(current_origin) != normalize_github_url(repo.ssh_url):
            backup_name = "upstream" if "upstream" not in remotes else "previous-origin"
            if backup_name in remotes:
                previous_url = git_output(local, "remote", "get-url", backup_name)
                if previous_url != current_origin:
                    return outcomes + [
                        f"BLOCKED: refusing to overwrite existing remote {backup_name}"
                    ]
            else:
                run(["git", "-C", str(local), "remote", "add", backup_name, current_origin])
                outcomes.append(f"PRESERVED old origin as {backup_name}")
            run(["git", "-C", str(local), "remote", "set-url", "origin", repo.ssh_url])
            outcomes.append("UPDATED origin")

    if plan.remote_head and plan.local_head != plan.remote_head:
        run(
            ["git", "-C", str(local), "fetch", "--all", "--prune"],
            timeout=fetch_timeout,
        )
        outcomes.append("FETCHED remotes")
    elif plan.remote_head is None:
        outcomes.append("SKIPPED fetch: remote HEAD unavailable")
    else:
        outcomes.append("SKIPPED fetch: already current")

    return outcomes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Safely organize and fetch your GitHub repositories."
    )
    parser.add_argument("--owner", default="dbpiper", help="GitHub account or organization.")
    parser.add_argument("--src", type=Path, default=Path.home() / "src",
                        help="Local source root (default: ~/src).")
    parser.add_argument("--workers", type=int, default=4,
                        help="Concurrent GitHub HEAD checks (default: 4).")
    parser.add_argument("--timeout", type=int, default=15,
                        help="Timeout in seconds for GitHub and short Git commands.")
    parser.add_argument("--fetch-timeout", type=int, default=300,
                        help="Timeout in seconds for clone and fetch operations.")
    parser.add_argument("--apply", action="store_true",
                        help="Execute changes. Without this flag, only show the plan.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        print("ERROR: --workers must be at least 1.", file=sys.stderr)
        return 2

    source_root = args.src.expanduser().resolve()
    print(f"Discovering repositories for {args.owner}...")
    try:
        repositories = discover_repositories(args.owner, args.timeout)
    except (RuntimeError, json.JSONDecodeError, subprocess.TimeoutExpired) as error:
        print(f"ERROR: repository discovery failed: {error}", file=sys.stderr)
        return 1

    print(f"Found {len(repositories)} repositories. Checking local state and remote HEADs...")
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
            ): repo
            for repo in repositories
        }
        for future in as_completed(futures):
            repo = futures[future]
            completed += 1
            try:
                plans.append(future.result())
            except (RuntimeError, subprocess.TimeoutExpired, OSError) as error:
                destination = (
                    source_root / ("forks" if repo.is_fork else "") / repo.name
                )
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
    print(f"\nSummary: {len(plans)} total, {actionable} with planned actions, {blocked} blocked.")

    if not args.apply:
        print("\nDry run only. No changes made. Re-run with --apply to execute.")
        return 0

    print("\nApplying plan...")
    failures = 0
    for index, plan in enumerate(plans, start=1):
        if plan.blocked or not plan.actions:
            continue
        try:
            outcomes = apply_plan(plan, fetch_timeout=args.fetch_timeout)
            print(f"[{index}/{len(plans)}] {plan.repository.name}: " + "; ".join(outcomes))
        except (RuntimeError, subprocess.TimeoutExpired, OSError) as error:
            failures += 1
            print(f"[{index}/{len(plans)}] {plan.repository.name}: ERROR: {error}")

    print(f"\nFinished. {failures} repository operation(s) failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

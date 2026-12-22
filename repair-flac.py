
#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import tempfile

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TypeVar


T = TypeVar("T")

LOGGER = logging.getLogger("flac-repair")


@dataclass(frozen=True)
class Picture:
    picture_type: int
    mime: str
    description: str
    width: int
    height: int
    depth: int
    colors: int
    data: bytes


@dataclass(frozen=True)
class Metadata:
    tags: Path
    pictures: tuple[Picture, ...]


@dataclass(frozen=True)
class RepairResult:
    path: Path
    status: str
    detail: str


def run(
    *command: str,
    stdout: int | None = None,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        check=True,
        stdout=stdout,
        stderr=subprocess.PIPE,
    )


def metaflac(*args: str) -> str:
    result = run("metaflac", *args, stdout=subprocess.PIPE)
    return result.stdout.decode("utf-8", errors="replace")


def total_samples(path: Path) -> int:
    return int(metaflac("--show-total-samples", str(path)).strip())



def metadata_blocks(path: Path) -> list[str]:
    output = metaflac("--list", str(path))
    blocks = []

    for section in output.split("METADATA block #")[1:]:
        lines = section.splitlines()

        for line in lines:
            if line.strip().startswith("type:"):
                blocks.append(line.strip())
                break

    return blocks

def field(block: str, name: str) -> str:
    prefix = f"  {name}:"
    for line in block.splitlines():
        if line.startswith(prefix):
            return line[len(prefix):].strip()
    raise ValueError(f"Missing picture field: {name}")

def integer_field(block: str, name: str) -> int:
    return int(field(block, name).split()[0])

def export_metadata(path: Path, workspace: Path) -> Metadata:
    tags = workspace / "tags.txt"

    run(
        "metaflac",
        f"--export-tags-to={tags}",
        str(path),
    )

    output = metaflac("--list", "--block-type=PICTURE", str(path))

    blocks = output.split("METADATA block #")
    pictures = []

    for block in blocks:
        if "type: 6 (PICTURE)" not in block:
            continue

        block_number = int(block.splitlines()[0].strip())


        picture_type = int(
            next(
                line.split("type: ")[1].split()[0]
                for line in block.splitlines()
                if "type: " in line and "(Cover" in line
            )
        )


        mime = field(block, "MIME type")
        description = field(block, "description")
        width = integer_field(block,("width"))
        height = integer_field(block, "height")
        depth = integer_field(block, "depth")
        colors = integer_field(block, "colors")

        image_path = workspace / f"picture-{len(pictures)}"

        run(
            "metaflac",
            f"--block-number={block_number}",
            f"--export-picture-to={image_path}",
            str(path),
        )

        pictures.append(
            Picture(
                picture_type,
                mime,
                description,
                width,
                height,
                depth,
                colors,
                image_path.read_bytes(),
            )
        )

    return Metadata(tags, tuple(pictures))


def restore_metadata(
    metadata: Metadata,
    output: Path,
    workspace: Path,
) -> None:
    run(
        "metaflac",
        f"--import-tags-from={metadata.tags}",
        str(output),
    )

    for index, picture in enumerate(metadata.pictures):
        image_path = workspace / f"restore-picture-{index}"
        image_path.write_bytes(picture.data)

        spec = (
            f"{picture.picture_type}|{picture.mime}|"
            f"{picture.description}|"
            f"{picture.width}x{picture.height}x"
            f"{picture.depth}/{picture.colors}|{image_path}"
        )

        run(
            "metaflac",
            f"--import-picture-from={spec}",
            str(output),
        )


def decode_pcm(path: Path, destination: Path) -> None:
    with destination.open("wb") as output:
        run(
            "flac",
            "-d",
            "-c",
            "--force-raw-format",
            "--endian=little",
            "--sign=signed",
            str(path),
            stdout=output,
        )


def verify_pcm(original: Path, rebuilt: Path, workspace: Path) -> None:
    original_pcm = workspace / "original.pcm"
    rebuilt_pcm = workspace / "rebuilt.pcm"

    decode_pcm(original, original_pcm)
    decode_pcm(rebuilt, rebuilt_pcm)

    if original_pcm.stat().st_size != rebuilt_pcm.stat().st_size:
        raise ValueError("Decoded PCM sizes differ")

    if not files_equal(original_pcm, rebuilt_pcm):
        raise ValueError("Decoded PCM differs")

    original_pcm.unlink()
    rebuilt_pcm.unlink()


def files_equal(left: Path, right: Path) -> bool:
    with left.open("rb") as a, right.open("rb") as b:
        while True:
            chunk_a = a.read(1024 * 1024)
            chunk_b = b.read(1024 * 1024)

            if chunk_a != chunk_b:
                return False

            if not chunk_a:
                return True


def check_supported_blocks(path: Path) -> None:
    blocks = metadata_blocks(path)

    # STREAMINFO, SEEKTABLE, VORBIS_COMMENT, PICTURE and PADDING
    supported = {
        "type: 0 (STREAMINFO)",
        "type: 1 (PADDING)",
        "type: 3 (SEEKTABLE)",
        "type: 4 (VORBIS_COMMENT)",
        "type: 6 (PICTURE)",
    }

    unsupported = [
        block for block in blocks
        if block not in supported
    ]

    if unsupported:
        raise ValueError(
            "Unsupported metadata blocks: " + ", ".join(unsupported)
        )


def repair(path: Path) -> RepairResult:
    path = path.resolve()
    backup = path.with_name(path.name + ".original")

    if total_samples(path) != 0:
        return RepairResult(path, "skipped", "STREAMINFO is healthy")

    if backup.exists():
        raise FileExistsError(f"Backup already exists: {backup}")

    check_supported_blocks(path)

    with tempfile.TemporaryDirectory(
        prefix="flac-repair-"
    ) as temporary:
        workspace = Path(temporary)

        metadata = export_metadata(path, workspace)

        wav = workspace / "audio.wav"
        rebuilt = path.with_name(path.name + ".repairing")

        try:
            LOGGER.info("Decoding %s", path.name)

            run(
                "flac",
                "-d",
                "--force",
                f"--output-name={wav}",
                str(path),
            )

            LOGGER.info("Encoding %s", path.name)

            run(
                "flac",
                "-8",
                "--verify",
                f"--output-name={rebuilt}",
                str(wav),
            )

            restore_metadata(metadata, rebuilt, workspace)

            run("flac", "-t", str(rebuilt))

            if total_samples(rebuilt) == 0:
                raise ValueError("Rebuilt STREAMINFO still has zero samples")

            LOGGER.info("Comparing decoded PCM for %s", path.name)

            verify_pcm(path, rebuilt, workspace)

            # Preserve original file and permissions.
            shutil.copy2(path, backup)

            # Atomic replacement on the same filesystem.
            os.replace(rebuilt, path)

            LOGGER.info("Repaired %s", path.name)

            return RepairResult(
                path,
                "repaired",
                f"Backup: {backup}",
            )

        finally:
            rebuilt.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Repair FLAC files with invalid STREAMINFO sample counts"
    )

    parser.add_argument(
        "directory",
        type=Path,
        help="Directory to scan recursively",
    )

    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan subdirectories",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if not args.directory.is_dir():
        parser.error("Directory does not exist")

    files = (
        args.directory.rglob("*.flac")
        if args.recursive
        else args.directory.glob("*.flac")
    )

    results: list[RepairResult] = []

    for path in sorted(files):
        try:
            results.append(repair(path))
        except Exception as error:
            LOGGER.exception("Failed to repair %s", path)
            results.append(
                RepairResult(path, "failed", str(error))
            )

    report = [
        {
            "path": str(result.path),
            "status": result.status,
            "detail": result.detail,
        }
        for result in results
    ]

    report_path = args.directory / "flac-repair-report.json"
    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    for result in results:
        print(f"{result.status.upper():8} {result.path.name}: {result.detail}")

    print(f"\nReport: {report_path}")

    return int(any(result.status == "failed" for result in results))


if __name__ == "__main__":
    raise SystemExit(main())

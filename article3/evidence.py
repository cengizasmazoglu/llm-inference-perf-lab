import argparse
import os
import re
import tarfile
from pathlib import Path, PurePosixPath

from .runtime import file_digest


# Only runner-created data is admissible. Snapshots, caches, env dumps and
# provider response bodies are outside the evidence tree.
EXTENSIONS = {".json", ".log", ".txt", ".prom", ".csv", ".yml", ".nsys-rep"}
SECRET_NAME = re.compile(r"(?i)(^\.|credentials|api[_-]?key|secret|id_rsa|id_ed25519|private[_-]?key)")
SECRET_LINE = re.compile(
    rb"(?im)-----BEGIN [A-Z ]*PRIVATE KEY-----"
    rb"|(?:Authorization\s*:\s*Bearer\s+)[A-Za-z0-9._-]{8,}"
    rb"|(?:RUNPOD_API_KEY|HF_TOKEN|AWS_SECRET_ACCESS_KEY|OPENAI_API_KEY)"
    rb'''["']?\s*[:=]\s*["']?[A-Za-z0-9/+._-]{8,}'''
)


def ensure_safe_name(relative):
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("unsafe evidence member path")
    if any(SECRET_NAME.search(part) for part in relative.parts):
        raise ValueError("unexpected credential-like path in evidence")


def check_text(stream):
    tail = b""
    while chunk := stream.read(65536):
        data = tail + chunk
        if SECRET_LINE.search(data):
            raise ValueError("credential-like text detected; archive withheld")
        tail = data[-512:]


def package(run, out):
    run = run.resolve()
    out = out.resolve()
    if not run.is_dir() or out.is_relative_to(run):
        raise ValueError("archive must be outside the evidence directory")
    ensure_safe_name(PurePosixPath(run.name))
    out.mkdir(parents=True, exist_ok=True)
    archive = out / f"{run.name}.tar.gz"
    checksum = archive.with_name(archive.name + ".sha256")
    if archive.exists() or checksum.exists():
        raise FileExistsError("archive already exists")
    staging = archive.with_name(archive.name + ".tmp")
    with staging.open("xb") as output:
        try:
            with tarfile.open(fileobj=output, mode="w:gz", compresslevel=1) as tar:
                for path in sorted(run.rglob("*")):
                    relative = path.relative_to(run.parent)
                    ensure_safe_name(PurePosixPath(relative.as_posix()))
                    if path.is_symlink() or not (path.is_dir() or path.is_file()):
                        raise ValueError("unsupported artifact type")
                    if path.is_dir():
                        continue
                    if path.suffix not in EXTENSIONS:
                        raise ValueError("unexpected evidence extension")
                    with path.open("rb") as stream:
                        check_text(stream)
                    tar.add(path, arcname=relative.as_posix(), recursive=False)
            output.flush()
            digest = file_digest(staging)
            # Hard-link publication fails if another process already published.
            os.link(staging, archive)
            with checksum.open("x") as stream:
                stream.write(f"{digest}  {archive.name}\n")
        finally:
            staging.unlink()
    return archive


def verify(archive):
    checksum = archive.with_name(archive.name + ".sha256")
    digest, name = checksum.read_text().split()
    if name != archive.name or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("invalid archive checksum file")
    if digest != file_digest(archive):
        raise ValueError("archive SHA-256 mismatch")


def extract(archive, dest):
    verify(archive)
    with tarfile.open(archive) as tar:
        roots = set()
        seen = set()
        for member in tar.getmembers():
            path = PurePosixPath(member.name)
            ensure_safe_name(path)
            if not member.isfile() or len(path.parts) < 2 or path in seen:
                raise ValueError("archive contains an unsafe or duplicate member")
            if path.suffix not in EXTENSIONS:
                raise ValueError("archive contains an unexpected evidence extension")
            seen.add(path)
            roots.add(path.parts[0])
        if len(roots) != 1:
            raise ValueError("expected one archive root")
        root = dest / roots.pop()
        root.mkdir(parents=True, exist_ok=False)
        tar.extractall(dest, filter="data")
    return root


def main():
    parser = argparse.ArgumentParser(description="Package or verify Article #3 evidence")
    parser.add_argument("action", choices=("package", "verify", "extract"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, nargs="?")
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.source)
        print("SHA-256 verified")
    else:
        if args.destination is None:
            parser.error("destination is required")
        action = package if args.action == "package" else extract
        print(action(args.source, args.destination))


if __name__ == "__main__":
    main()

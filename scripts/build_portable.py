"""Bundle the locked Windows runtime with the official Python embeddable distribution."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import urllib.request
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def extract_python(version: str, cache: Path, app: Path) -> None:
    archive = cache / f"python-{version}-embed-amd64.zip"
    if not archive.is_file():
        url = f"https://www.python.org/ftp/python/{version}/{archive.name}"
        print(f"Downloading {url}", flush=True)
        part = archive.with_suffix(".zip.part")
        urllib.request.urlretrieve(url, part)
        part.replace(archive)

    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(app)

    (pth,) = app.glob("python*._pth")
    lines = pth.read_text(encoding="utf-8").splitlines()
    paths = [line for line in lines if line and not line.startswith("#") and line != "import site"]
    pth.write_text("\n".join([*paths, r"Lib\site-packages", "import site", ""]), encoding="utf-8")


def install_packages(version: str, app: Path) -> None:
    requirements = subprocess.check_output(
        ["uv", "export", "--frozen", "--no-dev", "--no-hashes", "--no-emit-project"],
        cwd=ROOT,
    )
    packages = app / "Lib" / "site-packages"
    subprocess.run(
        ["uv", "pip", "install", "--target", packages, "--python-version", version,
         "--python-platform", "x86_64-pc-windows-msvc",
         "--no-deps", "-r", "-", "."],
        cwd=ROOT, input=requirements, check=True,
    )

    # uv's CLI launchers and local build metadata refer to the build machine.
    if (packages / "bin").is_dir():
        shutil.rmtree(packages / "bin")
    (packages / ".lock").unlink(missing_ok=True)
    for metadata in packages.glob("voiceflow-*.dist-info/*.json"):
        metadata.unlink()

    subprocess.run(
        [app / "python.exe", "-B", "-c",
         "import sys, pathlib, voiceflow; "
         "assert not sys.flags.no_site and pathlib.Path(voiceflow.__file__).parents[1] "
         "== pathlib.Path(sys.executable).parent / 'Lib' / 'site-packages'"],
        check=True,
    )


def write_bundle(stage: Path, output: Path) -> None:
    for name in ("windows.ps1", "create_shortcut.py"):
        shutil.copy2(SCRIPTS / name, stage)
    launcher = (SCRIPTS / "portable" / "launcher.bat").read_text(encoding="ascii")
    for name in ("install", "uninstall"):
        shutil.copy2(SCRIPTS / "portable" / f"{name}.ps1", stage)
        (stage / f"{name}.bat").write_text(launcher, encoding="ascii", newline="\r\n")
    for name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        shutil.copy2(ROOT / name, stage / "app")

    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for file in sorted(stage.rglob("*")):
            if file.is_file() and file.suffix != ".pyc" and "__pycache__" not in file.parts:
                bundle.write(file, file.relative_to(stage))
    with output.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    Path(f"{output}.sha256").write_text(f"{digest}  {output.name}\n", encoding="utf-8")
    print(f"Built {output} ({output.stat().st_size:,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python-version", default="3.12.10")
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "VoiceFlow-win-x64.zip")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".build_cache")
    parser.add_argument("--keep-staging", action="store_true")
    args = parser.parse_args()

    cache = args.cache_dir.resolve()
    stage = cache / f"staging-{uuid.uuid4().hex}"
    stage.mkdir(parents=True)
    try:
        extract_python(args.python_version, cache, stage / "app")
        install_packages(args.python_version, stage / "app")
        write_bundle(stage, args.output)
    finally:
        if args.keep_staging:
            print(f"Staging: {stage}")
        else:
            shutil.rmtree(stage)


if __name__ == "__main__":
    main()

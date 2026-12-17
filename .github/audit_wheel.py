"""Audit an isolated installation of the candidate or its verified PyPI release."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import tomllib
from urllib.error import HTTPError
from urllib.request import urlopen
import venv


def fetch_release(project, dist, target):
    url = f"https://pypi.org/pypi/{project['name']}/{project['version']}/json"
    expected = {p.name: p for p in dist.iterdir() if p.is_file()}
    for _ in range(12):
        try:
            with urlopen(url, timeout=30) as response:
                files = {f["filename"]: f for f in json.load(response)["urls"]}
            if set(files) == set(expected):
                break
        except HTTPError as exc:
            if exc.code != 404:
                raise
        time.sleep(10)
    else:
        raise SystemExit("PyPI release files do not match the candidate")

    for name, candidate in expected.items():
        info = files[name]
        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        if info["yanked"] or info["digests"]["sha256"] != digest:
            raise SystemExit(f"Yanked release or digest mismatch for {name}")
        with urlopen(info["url"], timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"Downloaded bytes differ for {name}")
        (target / name).write_bytes(data)
        print(f"Verified {name} sha256={digest}")


def audit(wheel, module, extras, output):
    with tempfile.TemporaryDirectory() as env:
        venv.create(env, with_pip=False)
        python = Path(env) / "bin/python"
        pip = [sys.executable, "-m", "pip", "--python", str(python)]
        requirement = f"{wheel}[{','.join(extras)}]" if extras else str(wheel)
        subprocess.run([*pip, "install", requirement], check=True)
        subprocess.run([*pip, "check"], check=True)
        subprocess.run([python, "-I", "-c", f"import {module}"], check=True)

        # The consumer has no pip, test runner or scanner. Capture every installed
        # component, including the candidate, independently of the tools environment.
        pins = Path(f"{output}.txt")
        with pins.open("w") as stream:
            subprocess.run([*pip, "list", "--format=freeze"], stdout=stream, check=True)
        if not pins.read_text().strip():
            raise SystemExit("Empty dependency inventory")
        # OSV can query versions before they are available from the PyPI index.
        report = Path(f"{output}.cdx.json")
        result = subprocess.run([
            sys.executable, "-m", "pip_audit", "--strict", "-s", "osv",
            "--disable-pip", "--no-deps", "-r", str(pins),
            "-f", "cyclonedx-json", "-o", str(report),
        ])
        if result.returncode:
            return result.returncode
        verify_inventory(report, pins)
        return 0


def verify_inventory(report, pins):
    inventory = json.loads(report.read_text())
    resolved = {f"{c['name']}=={c['version']}" for c in inventory["components"]}
    if resolved != set(pins.read_text().splitlines()):
        raise SystemExit("CycloneDX inventory differs from the installed packages")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    parser.add_argument("--output", type=Path, default=Path("security"))
    parser.add_argument("--published", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = tomllib.loads((args.package / "pyproject.toml").read_text())
    project = metadata["project"]
    module, = metadata["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
    extras = sorted(project.get("optional-dependencies", {}))

    with tempfile.TemporaryDirectory() as downloaded:
        dist = args.dist
        if args.published:
            dist = Path(downloaded)
            fetch_release(project, args.dist, dist)
        wheel, = dist.glob("*.whl")
        if not wheel.name.startswith(f"{project['name'].replace('-', '_')}-{project['version']}-"):
            raise SystemExit("Candidate wheel does not match package metadata")
        failed = False
        for profile in ([[], extras] if extras else [[]]):
            output = args.output / f"{wheel.stem}-{'-'.join(profile) or 'base'}"
            if audit(wheel, Path(module).name, profile, output):
                failed = True
        if failed:
            raise SystemExit("Dependency audit failed. Inspect the logs and CycloneDX reports.")


if __name__ == "__main__":
    main()

"""Audit an isolated installation of the candidate or its verified PyPI release."""

import argparse
import hashlib
import json
import os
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


def audit(wheel, module, extras, output, *, maintenance=False):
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
        name, version = wheel.name.split("-")[:2]
        if f"{name.replace('_', '-')}=={version}" not in pins.read_text().splitlines():
            raise SystemExit("Installed inventory is missing the candidate wheel")
        # OSV can query versions before they are available from the PyPI index.
        report = Path(f"{output}.cdx.json")
        report.unlink(missing_ok=True)  # Never reuse a previous report on scanner failure.
        result = subprocess.run([
            sys.executable, "-m", "pip_audit", "--strict", "-s", "osv",
            "--disable-pip", "--no-deps", "-r", str(pins),
            "-f", "cyclonedx-json", "-o", str(report),
        ])
        inventory = verify_inventory(report, pins, result.returncode)
        findings = inventory.get("vulnerabilities", [])
        if maintenance and len(findings) == 1:
            installed = json.loads(subprocess.check_output([*pip, "inspect"]))
            return inventory, installed, extras
        message = f"{output.name} — runtime findings {len(findings)}"
        print(message)
        if summary := os.getenv("GITHUB_STEP_SUMMARY"):
            with open(summary, "a") as stream:
                print(message, file=stream)
        return inventory, None, extras


def verify_inventory(report, pins, status):
    inventory = json.loads(report.read_text())
    components = inventory["components"]
    resolved = {f"{c['name']}=={c['version']}" for c in components}
    if (inventory["bomFormat"] != "CycloneDX" or not components
            or len(resolved) != len(components)
            or resolved != set(pins.read_text().splitlines())):
        raise SystemExit("Invalid CycloneDX inventory or mismatch with installed packages")
    findings = inventory.get("vulnerabilities", [])
    if not isinstance(findings, list) or status != int(bool(findings)):
        raise SystemExit("pip-audit status and CycloneDX findings disagree")
    return inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    parser.add_argument("--output", type=Path, default=Path("security"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--published", action="store_true")
    mode.add_argument("--maintenance", action="store_true", help="Review upstream blockers on source builds only")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = tomllib.loads((args.package / "pyproject.toml").read_text())
    project = metadata["project"]
    module, = metadata["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
    extras = sorted(project.get("optional-dependencies", {}))
    required = {"dtelecom-agents": {"llm", "memory"}, "dtelecom-pipecat": {"rtc"}}[project["name"]]
    if not required.issubset(extras):
        raise SystemExit("Required optional audit profile is missing")

    maintenance = args.maintenance and args.package == Path("pipecat")
    if maintenance and (project["name"] != "dtelecom-pipecat" or extras != ["rtc"]):
        raise SystemExit("Review the changed Pipecat audit profiles")

    with tempfile.TemporaryDirectory() as downloaded:
        dist = args.dist
        if args.published:
            dist = Path(downloaded)
            fetch_release(project, args.dist, dist)
        wheel, = dist.glob("*.whl")
        if not wheel.name.startswith(f"{project['name'].replace('-', '_')}-{project['version']}-"):
            raise SystemExit("Candidate wheel does not match package metadata")
        profiles = []
        for profile in ([[], extras] if extras else [[]]):
            output = args.output / f"{wheel.stem}-{'-'.join(profile) or 'base'}"
            profiles.append(audit(wheel, Path(module).name, profile, output, maintenance=maintenance))
        # Collect both reports before deciding whether any failures are actionable.
        for inventory, installed, profile in profiles:
            if not inventory.get("vulnerabilities"):
                continue
            if maintenance and installed is not None:
                from pipecat_maintenance import reviewed
                if reviewed(inventory, installed, profile):
                    continue
            raise SystemExit("Dependency audit failed. Inspect the logs and CycloneDX reports.")


if __name__ == "__main__":
    main()

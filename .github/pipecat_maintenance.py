"""One reviewed PyPI dependency path for maintenance scans only.

Review owner: dTelecom Python SDK maintainers. Pipecat 1.17 requires Pillow
for its core modules. No ImageMath use was found in the SDK or Pipecat wheel.
Indirect exposure is still possible. Remove this record once the graph clears.
"""

from datetime import date, datetime, timezone
from functools import cache
import json
import os
import platform
from urllib.request import urlopen

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version


REVIEW_BY = date(2027, 1, 22)
ADVISORY = "GHSA-rr9w-vmjp-9cg9"
CVE = "CVE-2026-137940"
PILLOW = "13.0.0"
PIPECAT = "1.17.0"
PATH = {
    ("dtelecom-pipecat", "pipecat-ai"): SpecifierSet(">=1.17.0,<1.18"),
    ("pipecat-ai", "pillow"): SpecifierSet(">=11.1.0,<14"),
}


def pypi(project):
    with urlopen(f"https://pypi.org/pypi/{project}/json", timeout=30) as response:
        return json.load(response)


@cache
def check_upstream():
    # The resolver runs afresh for each profile. Also catch stale pins and
    # newly eligible versions before allowing a previously reviewed result.
    record = pypi(f"pillow/{PILLOW}")
    issues = record["vulnerabilities"]
    if (record["info"]["version"] != PILLOW or len(issues) != 1
            or issues[0]["id"] != ADVISORY or CVE not in issues[0]["aliases"]
            or issues[0]["withdrawn"] is not None
            or not isinstance(issues[0]["fixed_in"], list)
            or any(Version(v) in PATH["pipecat-ai", "pillow"] for v in issues[0]["fixed_in"])):
        raise SystemExit("Pillow advisory changed. Review the current fix and exposure.")

    for (_, name), allowed in PATH.items():
        current = PIPECAT if name == "pipecat-ai" else PILLOW
        releases = pypi(name)["releases"]
        if not any(not f["yanked"] for f in releases[current]):
            raise SystemExit(f"Missing release metadata for {name} {current}")
        for version, files in releases.items():
            candidate = Version(version)
            if candidate <= Version(current) or not allowed.contains(candidate, prereleases=False):
                continue
            if any(not f["yanked"] and platform.python_version() in SpecifierSet(f["requires_python"] or "")
                   for f in files):
                raise SystemExit(f"Review available {name} {version} before accepting old pins")


def reviewed(report, installed, extras):
    if extras not in ([], ["rtc"]):
        return False
    components = report["components"]
    refs = {c["bom-ref"]: (canonicalize_name(c["name"]), c["version"]) for c in components}
    if not refs or len(refs) != len(components):
        return False
    finding, = report["vulnerabilities"]
    targets = [refs[a["ref"]] for a in finding["affects"]]
    if finding["id"] not in (ADVISORY, CVE) or targets != [("pillow", PILLOW)]:
        return False

    # CycloneDX lists components but lacks the active dependency edges.
    # Inspect the actual installed wheel metadata before accepting the path.
    metadata = {canonicalize_name(item["metadata"]["name"]): item["metadata"]
                for item in installed["installed"]}
    if {(n, m["version"]) for n, m in metadata.items()} != set(refs.values()):
        return False
    if (metadata["pipecat-ai"]["version"] != PIPECAT
            or ("dtelecom-rtc" in metadata) != bool(extras)
            or len(metadata) != len(installed["installed"])):
        return False
    edges = {}
    for parent, dist in metadata.items():
        for line in dist.get("requires_dist", []):
            req = Requirement(line)
            child = canonicalize_name(req.name)
            if child not in ("pillow", "pipecat-ai") or child == parent:
                continue
            # Extra paths or changed markers need review, even if they look optional.
            if req.marker or req.url or req.extras or (parent, child) in edges:
                return False
            edges[parent, child] = req.specifier
    if edges != PATH:
        return False
    if datetime.now(timezone.utc).date() >= REVIEW_BY:
        raise SystemExit(f"Renew the upstream evidence for {ADVISORY}")
    check_upstream()
    message = (
        f"Pipecat {'rtc' if extras else 'base'} — 1 runtime finding. "
        f"pipecat-ai {PIPECAT} resolved Pillow {PILLOW}. "
        f"{CVE} is awaiting an upstream fix. Review by {REVIEW_BY}. "
        f"https://github.com/advisories/{ADVISORY}"
    )
    print(f"::warning::{message}")
    if summary := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as stream:
            print(message, file=stream)
    return True

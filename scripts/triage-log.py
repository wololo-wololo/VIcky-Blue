#!/usr/bin/env python3
"""Turn an emulator boot log into a scrubbed list of problems, and optionally into issues.

    python scripts/triage-log.py boot.log                 # print the report
    python scripts/triage-log.py boot.log --file-issues   # also open / update GitHub issues

Each problem gets a stable signature. With --file-issues, a problem whose signature is not in
any existing issue gets a new issue labelled `needs-triage`; a problem that already has an open
issue gets a "still seen" comment; one whose issue was closed gets a regression comment and is
reopened. Nothing is posted unless the text passes scripts/policy-check.sh.

Only derived facts leave the machine: error messages, symbol ids, shader hashes and counts.
Paths are removed. The log itself is never uploaded.
"""
import argparse
import codecs
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

PATH_RE = re.compile(r"(?:[A-Za-z]:[\\/]|/(?:home|Users|mnt|media)/)\S*")
SRC_RE = re.compile(r"\S*[\\/](src[\\/]\S+)")
HEX_RE = re.compile(r"0x[0-9a-fA-F]+")


def scrub(text):
    """Remove anything that can identify a dump or a user: keep repo-relative source paths."""
    text = re.sub(r"program=.*$", "program=<scrubbed>", text)
    text = SRC_RE.sub(lambda m: m.group(1).replace("\\", "/"), text)
    text = PATH_RE.sub("<path>", text)
    return text.strip()


def short_hash(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


class Problem:
    def __init__(self, sig, title, labels, summary):
        self.sig = sig
        self.title = title
        self.labels = labels
        self.summary = summary
        self.count = 0
        self.examples = []

    def add(self, example=None):
        self.count += 1
        if example and example not in self.examples and len(self.examples) < 6:
            self.examples.append(example)


def log_encoding(path):
    """Windows PowerShell's Tee-Object and > write UTF-16, where no pattern would match as UTF-8."""
    with open(path, "rb") as log:
        start = log.read(3)
    if start.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    return "utf-8-sig"


def parse(path):
    problems = OrderedDict()

    gaps = []
    slow = {"pipeline": [], "translation": []}

    def get(sig, title, labels, summary):
        if sig not in problems:
            problems[sig] = Problem(sig, title, labels, summary)
        return problems[sig]

    build = None
    in_error = False
    in_build = False
    details = {"resource tracking failed": set(), "resource specialization failed": set()}
    with open(path, "r", encoding=log_encoding(path), errors="replace") as log:
        for raw in log:
            line = raw.rstrip("\r\n")

            if line.startswith("--- Build ---"):
                in_build = True
                continue
            if in_build:
                # Build lines can include the title name in the emulator's window metadata.
                build = "<build details scrubbed>"
                in_build = False
                continue
            if line.startswith("--- Error ---"):
                in_error = True
                continue
            if in_error:
                in_error = False
                msg = scrub(line)
                m = re.search(r"unsupported family=(\w+) opcode=(0x[0-9a-f]+).*?reason=(.*?)(?: in |$)", msg)
                if m:
                    family, opcode, reason = m.groups()
                    sig = "shader-decode:%s:%s:%s" % (family, opcode, short_hash(reason))
                    title = "shader: unsupported %s opcode %s (%s)" % (family, opcode, reason.strip())
                    labels = ["blocker", "area: shader"]
                else:
                    sig = "fatal:" + short_hash(HEX_RE.sub("0x?", msg))
                    title = "fatal: " + HEX_RE.sub("0x?", msg)[:90]
                    labels = ["blocker"]
                get(sig, title, labels, "The emulator aborted with this error.").add(msg)
                continue

            m = re.match(r"Unresolved import stub called: (\S+?)\[(\w+)\]\[(\w+)\]\[(\w+)\]", line)
            if m:
                nid, lib = m.group(1), m.group(2)
                get("unresolved-import:%s:%s" % (lib, nid),
                    "%s: implement the unresolved export %s" % (lib.lower(), nid),
                    ["blocker", "area: libs"],
                    "The title calls a function that is not implemented; the stub returns zero.").add()
                continue
            m = re.match(r"\s*caller=0x[0-9a-f]+ rdi=.*", line)
            if m and problems:
                last = next(reversed(problems.values()))
                if last.sig.startswith("unresolved-import:") and not last.examples:
                    last.examples.append(line.strip())
                continue

            m = re.match(r"shader resource tracking: hash=0x[0-9a-f]+ stage=compute pc=0x[0-9a-f]+ (.*)", line)
            if m:
                # Printed next to the skip line for the same shader, in either order.
                details["resource tracking failed"].add(m.group(1).strip())
                continue
            m = re.match(r"shader resource tracking: hash=(0x[0-9a-f]+) pc=(0x[0-9a-f]+) untraceable sampler", line)
            if m:
                get("sampler-fallback", "shader: sampler state could not be traced",
                    ["workaround-debt", "area: shader"],
                    "A default sampler was substituted; filtering may be wrong.").add(
                        "%s pc=%s" % (m.group(1), m.group(2)))
                continue
            m = re.match(r"shader resource specialization failed: (indirect buffer) ", line)
            if m:
                details["resource specialization failed"].add("too many indirect buffer candidates")
                continue
            m = re.search(r"TEMPORARY COMPUTE DISPATCH SKIP !!! shader=(0x[0-9a-f]+) reason=([a-z ]+)", line)
            if m:
                shader, reason = m.group(1), m.group(2).strip()
                get("compute-skip:" + reason.replace(" ", "-"),
                    "shader: compute dispatch skipped (%s)" % reason,
                    ["workaround-debt", "area: shader"],
                    "Compute shaders were skipped by the temporary workaround.").add(shader)
                continue
            m = re.search(r"TEMPORARY DRAW SKIP !!! shader=(0x[0-9a-f]+) stage=\d+ reason=([a-z ]+)", line)
            if m:
                shader, reason = m.group(1), m.group(2).strip()
                get("draw-skip:" + reason.replace(" ", "-"),
                    "renderer: draw skipped (%s)" % reason,
                    ["workaround-debt", "area: shader"],
                    "Draws were dropped by the temporary workaround because a vertex or pixel "
                    "shader could not be used.").add(shader)
                continue

            m = re.search(r"no guest flip for (\d+) ms before flip \d+: "
                          r"(\d+) shaders, (\d+) pipelines finished", line)
            if m:
                get("frame-gap",
                    "renderer: long gaps between frames",
                    ["investigation"],
                    "No guest flip was presented for three seconds or more. The examples are the "
                    "longest gaps, with the shaders and pipelines that any thread finished in "
                    "them, which need not be the cause.").add()
                gaps.append(tuple(int(g) for g in m.groups()))
                continue

            # The log has most builds of 100 ms or more, but not start-up, recipe rebuild,
            # optimized or lookahead ones. Only those of a second or more count here.
            m = re.search(r"slow ((?:graphics|compute|async compute) pipeline): (\d+) ms"
                          r"( \(unoptimized\))? stages:((?: 0x[0-9a-f]{16})+)\s*$", line)
            if m:
                if int(m.group(2)) >= 1000:
                    get("slow-pipeline",
                        "renderer: slow pipeline builds",
                        ["investigation"],
                        "Each of these pipelines took a second or more to build. The examples are "
                        "the longest. Compute pipelines were built on the render thread and async "
                        "compute ones on a worker, which a dispatch may still have waited for. "
                        "Graphics ones can be either, so compare them with the frame gaps.").add()
                    slow["pipeline"].append((int(m.group(2)), m.group(1) + (m.group(3) or ""),
                                             m.group(4).strip()))
                continue

            m = re.search(r"slow translation: (\d+) ms, shader=(0x[0-9a-f]{16}) stage=\w+ "
                          r"reason=(new (?:program|callees|variant)(?: \(lookahead\))?)\s*$", line)
            if m:
                if int(m.group(1)) >= 1000:
                    get("slow-translation",
                        "shader: slow translations",
                        ["investigation"],
                        "Translating each of these shaders, and extracting its resource plan for "
                        "a new program or new callees, took a second or more. The examples are "
                        "the longest.").add()
                    slow["translation"].append((int(m.group(1)), m.group(3), m.group(2)))
                continue

            m = re.match(r"\s*Equeue wait timedout: (.+)", line)
            if m:
                name = m.group(1).strip()
                get("equeue-timeout:" + name.lower().replace(" ", "-"),
                    "kernel: event queue wait keeps timing out (%s)" % name,
                    ["investigation"],
                    "A guest thread waits for this event and never receives it.").add()
                continue
    if gaps:
        problems["frame-gap"].examples = [
            "%d ms, %d shaders, %d pipelines finished" % g for g in sorted(set(gaps), reverse=True)[:6]]
    for kind, builds in slow.items():
        if not builds:
            continue
        problem = problems["slow-" + kind]
        # The same stages can belong to different pipeline states or variants.
        repeated = sum(n > 1 for n in Counter(b[2] for b in builds).values())
        problem.examples = ["total %d ms, shaders or stage sets with more than one slow build: %d"
                            % (sum(b[0] for b in builds), repeated)]
        problem.examples += ["%d ms, %s, %s" % b for b in sorted(set(builds), reverse=True)[:5]]
    for reason, found in details.items():
        p = problems.get("compute-skip:" + reason.replace(" ", "-"))
        if p and found:
            p.summary += " Reported cause: " + "; ".join(sorted(found)) + "."
    return build, list(problems.values())


def find_bash():
    """The bash to run policy-check.sh with.

    On Windows a bare "bash", and often the first "bash" on PATH, is a WSL launcher (System32 or
    WindowsApps), which cannot see this checkout's Windows paths. Prefer the Git for Windows bash:
    next to git on PATH, then under the usual install folders, then any PATH hit that is not a
    WSL launcher.
    """
    if os.name != "nt":
        return shutil.which("bash") or "bash"
    candidates = []
    git = shutil.which("git")
    if git:
        # git.exe lives in <Git>\cmd, <Git>\bin or <Git>\mingw64\bin.
        here = os.path.dirname(os.path.realpath(git))
        for root in (os.path.dirname(here), os.path.dirname(os.path.dirname(here))):
            candidates += [os.path.join(root, "bin", "bash.exe"),
                           os.path.join(root, "usr", "bin", "bash.exe")]
    for env in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)", "LOCALAPPDATA"):
        base = os.environ.get(env)
        if base:
            for sub in (("Git",), ("Programs", "Git")):
                candidates.append(os.path.join(base, *sub, "bin", "bash.exe"))
    for path in os.environ.get("PATH", "").split(os.pathsep):
        candidates.append(os.path.join(path, "bash.exe"))
    wsl_dirs = [os.path.normcase(d) for d in (
        os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32"),
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WindowsApps"))]
    for candidate in candidates:
        folder = os.path.normcase(os.path.dirname(os.path.abspath(candidate)))
        if os.path.isfile(candidate) and folder not in wsl_dirs:
            return candidate
    return "bash"


def policy_ok(text):
    bash = find_bash()
    proc = subprocess.run([bash, os.path.join(HERE, "policy-check.sh"), "text", "triage report"],
                          input=text.encode("utf-8"), cwd=ROOT)
    return proc.returncode == 0


def marker(sig):
    return "<!-- triage-sig: %s -->" % sig


def issue_body(p, build):
    lines = [p.summary, "", "Seen %d time(s) in one run" % p.count
             + (" of build `%s`." % build if build else "."), ""]
    if p.examples:
        lines += ["```text"] + p.examples + ["```", ""]
    lines += ["_Filed by `scripts/triage-log.py`. Needs a human to confirm, add where to look, "
              "and set a milestone._", "", marker(p.sig)]
    return "\n".join(lines)


def report(build, problems):
    out = ["# Boot log triage", ""]
    if build:
        out += ["Build: `%s`" % build, ""]
    if not problems:
        out.append("No known problem patterns found.")
    for p in problems:
        out.append("- **%s** (x%d) `%s`" % (p.title, p.count, p.sig))
        for e in p.examples[:3]:
            out.append("  - `%s`" % e)
    return "\n".join(out)


def gh(*args, stdin=None):
    proc = subprocess.run(["gh"] + list(args), input=stdin, capture_output=True, text=True,
                          encoding="utf-8", cwd=ROOT)
    if proc.returncode != 0:
        sys.exit("gh %s failed: %s" % (" ".join(args[:2]), proc.stderr.strip()))
    return proc.stdout


def file_issues(build, problems, repo):
    repo_args = ["-R", repo] if repo else []
    existing = json.loads(gh("issue", "list", "--state", "all", "--limit", "1000",
                             "--json", "number,state,body", *repo_args))
    for p in problems:
        match = [i for i in existing if marker(p.sig) in (i.get("body") or "")]
        seen = "Seen %d time(s)" % p.count + (" in build `%s`." % build if build else ".")
        if not match:
            url = gh("issue", "create", "--title", p.title, "--label",
                     ",".join(p.labels + ["needs-triage"]), "--body-file", "-", *repo_args,
                     stdin=issue_body(p, build)).strip()
            print("new      %s  %s" % (url, p.title))
            continue
        issue = sorted(match, key=lambda i: i["state"] != "OPEN")[0]
        number = str(issue["number"])
        if issue["state"] == "OPEN":
            gh("issue", "comment", number, "--body", "Still present. " + seen, *repo_args)
            print("open     #%s  %s" % (number, p.title))
        else:
            gh("issue", "reopen", number, "--comment", "Regression: this is back. " + seen, *repo_args)
            print("reopened #%s  %s" % (number, p.title))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--file-issues", action="store_true", help="open or update GitHub issues")
    ap.add_argument("--repo", help="owner/name; defaults to the gh default for this checkout")
    args = ap.parse_args()

    build, problems = parse(args.log)
    text = report(build, problems)
    posted = text + "\n" + "\n".join(p.title + "\n" + issue_body(p, build) for p in problems)
    if not policy_ok(posted):
        sys.exit("The triage output names a restricted title; refusing to print or post it. "
                 "Fix the scrubbing in scripts/triage-log.py.")
    print(text)
    if args.file_issues:
        print()
        file_issues(build, problems, args.repo)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Read-only readiness probe for the ChatGPT Web seat's dedicated browser (SCO-273).

Runs on the Mac Pro and reads the M2 over ssh: no launch, no keystroke, no file write on
the M2, and nothing is sent to ChatGPT. Every state is reported separately and none is
inferred from another:

  inventory_ok         the app copy, its signature, bundle id and profile path are what the config
                       declares, and none of them is the shared Chrome
  runtime_ready        a dedicated process is running, it holds files in the configured profile and
                       none in the shared Chrome profile, and the bundle id the seat addresses
                       resolves to that process and not to the shared Chrome
  control_isolation    "proven" only from an evidence file; this script cannot show it
  authenticated, browser_access_host, picker
                       "verified" only from an evidence file written from a non-sending seat
                       observation; this script cannot show them

`ready` needs every state to be exactly true / "proven" / "verified". Absence never counts as
success: no process, an unknown value, or None all make the state false.
Exit status: 0 when the requested --stage is satisfied, 1 when it is not, 2 on a probe error.
"""
import argparse
import base64
import hashlib
import json
import subprocess
import sys

HOST = "m2-macbook-pro.local"
SHARED_APP = "/Applications/Google Chrome.app"
SHARED_BUNDLE_ID = "com.google.Chrome"
CONFIG = "/Volumes/NVM/Paperclip/backends/chatgpt-web/seat-browser.json"
GOOGLE_TEAM = "EQHXZ8M8AV"

# The remote command is a constant. The configuration travels inside the script on stdin
# (base64, so no character of it is ever interpreted by a shell), never as an ssh argument.
REMOTE_COMMAND = "python3 -I -c 'import sys; exec(sys.stdin.read())'"

REMOTE_SCRIPT = r'''
import os, re, subprocess
def run(*a, timeout=60):
    try:
        p = subprocess.run(list(a), capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except Exception as exc:
        return 99, str(exc)
SHARED_APP = "/Applications/Google Chrome.app"
SHARED_BUNDLE_ID = "com.google.Chrome"
app = CFG["app_path"]
home = os.path.expanduser("~")
shared_profile = os.path.join(home, "Library", "Application Support", "Google", "Chrome")
cfg_profile = CFG["user_data_dir"]
out = {"clock_utc": run("date", "-u", "+%FT%TZ")[1]}
rc, idle = run("sh", "-c", "ioreg -c IOHIDSystem | awk '/HIDIdleTime/ {print int($NF/1000000000); exit}'")
out["human_idle_seconds"] = int(idle) if idle.isdigit() else None

rc, ps = run("ps", "-axo", "pid=,lstart=,command=")
shared, dedicated = [], []
for line in ps.splitlines():
    parts = line.split(None, 6)
    if len(parts) < 7:
        continue
    pid, started, command = parts[0], " ".join(parts[1:6]), parts[6]
    if " --type=" in command:
        continue
    if command.startswith(SHARED_APP + "/Contents/MacOS/"):
        shared.append({"pid": pid, "started": started})
    elif command.startswith(app + "/Contents/MacOS/"):
        flag = next((a.split("=", 1)[1] for a in command.split(" --") if a.startswith("user-data-dir=")), None)
        dedicated.append({"pid": pid, "started": started, "user_data_dir_arg": flag})
out["shared_chrome"] = shared

out["app_exists"] = os.path.isdir(app)
out["app_realpath"] = os.path.realpath(app)
out["shared_app_realpath"] = os.path.realpath(SHARED_APP)
if out["app_exists"]:
    rc, text = run("codesign", "--verify", "--deep", "--strict", app, timeout=300)
    out["codesign_ok"] = rc == 0
    rc, text = run("codesign", "-dv", app)
    out["team_identifier"] = next((l.split("=", 1)[1] for l in text.splitlines() if l.startswith("TeamIdentifier=")), None)
    rc, text = run("/usr/libexec/PlistBuddy", "-c", "Print :CFBundleIdentifier", app + "/Contents/Info.plist")
    out["bundle_id"] = text if rc == 0 else None
    rc, text = run("spctl", "-a", "-t", "exec", "-vv", app, timeout=120)
    out["gatekeeper"] = text.splitlines()[0] if text else None

out["profile_dir"] = cfg_profile
out["profile_dir_exists"] = os.path.isdir(cfg_profile)
out["profile_realpath"] = os.path.realpath(cfg_profile)
out["shared_profile_realpath"] = os.path.realpath(shared_profile)
same = False
if os.path.exists(cfg_profile) and os.path.exists(shared_profile):
    same = os.path.samefile(cfg_profile, shared_profile)
out["profile_is_shared_directory"] = same or out["profile_realpath"] == out["shared_profile_realpath"]
out["profile_inside_shared_directory"] = out["profile_realpath"].startswith(out["shared_profile_realpath"] + "/")

for proc in dedicated:
    rc, text = run("lsof", "-p", proc["pid"], "-Fn")
    names = [l[1:] for l in text.splitlines() if l.startswith("n/")] if rc == 0 else None
    cfg_real = out["profile_realpath"]
    proc["lsof_ok"] = names is not None
    proc["files_open_in_configured_profile"] = sum(1 for n in names if n.startswith(cfg_real + "/")) if names is not None else None
    proc["files_open_in_shared_profile"] = sum(1 for n in names if n.startswith(out["shared_profile_realpath"] + "/")) if names is not None else None
out["dedicated_running"] = dedicated

# Which process does a bundle identifier resolve to in LaunchServices? Only the two identifiers that matter are
# reported (not the person's other applications), plus the front application's name.
rc, listing = run("lsappinfo", "list")
entries, current = [], None
for line in listing.splitlines():
    m = re.match(r'\s*\d+\) "(.*)" ASN:\S+:\s*(\(in front\))?', line)
    if m:
        current = {"name": m.group(1), "in_front": bool(m.group(2)), "bundle_id": None, "pid": None}
        entries.append(current)
        continue
    if current is None:
        continue
    b = re.match(r'\s+bundleID="(.*)"', line)
    if b:
        current["bundle_id"] = b.group(1)
    p = re.match(r'\s+pid = (\d+)', line)
    if p:
        current["pid"] = p.group(1)
out["lsappinfo_ok"] = rc == 0 and bool(entries)
def pids_for(bundle_id):
    return [e["pid"] for e in entries if e["bundle_id"] == bundle_id and e["pid"]]
out["pids_for_dedicated_bundle_id"] = pids_for(CFG["bundle_id"])
out["pids_for_shared_bundle_id"] = pids_for(SHARED_BUNDLE_ID)
front = next((e for e in entries if e["in_front"]), None)
out["front_app"] = {"name": front["name"], "bundle_id": front["bundle_id"]} if front else None
print(json.dumps(out))
'''


def strict(value):
    """Only the boolean True counts. None, empty and truthy non-booleans do not."""
    return value is True


def build_payload(cfg, script):
    blob = base64.b64encode(json.dumps(cfg).encode("utf-8")).decode("ascii")
    return "import base64, json\nCFG = json.loads(base64.b64decode('%s').decode('utf-8'))\n%s" % (blob, script)


def run_remote(host, cfg, script, ssh="ssh", timeout=420):
    proc = subprocess.run([ssh, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, REMOTE_COMMAND],
                          input=build_payload(cfg, script), capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError("remote probe failed (exit %d): %s" % (proc.returncode, proc.stderr.strip()[:500]))
    return proc.stdout


def evaluate_evidence(evidence, cfg, config_sha256):
    """Map an optional evidence file to the four states this script cannot observe."""
    keys = {"control_isolation": "proven", "authenticated": "verified",
            "browser_access_host": "verified", "picker": "verified"}
    if evidence is None:
        return {k: ("unproven" if k == "control_isolation" else "not_checked") for k in keys}
    if evidence.get("config_sha256") != config_sha256 or evidence.get("bundle_id") != cfg["bundle_id"]:
        reason = "rejected: evidence does not match this config (hash or bundle id)"
        return {k: reason for k in keys}
    states = {}
    for key, good in keys.items():
        value = evidence.get(key)
        states[key] = good if value == good else ("unproven" if key == "control_isolation" else "not_checked")
    return states


def evaluate(cfg, remote, evidence=None, config_sha256=""):
    app_not_shared = remote.get("app_realpath") != remote.get("shared_app_realpath")
    inventory = {
        "config_is_not_shared_chrome": cfg["app_path"] != SHARED_APP and cfg["bundle_id"] != SHARED_BUNDLE_ID,
        "app_installed": remote.get("app_exists"),
        "app_is_not_the_shared_app": app_not_shared if remote.get("app_realpath") else None,
        "signature_valid": remote.get("codesign_ok"),
        "signed_by_google": remote.get("team_identifier") == GOOGLE_TEAM,
        "bundle_id_matches_config": remote.get("bundle_id") == cfg["bundle_id"],
        "profile_dir_is_not_the_shared_directory": (None if remote.get("profile_is_shared_directory") is None
                                                    else not remote["profile_is_shared_directory"]),
        "profile_dir_is_not_inside_the_shared_directory": (None if remote.get("profile_inside_shared_directory") is None
                                                           else not remote["profile_inside_shared_directory"]),
    }
    processes = remote.get("dedicated_running") or []
    shared_pids = {r["pid"] for r in remote.get("shared_chrome") or []}
    dedicated_pids = {p["pid"] for p in processes}
    resolved = remote.get("pids_for_dedicated_bundle_id") or []
    shared_resolved = remote.get("pids_for_shared_bundle_id") or []
    runtime = {
        "dedicated_process_is_running": len(processes) >= 1,
        "dedicated_pid_is_not_a_shared_pid": len(processes) >= 1 and all(p["pid"] not in shared_pids for p in processes),
        "dedicated_process_names_the_configured_profile_or_none": len(processes) >= 1 and all(
            p.get("user_data_dir_arg") in (None, cfg["user_data_dir"], cfg["user_data_dir"].rstrip("/"))
            or (p.get("user_data_dir_arg") or "").rstrip("/") == cfg["user_data_dir"].rstrip("/") for p in processes),
        "dedicated_process_holds_files_in_the_configured_profile": len(processes) >= 1 and all(
            strict(p.get("lsof_ok")) and (p.get("files_open_in_configured_profile") or 0) > 0 for p in processes),
        "dedicated_process_holds_no_file_in_the_shared_profile": len(processes) >= 1 and all(
            strict(p.get("lsof_ok")) and p.get("files_open_in_shared_profile") == 0 for p in processes),
        "launch_services_resolved": strict(remote.get("lsappinfo_ok")),
        "dedicated_bundle_id_resolves_only_to_the_dedicated_process": len(resolved) >= 1 and set(resolved) <= dedicated_pids,
        "shared_bundle_id_does_not_resolve_to_a_dedicated_process": not (set(shared_resolved) & dedicated_pids),
    }
    inventory_ok = all(strict(v) for v in inventory.values())
    runtime_ready = all(strict(v) for v in runtime.values())
    observed = evaluate_evidence(evidence, cfg, config_sha256)
    all_observed = (observed["control_isolation"] == "proven"
                    and all(observed[k] == "verified" for k in ("authenticated", "browser_access_host", "picker")))
    return {
        "states": {"inventory_ok": inventory_ok, "runtime_ready": runtime_ready, **observed},
        "ready": bool(inventory_ok and runtime_ready and all_observed),
        "inventory_checks": inventory,
        "runtime_checks": runtime,
        "remote": remote,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--evidence", help="JSON from a non-sending seat observation; absent means those states are not checked")
    ap.add_argument("--stage", choices=("inventory", "runtime", "ready"), default="ready")
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--ssh", default="ssh", help="ssh executable (tests substitute an inert fixture)")
    args = ap.parse_args(argv)
    try:
        raw = open(args.config, "rb").read()
        cfg = json.loads(raw)
        for key in ("app_path", "app_name", "bundle_id", "user_data_dir"):
            if not isinstance(cfg.get(key), str) or not cfg[key]:
                raise ValueError("the config needs a non-empty %s" % key)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ready": False, "error": "cannot use the seat browser config %s: %s" % (args.config, exc)}))
        return 2
    config_sha256 = hashlib.sha256(raw).hexdigest()
    evidence = None
    if args.evidence:
        try:
            evidence = json.load(open(args.evidence))
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"ready": False, "error": "cannot read the evidence file %s: %s" % (args.evidence, exc)}))
            return 2
    try:
        remote = json.loads(run_remote(args.host, cfg, REMOTE_SCRIPT, ssh=args.ssh))
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ready": False, "error": str(exc)[:500]}))
        return 2
    report = evaluate(cfg, remote, evidence, config_sha256)
    report["config_sha256"] = config_sha256
    print(json.dumps(report, indent=2))
    wanted = {"inventory": report["states"]["inventory_ok"], "runtime": report["states"]["runtime_ready"],
              "ready": report["ready"]}[args.stage]
    return 0 if wanted else 1


if __name__ == "__main__":
    sys.exit(main())

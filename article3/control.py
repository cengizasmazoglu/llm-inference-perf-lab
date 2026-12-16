"""Workstation controller for an already-authorized, manually provisioned Pod."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .design import STUDY
from .evidence import verify
from .runtime import ROOT, Cutoff, Deadline, RunError, file_digest, read_json, write_json


BRANCH = "article3-gpu-economics"
REMOTE = "/workspace/article3"
PROVIDER = "https://api.runpod.io/v2/pods/"
DIGEST = r"sha256:[a-f0-9]{64}"
LOCKED_IMAGE = STUDY["image_digest"]
SSH_OPTIONS = ["-F", "/dev/null", "-o", "BatchMode=yes", "-o", "ForwardAgent=no",
               "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=5",
               "-o", "ServerAliveCountMax=2", "-o", "StrictHostKeyChecking=accept-new"]


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


HTTP = build_opener(ProxyHandler({}), NoRedirect())


def epoch(iso):
    stamp = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("provider time must include a timezone")
    return stamp.timestamp()


def iso(epoch_time):
    return datetime.fromtimestamp(epoch_time, timezone.utc).isoformat(timespec="seconds")


def resolve_image():
    repository, tag = STUDY["image"].rsplit(":", 1)
    token_url = "https://auth.docker.io/token?" + urlencode({
        "service": "registry.docker.io", "scope": f"repository:{repository}:pull",
    })
    with HTTP.open(token_url, timeout=8) as response:
        token = json.load(response)["token"]
    accept = ", ".join((
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    ))
    base = f"https://registry-1.docker.io/v2/{repository}"
    req = Request(f"{base}/manifests/{tag}",
                  headers={"Authorization": f"Bearer {token}", "Accept": accept})
    with HTTP.open(req, timeout=10) as response:
        manifest = json.load(response)
        root_digest = response.headers["Docker-Content-Digest"]
    selected = [entry["digest"] for entry in manifest.get("manifests", [])
                if entry.get("platform", {}).get("architecture") == "amd64"
                and entry.get("platform", {}).get("os") == "linux"]
    if "manifests" in manifest:
        if len(selected) != 1:
            raise RunError("registry did not return one linux/amd64 image")
        digest = selected[0]
    else:
        config = manifest["config"]["digest"]
        # Docker Hub redirects public blobs to a CDN. The first hop is the only
        # host that receives the short-lived repository-scoped bearer.
        req = Request(f"{base}/blobs/{config}", headers={"Authorization": f"Bearer {token}"})
        try:
            with HTTP.open(req, timeout=8) as response:
                platform = json.load(response)
        except HTTPError as error:
            location = error.headers.get("Location", "")
            if error.code not in (301, 302, 303, 307, 308) or not location.startswith("https://"):
                raise
            with HTTP.open(location, timeout=8) as response:
                platform = json.load(response)
        if (platform["os"], platform["architecture"]) != ("linux", "amd64"):
            raise RunError("registry image is not linux/amd64")
        digest = root_digest
    if not digest or not re.fullmatch(DIGEST, digest):
        raise RunError("registry did not return a valid digest")
    return f"{repository}@{digest}"


class Provider:
    def __init__(self, pod_id, token):
        self.url = PROVIDER + quote(pod_id, safe="")
        self.token = token

    def request(self, method, suffix="", body=None):
        data = None if body is None else json.dumps(body).encode()
        request = Request(self.url + suffix, method=method, data=data, headers={
            "Authorization": f"Bearer {self.token}", "Content-Type": "application/json",
        })
        try:
            with HTTP.open(request, timeout=8) as response:
                return json.load(response) if response.status != 204 else None
        except HTTPError as error:
            if error.code == 404 and method in ("GET", "DELETE"):
                return None
            # Provider errors can contain request/environment data.
            raise RunError(f"provider {method} failed with HTTP {error.code}") from None

    def set_stop(self, when):
        self.request("PATCH", body={"stopAt": iso(when)})

    def finish(self, verified):
        if verified:
            self.request("DELETE")
        else:
            status = self.request("GET")
            if status is not None and status["status"] not in ("EXITED", "TERMINATED"):
                self.request("POST", "/action", {"action": "stop"})
        for _ in range(4):
            result = self.request("GET")
            if result is None or result["status"] == "TERMINATED":
                return "terminated"
            if result["status"] == "EXITED":
                return "stopped"
            time.sleep(2)
        raise RunError("provider did not confirm stopped or terminated status")


def checked_image(image, pinned, allow_tag):
    repository = STUDY["image"].rsplit(":", 1)[0]
    if pinned:
        if not re.fullmatch(re.escape(repository) + "@" + DIGEST, pinned) or image != pinned:
            raise RunError("Pod image differs from the approved registry digest")
    elif not allow_tag or image != STUDY["image"]:
        raise RunError("identical pinned digest, or explicit approval of the matching tag, required")


def budget(gpu, rate, started, now, prior_cost=0):
    hardware = STUDY["gpu"][gpu]
    if (not math.isfinite(rate) or rate <= 0 or not math.isfinite(started) or started > now
            or not math.isfinite(prior_cost) or prior_cost < 0):
        raise RunError("invalid provider hourly price or creation time")
    cap = hardware["max_minutes"] * hardware["reference_rate"] / 60
    remaining = min(cap, STUDY["budget_usd"] - prior_cost)
    seconds = min(hardware["max_minutes"] * 60, math.floor(3600 * remaining / rate))
    hard_stop = math.floor(started + seconds) - STUDY["provider_stop_buffer_seconds"]
    work_stop = hard_stop - STUDY["recovery_seconds"]
    if work_stop <= now:
        raise Cutoff("no work window remains within the rental allowance")
    return {"rate": rate, "rental_start": started, "provider_stop": hard_stop,
            "work_stop": work_stop, "allocation_usd": remaining}


def ssh_info(pod):
    direct = pod["ssh"]["direct"]
    if not direct:
        return None
    host, user, port = direct["host"], direct["username"], int(direct["port"])
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]+", host)
            or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", user) or not 0 < port < 65536):
        raise RunError("unexpected direct SSH address")
    return f"{user}@{host}", port


def ssh_environment():
    return {key: os.environ[key] for key in ("PATH", "HOME", "LANG", "SSH_AUTH_SOCK")
            if key in os.environ}


class Transfer:
    def __init__(self, address, identity):
        host, port = address
        options = SSH_OPTIONS.copy()
        if identity:
            options += ["-i", str(identity), "-o", "IdentitiesOnly=yes"]
        self.ssh = ["ssh", *options, "-p", str(port), host]
        self.scp = ["scp", *options, "-P", str(port)]
        self.host = host

    def call(self, command, deadline, timeout, *, check=True):
        deadline.require()
        return subprocess.run(command, cwd=ROOT, env=ssh_environment(),
                              timeout=min(timeout, deadline.remaining()), check=check)

    def remote(self, script, deadline, timeout, *, check=True):
        return self.call([*self.ssh, script], deadline, timeout, check=check)

    def upload(self, local, remote, deadline):
        self.call([*self.scp, str(local), f"{self.host}:{remote}"], deadline, 70)

    def download(self, remote, dest, deadline):
        self.call([*self.scp, f"{self.host}:{remote}", str(dest)], deadline, 65)


def make_bundle(path):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    ref = f"refs/heads/{BRANCH}"
    if (subprocess.check_output(["git", "rev-parse", ref], cwd=ROOT, text=True).strip() != commit
            or subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)):
        raise RunError("run control from the committed, clean Article #3 branch")
    if not path.exists():
        subprocess.run(["git", "bundle", "create", str(path), ref], cwd=ROOT, check=True)
    heads = subprocess.check_output(["git", "bundle", "list-heads", str(path), ref],
                                    cwd=ROOT, text=True).split()
    if heads != [commit, ref]:
        raise RunError("bundle commit differs from the current campaign source")
    return commit


def copy_archive(transfer, session, run_id, local, deadline):
    file = f"{run_id}.tar.gz"
    partial = local / "transfer"
    partial.mkdir(exist_ok=True)
    archive = partial / file
    checksum = partial / f"{file}.sha256"
    transfer.download(f"{session}/archives/{file}", archive, deadline)
    transfer.download(f"{session}/archives/{file}.sha256", checksum, deadline)
    verify(archive)
    archive.rename(local / archive.name)
    checksum.rename(local / checksum.name)


def check_pod_scope(pod, gpu, pod_id, run_id):
    if pod is None or pod["id"] != pod_id or pod["name"] != run_id:
        raise RunError("Pod ID and dedicated Article #3 name must both match exactly")
    if not run_id.startswith(f"article3-{gpu}-"):
        raise RunError("Pod name must identify the selected Article #3 GPU")


def preflight_pod(pod, args):
    checked_image(pod["image"], args.image or LOCKED_IMAGE, args.allow_unpinned_tag)
    expected = STUDY["gpu"][args.gpu]
    if (pod.get("cloud") != "SECURE" or pod.get("locked") or pod["gpu"]["id"] != expected["name"]
            or int(pod["gpu"]["count"]) != 1 or pod.get("ports") != ["22/tcp"]
            or set(pod.get("env") or {}) - {"PUBLIC_KEY", "SSH_PUBLIC_KEY"}):
        raise RunError("expected one unlocked Secure Cloud GPU, SSH-only ports, empty Pod env")
    if not pod["mounts"].get("persistent") or pod["mounts"]["persistent"]["path"] != "/workspace":
        raise RunError("expected a persistent /workspace volume for cutoff recovery")


def arm_timer(provider, pod, limits):
    target = limits["provider_stop"]
    if pod.get("stopAt"):
        target = min(target, epoch(pod["stopAt"]))
    provider.set_stop(target)
    reread = provider.request("GET")
    if not reread or not reread.get("stopAt") or epoch(reread["stopAt"]) > target + 1:
        raise RunError("provider stop timer could not be verified")
    stop = epoch(reread["stopAt"])
    return limits | {"provider_stop": stop, "work_stop": stop - STUDY["recovery_seconds"]}


def transfer_when_ready(provider, args, limits, work):
    address = None
    while address is None:
        work.require(15)
        pod = provider.request("GET")
        if not pod or pod["status"] in ("ERROR", "EXITED", "TERMINATED"):
            raise RunError("Pod did not reach SSH readiness")
        if pod["status"] == "RUNNING":
            if (not pod.get("stopAt") or epoch(pod["stopAt"]) > limits["provider_stop"] + 1
                    or float(pod["cost"]) != limits["rate"]):
                raise RunError("provider cutoff or hourly price changed before launch")
            address = ssh_info(pod)
        if address is None:
            time.sleep(3)
    transfer = Transfer(address, args.identity)
    while True:
        work.require(15)
        try:
            if transfer.remote("true", work, 12, check=False).returncode == 0:
                return transfer
        except subprocess.TimeoutExpired:
            pass
        time.sleep(3)


def stage(transfer, session, bundle, commit, deadline):
    script = (
        f"set -eu; mkdir -p {shlex.quote(REMOTE)}; mkdir {shlex.quote(session)}; "
        "command -v git >/dev/null && command -v python >/dev/null || "
        "(apt-get update && apt-get install -y --no-install-recommends git python-is-python3 ca-certificates)"
    )
    transfer.remote(script, deadline, 180)
    transfer.upload(bundle, f"{session}/code.bundle", deadline)
    digest = file_digest(bundle)
    command = (
        f"set -eu; cd {shlex.quote(session)}; "
        f"printf '%s\\n' '{digest}  code.bundle' | sha256sum -c -; "
        f"git clone -q --branch {BRANCH} code.bundle repo; "
        f"git -C repo checkout -q --detach {commit}"
    )
    transfer.remote(command, deadline, 50)


def execute_remote(transfer, session, args, limits, commit, image, work):
    command = [
        "python", "-m", "article3.run", "--gpu", args.gpu,
        "--output", f"{session}/evidence/{args.name}",
        "--cache", f"{session}/cache", "--archives", f"{session}/archives",
        "--hourly-rate", str(limits["rate"]), "--rental-start", str(limits["rental_start"]),
        "--provider-stop", str(limits["provider_stop"]), "--work-stop", str(limits["work_stop"]),
        "--image", image, "--commit", commit,
    ]
    if args.profile:
        command.append("--profile")
    if args.extra_probe:
        command.append("--extra-probe")
    script = (
        f"set -eu; mkdir -p {shlex.quote(session + '/evidence')}; "
        f"cd {shlex.quote(session + '/repo')}; echo $$ > {shlex.quote(session + '/runner.pid')}; "
        f"exec {shlex.join(command)}"
    )
    return transfer.remote(script, work, max(1, work.remaining() + 1), check=False).returncode


def recover(transfer, session, args, local, provider_stop):
    deadline = Deadline(min(provider_stop - 8, time.time() + 150))
    archive = f"{session}/archives/{args.name}.tar.gz"
    match = shlex.quote(session + "/runner.pid")
    # Signal only the process that was started from this dedicated checkout.
    command = (
        f"if test -s {match}; then p=$(cat {match}); "
        f"if test \"$(readlink /proc/$p/cwd 2>/dev/null)\" = {shlex.quote(session + '/repo')}; "
        f"then test -s {shlex.quote(archive + '.sha256')} || kill -TERM \"$p\" 2>/dev/null || true; fi; fi; "
        f"test -s {shlex.quote(archive + '.sha256')}"
    )
    # Give a signalled runner time to flush the archive before retrying transfer.
    tries = 0
    while deadline.remaining() > 15:
        if tries == 0:
            result = transfer.remote(command, deadline, 12, check=False)
        else:
            result = transfer.remote(f"test -s {shlex.quote(archive + '.sha256')}",
                                     deadline, 12, check=False)
        tries += 1
        if result.returncode == 0:
            copy_archive(transfer, session, args.name, local, deadline)
            return
        time.sleep(3)
    raise Cutoff("artifact transfer window expired")


def control(args, provider, folder, bundle, commit, prior_cost):
    pod = provider.request("GET")
    check_pod_scope(pod, args.gpu, args.pod, args.name)
    verified = False
    limits = None
    now = time.time()
    start = min(epoch(pod["createdAt"]), now)
    rate = float(pod["cost"])
    state = "unconfirmed"
    session = f"{REMOTE}/{args.name}"
    failure = None
    transfer = None
    runner_code = None
    runner_started = False
    write_json(folder / "receipt.json", {"status": state, "hourly_rate": rate, "pod": args.pod,
                                                   "name": args.name})
    try:
        limits = budget(args.gpu, rate, start, now, prior_cost)
        limits = arm_timer(provider, pod, limits)
        preflight_pod(pod, args)
        work = Deadline(limits["work_stop"])
        transfer = transfer_when_ready(provider, args, limits, work)
        stage(transfer, session, bundle, commit, work)
        runner_started = True
        try:
            runner_code = execute_remote(transfer, session, args, limits, commit, pod["image"], work)
        except subprocess.TimeoutExpired:
            runner_code = 2
        recover(transfer, session, args, folder, limits["provider_stop"])
        verified = True
    except (Cutoff, RunError, OSError, ValueError, subprocess.SubprocessError, KeyboardInterrupt) as error:
        failure = type(error).__name__
        if isinstance(error, (RunError, Cutoff)):
            print(str(error), flush=True)
        if runner_started and limits:
            try:
                recover(transfer, session, args, folder, limits["provider_stop"])
                verified = True
            except (Cutoff, RunError, OSError, ValueError, subprocess.SubprocessError):
                pass
    finally:
        try:
            state = provider.finish(verified)
        except (RunError, OSError):
            print("Provider teardown unconfirmed. Check Pod status in the RunPod console.", flush=True)
            if limits:
                print(f"Last verified provider stop time {iso(limits['provider_stop'])}", flush=True)
        receipt = {
            "pod": args.pod, "name": args.name, "status": state,
            "hourly_rate": rate, "verified_archive": verified,
            "failure": failure, "runner_code": runner_code, "rental_start_epoch": start,
            "estimated_compute_usd": max(0., time.time() - start) * rate / 3600,
            "controller_end_epoch": time.time(), "limits": limits,
        }
        write_json(folder / "receipt.json", receipt)
    if state == "unconfirmed" or not verified or failure or runner_code:
        raise RunError("session incomplete; inspect the local receipt and recovered evidence")



def manual_environment(args):
    if not re.fullmatch(r"article3-" + args.gpu + r"-[a-z0-9-]+", args.name):
        raise RunError("use an Article #3 run name matching the selected GPU")
    folder = args.campaign.resolve()
    bundle = folder / "article3.bundle"
    if not bundle.is_file():
        raise RunError("prepare the committed bundle before starting the rental")
    limit = budget(args.gpu, args.hourly_rate, args.rental_start, time.time(), args.prior_cost)
    commit = make_bundle(bundle)
    values = {
        "RUN": args.name, "GPU": args.gpu, "COMMIT": commit, "IMAGE": LOCKED_IMAGE,
        "HOURLY_RATE": args.hourly_rate, "RENTAL_START": args.rental_start,
        "WORK_STOP": limit["work_stop"], "STOP_BY": limit["provider_stop"],
    }
    with (folder / "session.env").open("x") as stream:
        for key, value in values.items():
            print(f"{key}={shlex.quote(str(value))}", file=stream)
    print(f"Work cutoff UTC     {iso(limit['work_stop'])}")
    print(f"Console stop-by UTC {iso(limit['provider_stop'])} (manual; set an alarm)")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("resolve-image")
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--campaign", type=Path, required=True)
    manual = sub.add_parser("manual-env")
    manual.add_argument("--gpu", choices=STUDY["gpu"], required=True)
    manual.add_argument("--name", required=True)
    manual.add_argument("--campaign", type=Path, required=True)
    manual.add_argument("--hourly-rate", type=float, required=True)
    manual.add_argument("--rental-start", type=int, required=True)
    manual.add_argument("--prior-cost", type=float, default=0)
    reconcile = sub.add_parser("reconcile")
    reconcile.add_argument("--receipt", type=Path, required=True)
    reconcile.add_argument("--archive", type=Path, required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--gpu", choices=STUDY["gpu"], required=True)
    execute = sub.add_parser("run")
    execute.add_argument("--gpu", choices=STUDY["gpu"], required=True)
    execute.add_argument("--pod", required=True)
    execute.add_argument("--name", required=True)
    execute.add_argument("--campaign", type=Path, required=True)
    execute.add_argument("--identity", type=Path)
    execute.add_argument("--image")
    execute.add_argument("--allow-unpinned-tag", action="store_true")
    execute.add_argument("--profile", action="store_true")
    execute.add_argument("--extra-probe", action="store_true")
    args = parser.parse_args()
    try:
        if args.action == "resolve-image":
            print(resolve_image())
            return
        if args.action == "plan":
            print(json.dumps(STUDY["gpu"][args.gpu] | {
                "gpu": args.gpu, "image": LOCKED_IMAGE or STUDY["image"],
                "cap_usd": STUDY["gpu"][args.gpu]["reference_rate"]
                * STUDY["gpu"][args.gpu]["max_minutes"] / 60,
                "recovery_seconds": STUDY["recovery_seconds"],
            }, indent=2))
            return
        if args.action == "prepare":
            folder = args.campaign.resolve()
            if folder.is_relative_to(ROOT):
                parser.error("use an evidence directory outside the source checkout")
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            print(make_bundle(folder / "article3.bundle"))
            return
        if args.action == "manual-env":
            manual_environment(args)
            return
        token = os.environ.get("RUNPOD_API_KEY")
        if args.action == "reconcile":
            if not token:
                parser.error("reconcile requires a local scoped API key")
            receipt = read_json(args.receipt)
            if args.archive.name != receipt["name"] + ".tar.gz":
                raise RunError("archive name differs from the recorded dedicated Pod name")
            verify(args.archive)
            status = Provider(receipt["pod"], token).request("GET")
            if status is not None and status.get("status") != "TERMINATED":
                raise RunError("terminate the dedicated Pod before marking recovery complete")
            write_json(args.receipt, receipt | {
                "status": "terminated", "verified_archive": True, "reconciled_epoch": time.time(),
            })
            return
        if not token or not re.fullmatch(r"article3-" + args.gpu + r"-[a-z0-9-]+", args.name):
            parser.error("run requires a local scoped API key and an exact dedicated Pod name")
        folder = args.campaign.resolve()
        if folder.is_relative_to(ROOT):
            parser.error("use an evidence directory outside the source checkout")
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (folder / "campaign.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            prior = 0.
            for receipt in folder.glob("*/receipt.json"):
                data = read_json(receipt)
                if data["status"] != "terminated":
                    raise RunError("resolve the earlier session before starting another GPU session")
                prior += data["estimated_compute_usd"]
            bundle = folder / "article3.bundle"
            commit = make_bundle(bundle)
            output = folder / args.gpu
            output.mkdir(mode=0o700, exist_ok=False)
            control(args, Provider(args.pod, token), output, bundle, commit, prior)
    except (OSError, ValueError, RunError, Cutoff) as error:
        # Avoid exposing authenticated registry URLs or provider response bodies.
        if isinstance(error, (RunError, Cutoff)):
            print(str(error), file=os.sys.stderr)
        else:
            print(f"{args.action} failed ({type(error).__name__})", file=os.sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()

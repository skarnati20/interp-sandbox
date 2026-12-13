"""Verify the controller and Docker daemon share the actual output directory."""
from pathlib import Path
import re
import subprocess
import tempfile
import uuid

from .images import PLATFORM, _docker


def verify_docker_mount(output, image_id, *, runner=None):
    """Round-trip a sentinel using a cached image; never pull or contact a model."""
    if not isinstance(image_id, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
        raise ValueError("Mount preflight requires a locked local image ID")
    runner = runner or subprocess.run
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    name = "deepswe-mount-" + uuid.uuid4().hex
    token = uuid.uuid4().hex
    primary = None
    with tempfile.TemporaryDirectory(prefix=".deepswe-mount-", dir=output) as temporary:
        scratch = Path(temporary)
        if "," in str(scratch):
            raise ValueError("Docker bind mount paths containing commas are unsupported")
        (scratch / "host").write_text(token)
        try:
            result = _docker(["run", "--rm", "--pull", "never", "--platform", PLATFORM,
                              "--network", "none", "--read-only", "--name", name,
                              "--mount", f"type=bind,src={scratch},dst=/mount-check",
                              "--entrypoint", "/bin/sh", image_id, "-c",
                              'test "$(cat /mount-check/host)" = "$1" && printf "%s" "$1" > /mount-check/container',
                              "mount-check", token], runner, timeout=45)
            receipt = scratch / "container"
            if result.returncode or not receipt.is_file() or receipt.read_text() != token:
                raise ValueError("Docker sentinel was not returned to the controller")
        except BaseException as exc:
            primary = exc
            if isinstance(exc, Exception):
                raise ValueError(f"Docker output mount preflight failed at {output}; use a path shared with the daemon") from exc
            raise
        finally:
            try:
                cleanup = _docker(["rm", "--force", name], runner, timeout=30, check=False)
                if cleanup.returncode and "no such container" not in (cleanup.stderr or "").lower():
                    raise RuntimeError(f"Could not confirm cleanup of owned mount-check container {name}")
            except Exception as exc:
                if primary is None:
                    raise
                primary.add_note(f"Mount-check cleanup failed: {exc}")
    return {"status": "passed", "output_directory": str(output), "image_id": image_id,
            "host_to_container": True, "container_to_host": True, "network": "none", "cleanup": "clean"}

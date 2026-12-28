"""Managed lossless OpenPI links for authenticated AutoDL Jupyter services."""

from __future__ import annotations

from contextlib import contextmanager, suppress
from dataclasses import dataclass
from ipaddress import IPv4Address
import json
import logging
import math
from pathlib import Path
from queue import Empty, Queue
import shlex
import socket
import ssl
import struct
import subprocess
import sys
from threading import Event, Thread
import time
from urllib.parse import urlsplit

from openpi_ssh_png_transport import _load_config, _physical_interface, _ssh_command, autodl_ssh_client


STEP = 20000
CHECKPOINT_SHA256 = "3637eede2935af181ca3e2b1499ceb9e3c2d7965d00125e2885aa13df1c24190"
CHECKPOINT_DIGESTS = {
    5000: "bfe27a13df84ced36a04bbcbbe33428e90d82308db84c07c92c3adddfea70f74",
    11000: "3a7ea3a7d3e2ab84ca3c227788b9a827a7533b157ff6cfc6a94b7eaea0ae57f2",
    STEP: CHECKPOINT_SHA256,
    25000: "fc6aac8560887babb1e218e96835b0bf72abba08071f02e9032463b5b0041188",
    26000: "20673a95ebbb501036885cf9484b78af96aa4ab5ae2d434666d2975512e4f710",
}
NORM_SHA256 = "75b0111ad763a615bd6d047eb8785c00d2839216691e6e86b6659b245457282d"
INSTANCE = __import__("os").environ.get("PI05_INSTANCE", "unconfigured.invalid")
HOST = __import__("os").environ.get("PI05_HOST", "unconfigured.invalid")
PORT = 8443
URL = f"wss://{HOST}:{PORT}/jupyter/pi05-openpi/"
PAPERBOX_RUN = "pi05_b601rs_20261128_paperbox8_rtc_b32"
PAPERBOX_INSTANCE = __import__("os").environ.get("PI05_PAPERBOX_INSTANCE", "unconfigured.invalid")
PAPERBOX_HOST = __import__("os").environ.get("PI05_PAPERBOX_HOST", "unconfigured.invalid")
PAPERBOX_NORM_SHA256 = "5b3ad0a210755723904c8543f4b2ff4c7394fc4fa58a8f6c353ceab834692564"
PAPERBOX_CHECKPOINT_DIGESTS = {
    550: "c3c3407ebb0457bd5c1618047c62a2a73333f6077f67f14e858cd9663f3dab4a",
    1000: "d527bc2edc27deb52ecc12bb9a5c0630864f24ce93e970c933a09acad8bf9647",
}
JUPYTER_PYTHON = "/root/miniconda3/bin/python"
MODEL_PYTHON = "/root/autodl-tmp/pi05/env-native-cuda/bin/python"
LOGGER = logging.getLogger(__name__)
# WebSocket DEBUG logging includes handshake headers. Keep authentication out of logs.
LOGGER.setLevel(logging.WARNING)


@dataclass(frozen=True)
class _JupyterRoute:
    instance: str
    host: str
    url: str
    proxy_port: int
    backend_port: int
    norm_sha256: str
    checkpoint_run: str | None = None
    system_routing: bool = False


def _route(config, checkpoint_run):
    if checkpoint_run is None:
        if config["remote_backend_port"] != 8002:
            raise ValueError("The primary backend must use its approved loopback port.")
        return _JupyterRoute(INSTANCE, HOST, URL, 8000, 8002, NORM_SHA256)
    if checkpoint_run != PAPERBOX_RUN or config["remote_backend_port"] != 8000:
        raise ValueError("Select the approved shared-host paperbox backend and checkpoint run.")
    host = config.get("paperbox_jupyter_host", "")
    if host != PAPERBOX_HOST:
        raise ValueError("Supply the shared-host Jupyter hostname shown by the AutoDL console.")
    routing = config.get("paperbox_jupyter_routing", "physical")
    if routing not in ("physical", "system-tls"):
        raise ValueError("Select a recognized shared-host Jupyter routing mode.")
    url = f"wss://{host}:{PORT}/jupyter/pi05-paperbox8/"
    return _JupyterRoute(PAPERBOX_INSTANCE, host, url, 8002, 8000, PAPERBOX_NORM_SHA256, PAPERBOX_RUN,
                         system_routing=routing == "system-tls")


_READ_AUTH = r"""
from pathlib import Path
import json
import socket
import sys

for proc in Path('/proc').iterdir():
    if not proc.name.isdecimal():
        continue
    try:
        if (proc / 'comm').read_text().strip() != 'jupyter-lab':
            continue
        environment = (proc / 'environ').read_bytes().split(b'\0')
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
    custom = [Path(x.split(b'=', 1)[1].decode()) for x in environment if x.startswith(b'JUPYTER_RUNTIME_DIR=')]
    for directory in [*custom, Path('/root/.local/share/jupyter/runtime'), Path('/root/.cache/jupyter/runtime')]:
        record = directory / f'jpserver-{proc.name}.json'
        if not record.is_file():
            continue
        runtime = json.loads(record.read_text())
        if runtime.get('pid') != int(proc.name) or runtime.get('base_url', '').rstrip('/') != '/jupyter':
            continue
        token = runtime.get('token')
        if not token:
            sys.exit(21)
        addresses = socket.getaddrinfo(sys.argv[1], int(sys.argv[2]), socket.AF_INET, socket.SOCK_STREAM)
        addresses = list(dict.fromkeys(result[4][0] for result in addresses))
        sys.stdout.write(json.dumps({'token': token, 'addresses': addresses}))
        sys.exit(0)
sys.exit(22)
"""


_SERVE = r"""
from contextlib import suppress
from http import HTTPStatus

backend_port = int(sys.argv[3])
proxy_port = int(sys.argv[4])
checkpoint_run = sys.argv[5] or None

async def backend_healthy():
    reader, writer = await asyncio.open_connection('127.0.0.1', backend_port)
    try:
        request = b'GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n'
        writer.write(request)
        await writer.drain()
        return b' 200 ' in await reader.readline()
    finally:
        writer.close()

async def health(connection, request):
    if request.path != '/healthz':
        return None
    healthy = False
    with suppress(OSError, TimeoutError):
        healthy = await asyncio.wait_for(backend_healthy(), 1.0)
    return connection.respond(HTTPStatus.OK if healthy else HTTPStatus.SERVICE_UNAVAILABLE,
                              'OK\n' if healthy else 'Backend unavailable\n')

async def forward(connection):
    await _handle(connection, backend_port, int(sys.argv[2]), 4.0, False,
                  checkpoint_sha256=sys.argv[1], rtc_implementation='trained', checkpoint_run=checkpoint_run)

async def main_loop():
    async with serve(forward, '127.0.0.1', proxy_port, process_request=health, **_socket_options(MAX_REQUEST_BYTES)):
        print('READY', flush=True)
        await _wait_for_ssh_owner()

asyncio.run(main_loop())
"""


def _owner(config_path, checkpoint_step, checkpoint_sha256, checkpoint_run=None):
    """Run under the existing SSH supervisor environment, with no token on argv."""
    _validate_identity(checkpoint_step, checkpoint_sha256, checkpoint_run=checkpoint_run)
    config = _load_config(config_path)
    route = _route(config, checkpoint_run)
    interface = _physical_interface(config["physical_interface"])
    stopped = Event()

    def wait_for_parent():
        try:
            sys.stdin.buffer.read(1)
        finally:
            stopped.set()

    Thread(target=wait_for_parent, daemon=True).start()
    with autodl_ssh_client(config, interface=interface) as client:
        if _ssh_command(client, "hostname").strip() != route.instance:
            raise ValueError("The SSH host does not match the pinned Jupyter instance.")
        if stopped.is_set():
            return
        command = f"{JUPYTER_PYTHON} -B -c {shlex.quote(_READ_AUTH)} {shlex.quote(route.host)} {PORT}"
        _, auth, _ = client.exec_command(command, timeout=12)
        payload = auth.read(4096)
        if auth.channel.recv_exit_status() != 0:
            raise RuntimeError("Protected Jupyter runtime is unavailable.")
        record = json.loads(payload)
        token = record["token"]
        if not isinstance(token, str) or not 1 <= len(token) <= 2048 or not all(33 <= ord(c) <= 126 for c in token):
            raise ValueError("The protected Jupyter token has an invalid header format.")
        address = next((value for value in record["addresses"] if IPv4Address(value).is_global), None)
        if address is None or stopped.is_set():
            raise RuntimeError("No public address was available for the approved Jupyter hostname.")

        codec = Path(__file__).with_name("openpi_png_proxy.py").read_text(encoding="utf-8")
        code = "scope={'__name__':'openpi_jupyter_png_owner'}\n"
        code += f"exec(compile({codec!r}, 'openpi_png_proxy.py', 'exec'),scope)\n"
        code += f"exec(compile({_SERVE!r}, 'openpi_jupyter_png_owner.py', 'exec'),scope)"
        command = (f"{MODEL_PYTHON} -B -u -c {shlex.quote(code)} {checkpoint_sha256} {checkpoint_step} "
                   f"{route.backend_port} {route.proxy_port} {shlex.quote(route.checkpoint_run or '')}")
        lease, stdout, _ = client.exec_command(command, timeout=8)
        channel = lease.channel
        try:
            if stdout.readline().strip() != "READY":
                raise RuntimeError("The temporary Jupyter proxy could not claim its pinned loopback port.")
            channel.settimeout(2)
            channel.sendall(b".")
            # The only reader of this line is the parent subprocess pipe.
            print(json.dumps({"token": token, "address": address, "interface": interface}), flush=True)
            del token, record, payload
            while not stopped.wait(1):
                if channel.exit_status_ready() or not client.get_transport().is_active():
                    raise OSError("The Jupyter proxy owner disconnected.")
                channel.sendall(b".")
        finally:
            with suppress(OSError):
                channel.shutdown_write()
            deadline = time.monotonic() + 2
            while not channel.exit_status_ready() and time.monotonic() < deadline:
                time.sleep(0.05)
            channel.close()


@contextmanager
def _managed_owner(config_path, checkpoint_step, checkpoint_sha256, checkpoint_run=None):
    config = _load_config(config_path)
    if not config["supervisor_python"].is_file() or not config["credential_file"].is_file():
        raise FileNotFoundError("The existing supervisor and enrolled AutoDL SSH credential are required.")
    command = [str(config["supervisor_python"]), "-B", str(Path(__file__).resolve()), "--owner", str(config_path),
               str(checkpoint_step), checkpoint_sha256]
    if checkpoint_run is not None:
        command.append(checkpoint_run)
    owner = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             creationflags=subprocess.CREATE_NO_WINDOW)
    ready = Queue(maxsize=1)

    def read_startup():
        with suppress(OSError):
            ready.put(owner.stdout.readline(4096))

    Thread(target=read_startup, daemon=True).start()
    try:
        try:
            first = ready.get(timeout=35)
        except Empty:
            raise TimeoutError("The temporary Jupyter owner did not start within 35 seconds.") from None
        try:
            claim = json.loads(first)
        except (ValueError, TypeError):
            raise OSError("The Jupyter owner stopped during startup.") from None
        if "error" in claim:
            reason = claim["error"]
            raise OSError(f"The Jupyter owner could not start ({reason}).")
        yield owner, claim
    finally:
        with suppress(OSError):
            owner.stdin.close()
        try:
            owner.wait(timeout=4)
        except subprocess.TimeoutExpired:
            owner.terminate()
            try:
                owner.wait(timeout=2)
            except subprocess.TimeoutExpired:
                owner.kill()
                with suppress(subprocess.TimeoutExpired):
                    owner.wait(timeout=2)
        owner.stdout.close()


def _remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("The Jupyter handshake deadline expired.")
    return seconds


class _JupyterLink:
    def __init__(self, stream, deadline, checkpoint_step, checkpoint_sha256, route):
        self._stream = stream
        self._hello_deadline = deadline
        self._checkpoint_step = checkpoint_step
        self._checkpoint_sha256 = checkpoint_sha256
        self._route = route

    def send(self, packet):
        from openpi_png_proxy import compress_packet

        if self._hello_deadline is not None:
            raise RuntimeError("OpenPI metadata must be verified before sending an observation.")
        self._stream.send(compress_packet(packet))

    def recv(self, timeout=None):
        from openpi_png_proxy import MAX_REPLY_BYTES, PROXY_PROTOCOL, _unpack, validate_backend_hello

        if self._hello_deadline is None:
            return self._stream.recv(timeout=timeout)
        remaining = _remaining(self._hello_deadline)
        raw = self._stream.recv(timeout=remaining if timeout is None else min(timeout, remaining))
        envelope = _unpack(raw, MAX_REPLY_BYTES)
        if not isinstance(envelope, dict) or set(envelope) != {"protocol", "backend_hello"} or (
                envelope["protocol"] != PROXY_PROTOCOL):
            raise ValueError("The Jupyter route did not return the lossless OpenPI handshake.")
        backend = envelope["backend_hello"]
        metadata = validate_backend_hello(backend, self._checkpoint_step, checkpoint_sha256=self._checkpoint_sha256,
                                          rtc_implementation="trained", checkpoint_run=self._route.checkpoint_run)
        if metadata.get("norm_stats_sha256") != self._route.norm_sha256:
            raise ValueError("The Jupyter backend normalization differs from the frozen training conversion.")
        _remaining(self._hello_deadline)
        self._hello_deadline = None
        return backend

    def close_socket(self):
        self._stream.close_socket()

    def close(self):
        # Cancellation must not wait on a WebSocket close handshake or send lock.
        self.close_socket()


def _validate_identity(checkpoint_step, checkpoint_sha256, *, checkpoint_run=None):
    if checkpoint_run not in (None, PAPERBOX_RUN):
        raise ValueError("Unrecognized Jupyter checkpoint run.")
    digests = PAPERBOX_CHECKPOINT_DIGESTS if checkpoint_run == PAPERBOX_RUN else CHECKPOINT_DIGESTS
    if not checkpoint_sha256 or digests.get(checkpoint_step) != checkpoint_sha256:
        raise ValueError("This Jupyter route requires an independently pinned trained RTC snapshot identity.")


@contextmanager
def managed_jupyter_png(checkpoint_step, checkpoint_sha256, *, config_path, on_event=None, checkpoint_run=None):
    """Yield an OpenPITransport connector for an authenticated Jupyter path."""
    from websockets.exceptions import InvalidStatus, WebSocketException
    from websockets.sync.client import connect

    _validate_identity(checkpoint_step, checkpoint_sha256, checkpoint_run=checkpoint_run)
    config_path = Path(config_path).resolve()
    route = _route(_load_config(config_path), checkpoint_run)
    with _managed_owner(config_path, checkpoint_step, checkpoint_sha256, checkpoint_run) as (owner, claim):
        interface = claim["interface"]
        address = IPv4Address(claim["address"])
        if not address.is_global:
            raise ValueError("The Jupyter route needs its verified public IPv4.")
        tls = ssl.create_default_context()
        interface_option = struct.pack("!I", interface["index"])

        def connector(logical_url, timeout_s):
            parsed = urlsplit(logical_url)
            if (parsed.scheme != "ws" or parsed.hostname != "127.0.0.1" or parsed.port is None
                    or parsed.netloc != f"127.0.0.1:{parsed.port}" or parsed.path not in ("", "/")
                    or parsed.query or parsed.fragment):
                raise ValueError("The logical OpenPI URL must be an unadorned loopback address.")
            if not math.isfinite(timeout_s) or timeout_s <= 0:
                raise ValueError("The Jupyter handshake needs a finite positive timeout.")
            if owner.poll() is not None:
                raise OSError("The owned Jupyter route is no longer running.")
            deadline = time.monotonic() + timeout_s
            raw = None
            try:
                if route.system_routing:
                    raw = socket.create_connection((route.host, PORT), timeout=_remaining(deadline))
                else:
                    raw = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    raw.setsockopt(socket.IPPROTO_IP, 31, interface_option)
                    raw.bind((interface["address"], 0))
                    raw.settimeout(_remaining(deadline))
                    raw.connect((str(address), PORT))
                raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                compression = "deflate" if route.checkpoint_run == PAPERBOX_RUN else None
                session = connect(route.url, sock=raw, ssl=tls, server_hostname=route.host, proxy=None, compression=compression,
                                  additional_headers={"Authorization": f"token {claim['token']}"},
                                  open_timeout=_remaining(deadline), close_timeout=0.15,
                                  max_size=64 * 1024, max_queue=2, ping_interval=None, logger=LOGGER)
                return _JupyterLink(session, deadline, checkpoint_step, checkpoint_sha256, route)
            except BaseException as error:
                if raw is not None:
                    raw.close()
                if isinstance(error, InvalidStatus):
                    raise OSError(f"The approved Jupyter WebSocket returned HTTP {error.response.status_code}.") from None
                if isinstance(error, (OSError, WebSocketException)):
                    raise OSError(f"The Jupyter handshake failed ({type(error).__name__}).") from None
                raise

        if on_event is not None:
            on_event({"event": "openpi_jupyter_png_owner_ready", "checkpoint_step": checkpoint_step,
                      "checkpoint_sha256": checkpoint_sha256, "deployment_transport": "jupyter-png",
                      "image_codec": "png3-lossless", "payload_integrity": "sha256-original-msgpack",
                      "routing": "system-tls" if route.system_routing else "physical"})
        try:
            yield connector
        finally:
            claim.pop("token", None)


if __name__ == "__main__":
    if len(sys.argv) not in (5, 6) or sys.argv[1] != "--owner" or sys.stdin.isatty() or sys.stdout.isatty():
        raise SystemExit(2)
    try:
        _owner(Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4], *sys.argv[5:])
    except Exception as error:
        # Sanitize both early failures and errors after the readiness message.
        print(json.dumps({"error": type(error).__name__}), flush=True)
        raise SystemExit(1) from None

"""Manage the authenticated SSH tunnel and lossless PNG gateway for OpenPI."""

import argparse
import asyncio
from contextlib import ExitStack, contextmanager, suppress
import ctypes
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from ipaddress import IPv4Address
import json
import logging
import os
from pathlib import Path
from queue import Empty, Queue
import re
import shlex
import socket
from socketserver import BaseRequestHandler, ThreadingTCPServer
import struct
import subprocess
import sys
from threading import Event, Lock, Thread
import time


HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE.parent / "autodl" / "remote_transport.json"
READY_PREFIX = "SSH_PNG_FORWARD_READY "
REMOTE_LOG_PREFIX = "SSH_PNG_REMOTE "
STARTUP_SECONDS = 35
HELPER_OUTPUT_LOCK = Lock()
MARKERS = {
    "deployment_transport": "ssh-png",
    "image_codec": "png3-lossless",
    "payload_integrity": "sha256-original-msgpack",
}
PNG_CODEC = MARKERS["image_codec"]
REDCUBE_RTC_RUN = "pi05_b601rs_20261128_redcube8_rtc_b32"


def _selected_image_codec(checkpoint_run):
    if checkpoint_run != REDCUBE_RTC_RUN:
        return PNG_CODEC
    codec = os.environ.get("OPENPI_REDCUBE_WIRE_CODEC", PNG_CODEC)
    if codec not in (PNG_CODEC, "jpegls-green-lossless"):
        raise ValueError("Unrecognized red-cube lossless wire codec.")
    return codec


@dataclass(frozen=True)
class ManagedTransport:
    port: int
    metadata: dict


def _load_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema") not in ("openpi-ssh-png-remote-v1", "openpi-ssh-png-autodl-v2"):
        raise ValueError("Unrecognized OpenPI SSH transport configuration.")
    for key in ("known_hosts", "credential_file", "supervisor_python"):
        config[key] = path.parent / config[key]
    for key in ("ssh_port", "remote_backend_port"):
        if type(config[key]) is not int or not 1 <= config[key] <= 65535:
            raise ValueError(f"Invalid OpenPI SSH port {key}.")
    if not IPv4Address(config["ssh_upstream_ipv4"]).is_global:
        raise ValueError("The configured AutoDL SSH address must be a public IPv4 address.")
    return config


def _dpapi(payload, *, encrypt):
    from ctypes import wintypes

    class DataBlob(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_ubyte))]

    buffer = (ctypes.c_ubyte * len(payload)).from_buffer_copy(payload)
    source = DataBlob(len(payload), buffer)
    output = DataBlob()
    crypt32 = ctypes.WinDLL("Crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("Kernel32", use_last_error=True)
    function = crypt32.CryptProtectData if encrypt else crypt32.CryptUnprotectData
    function.argtypes = [ctypes.POINTER(DataBlob), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                         ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(DataBlob)]
    function.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    try:
        if not function(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(output)):
            raise ctypes.WinError(ctypes.get_last_error())
        return ctypes.string_at(output.data, output.size)
    finally:
        ctypes.memset(buffer, 0, len(payload))
        if output.data:
            ctypes.memset(output.data, 0, output.size)
            kernel32.LocalFree(output.data)


def _enroll(config):
    credential = sys.stdin.buffer.readline(4096).rstrip(b"\r\n")
    if not credential or len(credential) > 1024:
        raise ValueError("Pass the existing remote SSH password privately through stdin.")
    destination = config["credential_file"]
    sealed = _dpapi(credential, encrypt=True)
    with destination.open("xb") as handle:
        handle.write(sealed)
    print("Saved the remote SSH credential with Windows user-scoped encryption.", flush=True)


def _physical_interface(alias):
    environment = {**os.environ, "OPENPI_SSH_PHYSICAL_INTERFACE": alias}
    command = """
$nic = @(Get-NetAdapter -Physical | Where-Object { $_.Name -ceq $env:OPENPI_SSH_PHYSICAL_INTERFACE -and $_.Status -eq 'Up' })
if ($nic.Count -ne 1) { throw 'Configured physical network interface is unavailable' }
$ip = @(Get-NetIPAddress -AddressFamily IPv4 -InterfaceIndex $nic[0].ifIndex | Where-Object { $_.AddressState -eq 'Preferred' -and -not $_.SkipAsSource })
if ($ip.Count -ne 1) { throw 'Expected one preferred IPv4 address on the configured interface' }
[pscustomobject]@{ index = $nic[0].ifIndex; address = $ip[0].IPAddress } | ConvertTo-Json -Compress
"""
    process = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command], env=environment,
        capture_output=True, text=True, timeout=10, check=True, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return json.loads(process.stdout)


def _copy_stream(source, destination, close_write):
    try:
        while block := source.recv(65536):
            destination.sendall(block)
        close_write()
    except (OSError, EOFError):
        pass


class _SSHForwardHandler(BaseRequestHandler):
    def handle(self):
        destination = self.server.destination
        if destination is None:
            return
        transport, target_port, *traces = destination
        trace = traces[0] if traces else None
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with transport.open_channel(
            "direct-tcpip", ("127.0.0.1", target_port), self.client_address, timeout=5,
        ) as channel:
            close_local_write = lambda: self.request.shutdown(socket.SHUT_WR)
            if trace is None:
                Thread(target=_copy_stream, args=(self.request, channel, channel.shutdown_write), daemon=True).start()
                _copy_stream(channel, self.request, close_local_write)
            else:
                source_port = self.client_address[1]
                Thread(target=trace.copy, args=("upload", self.request, channel, channel.shutdown_write, source_port),
                       daemon=True).start()
                trace.copy("download", channel, self.request, close_local_write, source_port)


class _SSHForward(ThreadingTCPServer):
    daemon_threads = True
    destination = None


def _ssh_command(client, command):
    _, stdout, stderr = client.exec_command(command, timeout=8)
    output, problem = stdout.read(), stderr.read()
    if stdout.channel.recv_exit_status():
        raise RuntimeError(f"remote SSH command failed: {problem.decode(errors='replace').strip()}")
    return output.decode().strip()


def _clean_cloud_proxy(client, files, directory, script):
    transport = client.get_transport()
    if transport is None or not transport.is_active():
        # The remote proxy lease ends independently of a lost SSH connection.
        return
    pid_file = f"{directory}/proxy.pid"
    path = shlex.quote(script)
    _ssh_command(client, (
        f"pid=$(cat {shlex.quote(pid_file)} 2>/dev/null || true); "
        "case \"$pid\" in ''|*[!0-9]*) exit 0;; esac; "
        f"owns() {{ [ -r /proc/$1/cmdline ] && tr '\\0' '\\n' </proc/$1/cmdline 2>/dev/null | grep -Fxq {path}; }}; "
        "if owns \"$pid\"; then "
        "children=$(cat /proc/$pid/task/$pid/children 2>/dev/null || true); "
        "kill -TERM \"$pid\"; "
        "for i in $(seq 1 40); do "
        "alive=0; for candidate in $pid $children; do if owns \"$candidate\"; then alive=1; fi; done; "
        "[ \"$alive\" -eq 0 ] && exit 0; sleep 0.1; done; exit 1; fi"
    ))
    for item in (pid_file, script):
        with suppress(FileNotFoundError):
            files.remove(item)
    with suppress(FileNotFoundError):
        files.rmdir(directory)


def _windows_qpc_ns():
    """Use the same Windows QPC epoch as the native operator's Python 3.13."""
    counter, frequency = ctypes.c_longlong(), ctypes.c_longlong()
    kernel = ctypes.windll.kernel32
    if not kernel.QueryPerformanceCounter(ctypes.byref(counter)) or not kernel.QueryPerformanceFrequency(ctypes.byref(frequency)):
        raise OSError("Could not read the Windows performance counter.")
    return counter.value * 1_000_000_000 // frequency.value


def _write_helper_line(line):
    with HELPER_OUTPUT_LOCK:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def _drain_remote(stream, ready=None):
    try:
        for line in stream:
            line = line.rstrip()
            if ready is not None:
                bound = re.match(r"READY cloud lossless OpenPI 127\.0\.0\.1:(\d+) ", line)
                if bound is not None:
                    ready.put(int(bound[1]))
            if line.startswith('{"event":"openpi_png_clock_probe",'):
                received = _windows_qpc_ns()
                clock = json.loads(line)
                clock["local_received_ns"] = received
                line = json.dumps(clock, separators=(",", ":"))
            _write_helper_line(REMOTE_LOG_PREFIX + line)
    finally:
        if ready is not None:
            ready.put(None)


@contextmanager
def autodl_ssh_client(config, *, interface=None):
    import paramiko

    if interface is None:
        interface = _physical_interface(config["physical_interface"])
    address = (config["ssh_upstream_ipv4"], config["ssh_port"])
    with ExitStack() as stack:
        connection = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
        connection.setsockopt(socket.IPPROTO_IP, 31, struct.pack("!I", interface["index"]))
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        connection.bind((interface["address"], 0))
        connection.settimeout(8)
        connection.connect(address)
        client = stack.enter_context(paramiko.SSHClient())
        client.load_host_keys(str(config["known_hosts"]))
        client.set_missing_host_key_policy(paramiko.RejectPolicy())
        credential = _dpapi(config["credential_file"].read_bytes(), encrypt=False).decode("utf-8")
        client.connect(
            config["ssh_host"], config["ssh_port"], sock=connection, username=config["ssh_user"],
            password=credential, allow_agent=False, look_for_keys=False, compress=True, auth_timeout=8,
            banner_timeout=8, channel_timeout=5,
        )
        del credential
        transport = client.get_transport()
        transport.set_keepalive(15)
        yield client


@contextmanager
def _remote_ssh_proxy(config, checkpoint_step, checkpoint_sha256, rtc_implementation, stopping, phase_trace,
                      checkpoint_run=None, image_codec=PNG_CODEC):
    interface = _physical_interface(config["physical_interface"])
    if stopping.is_set():
        raise InterruptedError("remote SSH owner closed.")
    with ExitStack() as stack:
        client = stack.enter_context(autodl_ssh_client(config, interface=interface))
        if stopping.is_set():
            raise InterruptedError("remote SSH owner closed.")
        transport = client.get_transport()
        files = stack.enter_context(client.open_sftp())
        directory = _ssh_command(client, "mktemp -d /tmp/pi05-ssh-png.XXXXXXXX")
        if not re.fullmatch(r"/tmp/pi05-ssh-png\.[A-Za-z0-9]{8}", directory):
            raise RuntimeError("Could not verify the private remote proxy directory.")
        script = f"{directory}/openpi_png_proxy.py"
        stack.callback(_clean_cloud_proxy, client, files, directory, script)
        source = (HERE / "openpi_png_proxy.py").read_bytes()
        files.putfo(BytesIO(source), script, file_size=len(source))
        files.chmod(script, 0o600)
        if _ssh_command(client, f"sha256sum -- {shlex.quote(script)}").split()[0] != sha256(source).hexdigest():
            raise RuntimeError("The uploaded PNG proxy source did not match the local file.")
        if stopping.is_set():
            raise InterruptedError("remote SSH owner closed.")
        cleanup = f"rm -f -- proxy.pid openpi_png_proxy.py; rmdir -- {shlex.quote(directory)}"
        trace_flag = " --phase-trace" if phase_trace else ""
        rtc_flag = " --rtc-implementation trained" if rtc_implementation == "trained" else ""
        run_flag = f" --checkpoint-run {shlex.quote(checkpoint_run)}" if checkpoint_run else ""
        command = (
            f"cd {shlex.quote(directory)} || exit; exec 3<&0; trap {shlex.quote(cleanup)} EXIT; "
            f"{shlex.quote(config['remote_python'])} -B -u {shlex.quote(script)} "
            f"serve-cloud --port 0 --backend-port {config['remote_backend_port']} --managed-stdin "
            f"--checkpoint-step {checkpoint_step} --checkpoint-sha256 {checkpoint_sha256}"
            f"{trace_flag}{rtc_flag}{run_flag} --image-codec {shlex.quote(image_codec)} <&3 & "
            "proxy_pid=$!; printf '%s\\n' \"$proxy_pid\" >proxy.pid; wait \"$proxy_pid\""
        )
        owner, stdout, stderr = client.exec_command(command)
        stack.callback(owner.close)
        ready = Queue()
        Thread(target=_drain_remote, args=(stdout, ready), daemon=True).start()
        Thread(target=_drain_remote, args=(stderr,), daemon=True).start()
        deadline = time.monotonic() + 15
        while not stopping.is_set():
            try:
                target = ready.get(timeout=0.2)
            except Empty:
                if time.monotonic() >= deadline:
                    raise TimeoutError("remote PNG proxy did not acknowledge startup in 15 seconds.") from None
                continue
            if target is None or not 1 <= target <= 65535 or target == config["remote_backend_port"]:
                raise RuntimeError("remote PNG proxy ended before announcing a separate loopback port.")
            break
        else:
            raise InterruptedError("remote SSH owner closed.")
        yield transport, target, owner, stdout


def _run_ssh_helper(config, checkpoint_step, checkpoint_sha256, rtc_implementation=None, checkpoint_run=None,
                    image_codec=PNG_CODEC):
    stopping = Event()
    phase_trace = os.environ.get("OPENPI_PNG_PHASE_TRACE") == "1"

    def wait_for_owner_exit():
        try:
            # A startup error can exit while the owner pipe is still open.
            os.read(sys.stdin.fileno(), 1)
        finally:
            stopping.set()

    Thread(target=wait_for_owner_exit, daemon=True).start()
    with ExitStack() as stack:
        forward = stack.enter_context(_SSHForward(("127.0.0.1", 0), _SSHForwardHandler))
        Thread(target=forward.serve_forever, daemon=True).start()
        stack.callback(forward.shutdown)
        announced = False
        while not stopping.is_set():
            try:
                with _remote_ssh_proxy(config, checkpoint_step, checkpoint_sha256, rtc_implementation,
                                       stopping, phase_trace, checkpoint_run, image_codec) as (transport, target, owner, stdout):
                    wire_trace = None
                    if phase_trace:
                        from openpi_ssh_wire_trace import SSHWireTrace
                        wire_trace = SSHWireTrace(
                            transport, _windows_qpc_ns,
                            lambda item: _write_helper_line(REMOTE_LOG_PREFIX + json.dumps(item, separators=(",", ":"))),
                        )
                    forward.destination = (transport, target, wire_trace)
                    try:
                        if not announced:
                            _write_helper_line(READY_PREFIX + json.dumps({
                                "upstream_port": forward.server_address[1],
                                "remote_proxy_port": target,
                                "ssh_compression": [transport.local_compression, transport.remote_compression],
                            }))
                            announced = True
                        else:
                            _write_helper_line(REMOTE_LOG_PREFIX + json.dumps({
                                "event": "openpi_ssh_png_reconnected", "remote_proxy_port": target,
                            }))
                        while not stopping.is_set():
                            if not transport.is_active() or stdout.channel.exit_status_ready():
                                raise ConnectionError("remote PNG proxy connection ended during the managed session.")
                            heartbeat = f"{_windows_qpc_ns()}\n".encode("ascii") if phase_trace else b"."
                            owner.write(heartbeat)
                            owner.flush()
                            stopping.wait(1)
                    finally:
                        forward.destination = None
                        if wire_trace is not None:
                            wire_trace.close()
            except Exception as error:
                if stopping.is_set():
                    break
                if not announced:
                    raise
                _write_helper_line(REMOTE_LOG_PREFIX + json.dumps({
                    "event": "openpi_ssh_png_reconnecting", "reason": str(error),
                }))
                stopping.wait(0.5)


@contextmanager
def _ssh_forward_owner(config_path, config, checkpoint_step, checkpoint_sha256, on_event, rtc_implementation,
                       checkpoint_run=None, image_codec=PNG_CODEC):
    args = [str(config["supervisor_python"]), "-B", str(Path(__file__).resolve()), "--config", str(config_path),
            "serve-ssh", "--checkpoint-step", str(checkpoint_step), "--checkpoint-sha256", checkpoint_sha256,
            "--image-codec", image_codec]
    if rtc_implementation is not None:
        args.extend(("--rtc-implementation", rtc_implementation))
    if checkpoint_run is not None:
        args.extend(("--checkpoint-run", checkpoint_run))
    process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", creationflags=subprocess.CREATE_NO_WINDOW)
    updates = Queue()
    tail = []
    closing = Event()

    def collect_status():
        for line in process.stdout:
            if line.startswith(READY_PREFIX):
                updates.put(json.loads(line[len(READY_PREFIX):]))
            else:
                tail[:] = (tail + [line.strip()])[-8:]
                if line.startswith(REMOTE_LOG_PREFIX) and on_event is not None:
                    with suppress(json.JSONDecodeError):
                        value = json.loads(line[len(REMOTE_LOG_PREFIX):])
                        if isinstance(value, dict):
                            on_event(value)
        updates.put(None)
        if not closing.is_set() and on_event is not None:
            on_event({"event": "openpi_ssh_png_disconnected", "recent_transport_output": list(tail)})

    reader = Thread(target=collect_status, daemon=True)
    reader.start()
    try:
        try:
            ready = updates.get(timeout=STARTUP_SECONDS)
        except Empty:
            raise TimeoutError("remote SSH tunnel startup timed out.") from None
        if ready is None:
            raise RuntimeError("remote SSH tunnel startup failed: " + " | ".join(tail))
        yield ready
    except Exception as error:
        if tail:
            error.add_note("remote transport diagnostics: " + " | ".join(tail))
        raise
    finally:
        closing.set()
        process.stdin.close()
        try:
            process.wait(timeout=12)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=3)
        reader.join(timeout=2)
        process.stdout.close()
        if process.returncode and sys.exc_info()[0] is None:
            raise RuntimeError("remote SSH transport did not shut down cleanly: " + " | ".join(tail))


class _PacketLogHandler(logging.Handler):
    def __init__(self, on_event, gateway_thread):
        super().__init__(logging.INFO)
        self.on_event = on_event
        self.gateway_thread = gateway_thread

    def emit(self, record):
        if record.thread != self.gateway_thread.ident:
            return
        with suppress(json.JSONDecodeError):
            self.on_event(json.loads(record.getMessage()))


@contextmanager
def _local_gateway(port, upstream_port, checkpoint_step, on_event, checkpoint_sha256, rtc_implementation,
                   checkpoint_run=None, image_codec=PNG_CODEC):
    from openpi_png_proxy import LOGGER, local_listener

    ready = Queue()
    stopping = Event()

    async def serve():
        try:
            async with local_listener(port, upstream_port, checkpoint_step, checkpoint_sha256=checkpoint_sha256,
                                      rtc_implementation=rtc_implementation, checkpoint_run=checkpoint_run,
                                      image_codec=image_codec) as listener:
                ready.put(listener.sockets[0].getsockname()[1])
                await asyncio.to_thread(stopping.wait)
        except Exception as error:
            ready.put(error)

    thread = Thread(target=lambda: asyncio.run(serve()), daemon=True)
    trace_handler = None
    previous_level = LOGGER.level
    if on_event is not None and os.environ.get("OPENPI_PNG_PHASE_TRACE") == "1":
        trace_handler = _PacketLogHandler(on_event, thread)
        LOGGER.setLevel(logging.INFO)
        LOGGER.addHandler(trace_handler)
    thread.start()
    try:
        result = ready.get(timeout=6)
        if isinstance(result, Exception):
            raise result
        yield result
    finally:
        stopping.set()
        thread.join(timeout=8)
        if trace_handler is not None:
            LOGGER.removeHandler(trace_handler)
            LOGGER.setLevel(previous_level)


def _validated_metadata(port, checkpoint_step, checkpoint_sha256, rtc_implementation=None, checkpoint_run=None,
                        image_codec=PNG_CODEC):
    from openpi_png_proxy import validate_backend_hello
    from websockets.sync.client import connect

    with connect(f"ws://127.0.0.1:{port}", compression=None, proxy=None, open_timeout=4, close_timeout=1) as session:
        metadata = validate_backend_hello(session.recv(timeout=5), checkpoint_step,
                                          checkpoint_sha256=checkpoint_sha256, rtc_implementation=rtc_implementation,
                                          checkpoint_run=checkpoint_run, image_codec=image_codec)
    expected = {**MARKERS, "image_codec": image_codec}
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"The managed OpenPI endpoint disagrees with expected {key}.")
    return metadata


@contextmanager
def managed_transport(checkpoint_step, checkpoint_sha256, local_port, on_event=None, *,
                      config_path=DEFAULT_CONFIG, rtc_implementation=None, checkpoint_run=None):
    """Open one independent SSH connection. A zero port binds an available loopback port."""
    from openpi_png_proxy import checkpoint_identity

    config_path = Path(config_path).resolve()
    image_codec = _selected_image_codec(checkpoint_run)
    config = _load_config(config_path)
    if not config["credential_file"].is_file():
        raise FileNotFoundError("The AutoDL SSH credential has not been enrolled for this Windows account.")
    if not isinstance(checkpoint_sha256, str):
        raise ValueError("The SSH+PNG route requires a pinned checkpoint SHA-256.")
    checkpoint_identity(checkpoint_step, checkpoint_sha256, rtc_implementation=rtc_implementation,
                        checkpoint_run=checkpoint_run)
    if type(local_port) is not int or not 0 <= local_port <= 65535:
        raise ValueError("Use a valid local OpenPI port.")
    with _ssh_forward_owner(config_path, config, checkpoint_step, checkpoint_sha256, on_event,
                            rtc_implementation, checkpoint_run, image_codec) as forward:
        with _local_gateway(local_port, forward["upstream_port"], checkpoint_step, on_event,
                            checkpoint_sha256, rtc_implementation, checkpoint_run, image_codec) as bound_port:
            metadata = _validated_metadata(bound_port, checkpoint_step, checkpoint_sha256, rtc_implementation,
                                           checkpoint_run, image_codec)
            if on_event is not None:
                on_event({"event": "openpi_ssh_png_ready", "port": bound_port, "metadata": metadata,
                          "remote_proxy_port": forward["remote_proxy_port"],
                          "ssh_compression": forward["ssh_compression"]})
            yield ManagedTransport(port=bound_port, metadata=metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("enroll-credential", help="Seal a password passed on stdin for the current Windows user.")
    serve = commands.add_parser("serve-ssh", help="Run the SSH and remote proxy supervisor until stdin closes.")
    serve.add_argument("--checkpoint-step", required=True, type=int)
    serve.add_argument("--rtc-implementation", choices=("trained",))
    serve.add_argument("--checkpoint-sha256", required=True)
    serve.add_argument("--checkpoint-run")
    serve.add_argument("--image-codec", choices=(PNG_CODEC, "jpegls-green-lossless"), default=PNG_CODEC)
    options = parser.parse_args()
    config = _load_config(options.config.resolve())
    if options.command == "enroll-credential":
        _enroll(config)
    else:
        # The lightweight supervisor has Paramiko only. The remote and local
        # PNG peers validate the full checkpoint identity before forwarding.
        if not re.fullmatch(r"[0-9a-f]{64}", options.checkpoint_sha256):
            parser.error("Provide a pinned checkpoint SHA-256.")
        if options.checkpoint_run is not None and options.rtc_implementation != "trained":
            parser.error("A checkpoint run requires training-time RTC.")
        _run_ssh_helper(config, options.checkpoint_step, options.checkpoint_sha256, options.rtc_implementation,
                        options.checkpoint_run, options.image_codec)


if __name__ == "__main__":
    main()

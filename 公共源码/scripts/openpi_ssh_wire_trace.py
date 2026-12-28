"""Trace Windows SSH forwarding writes and the physical socket's TCP counters."""

import ctypes
from ctypes import wintypes
from contextlib import suppress
from queue import Empty, Full, Queue
from threading import Event, Thread
from uuid import uuid4


SIO_TCP_INFO = 0xD8000027
DWORD = wintypes.DWORD


class TcpInfoV0(ctypes.Structure):
    _fields_ = [
        ("state", DWORD),
        ("mss_bytes", DWORD),
        ("connection_age_ms", ctypes.c_uint64),
        ("timestamps_enabled", ctypes.c_ubyte),
        ("rtt_us", DWORD),
        ("min_rtt_us", DWORD),
        ("in_flight_bytes", DWORD),
        ("congestion_window_bytes", DWORD),
        ("send_window_bytes", DWORD),
        ("receive_window_bytes", DWORD),
        ("receive_buffer_bytes", DWORD),
        ("bytes_out", ctypes.c_uint64),
        ("bytes_in", ctypes.c_uint64),
        ("reordered_bytes", DWORD),
        ("retransmitted_bytes", DWORD),
        ("fast_retransmits", DWORD),
        ("duplicate_acks", DWORD),
        ("timeout_episodes", DWORD),
        ("syn_retransmits", ctypes.c_ubyte),
    ]


ws2 = ctypes.WinDLL("Ws2_32.dll")
ws2.WSAIoctl.argtypes = [
    ctypes.c_size_t, DWORD, ctypes.c_void_p, DWORD, ctypes.c_void_p, DWORD,
    ctypes.POINTER(DWORD), ctypes.c_void_p, ctypes.c_void_p,
]
ws2.WSAIoctl.restype = ctypes.c_int
ws2.WSAGetLastError.restype = ctypes.c_int


def sample_socket(sock):
    info = TcpInfoV0()
    version = DWORD(0)
    returned = DWORD()
    status = ws2.WSAIoctl(
        sock.fileno(), SIO_TCP_INFO, ctypes.byref(version), ctypes.sizeof(version),
        ctypes.byref(info), ctypes.sizeof(info), ctypes.byref(returned), None, None,
    )
    if status != 0:
        raise OSError(ws2.WSAGetLastError(), "SIO_TCP_INFO failed")
    if returned.value != ctypes.sizeof(info):
        raise OSError(f"SIO_TCP_INFO returned {returned.value} bytes for TCP_INFO_v0")
    return {key: getattr(info, key) for key, _ in TcpInfoV0._fields_}


class SSHWireTrace:
    """Time loopback-to-SSH writes and TCP retransmits without logging payloads."""

    def __init__(self, transport, timestamp_ns, emit):
        self.sock = transport.sock
        self.timestamp_ns = timestamp_ns
        self.emit = emit
        self.link = uuid4().hex
        self.events = Queue(maxsize=1024)
        self.stopped = Event()
        self.active_until_ns = 0
        self.worker = Thread(target=self._drain, name="openpi-ssh-wire-trace", daemon=True)
        self.worker.start()

    def _sample(self):
        try:
            sample = sample_socket(self.sock)
        except OSError:
            return None
        return {key: sample[key] for key in ("bytes_out", "bytes_in", "retransmitted_bytes",
                                             "timeout_episodes", "in_flight_bytes", "rtt_us")}

    def _record(self, event):
        with suppress(Full):
            self.events.put_nowait(event)

    def copy(self, direction, source, destination, close_write, source_port):
        try:
            while block := source.recv(65536):
                observed = self.timestamp_ns()
                self.active_until_ns = observed + 4_000_000_000
                before = self._sample()
                started = self.timestamp_ns()
                details = {"link": self.link, "direction": direction, "loopback_source_port": source_port,
                           "bytes": len(block),
                           "loopback_read_ns": observed, "write_begin_ns": started}
                self._record({"event": "openpi_ssh_wire_write_begin", **details})
                written = False
                try:
                    destination.sendall(block)
                    written = True
                finally:
                    finished = self.timestamp_ns()
                    self._record({"event": "openpi_ssh_wire_write_end", **details, "write_end_ns": finished,
                                  "completed": written, "tcp_before": before, "tcp_after": self._sample()})
            close_write()
        except (OSError, EOFError):
            pass

    def _drain(self):
        previous = None
        next_sample = 0
        while not self.stopped.is_set() or not self.events.empty():
            now = self.timestamp_ns()
            if now >= next_sample:
                next_sample = now + 15_000_000
                if now <= self.active_until_ns:
                    sample = self._sample()
                    if sample and previous and any(sample[key] != previous[key] for key in
                                                   ("retransmitted_bytes", "timeout_episodes")):
                        self.emit({"event": "openpi_ssh_wire_tcp_change", "link": self.link,
                                   "previous_sample_ns": previous["timestamp_ns"], "timestamp_ns": now,
                                   "tcp_before": previous, "tcp_after": sample})
                    previous = {**sample, "timestamp_ns": now} if sample else None
                else:
                    previous = None
            try:
                self.emit(self.events.get(timeout=.015 if previous else .05))
            except Empty:
                pass

    def close(self):
        self.stopped.set()
        self.worker.join(timeout=1)

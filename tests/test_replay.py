from concurrent.futures import ThreadPoolExecutor
import csv
import json
import shutil
import socket
import ssl
import struct
import subprocess
from threading import Event

import pytest
import torch

from src import replay


@pytest.fixture
def payload(tmp_path):
    checkpoint = {
        "actor": {"params": torch.ones(52_742)},
        "reward_critic": {"q_weights": torch.zeros(32), "readout": torch.ones(22_545)},
        "safety_critic": {"q_weights": torch.zeros(32), "readout": torch.ones(22_545)},
        "lagrange_multiplier": 0.875,
        "config": {"seed": 19},
    }
    torch.save(checkpoint, tmp_path / "model.pt")
    folder = tmp_path / "payload"
    replay.prepare(tmp_path, folder)
    return folder


def test_messages(payload):
    (aggregate, sync), _ = replay.load_payload(payload)
    assert (len(aggregate), len(sync)) == (391_848, 391_592)
    offset = 52_742 * 4
    assert struct.unpack_from("<64f", aggregate, offset) == (0.,) * 32 + (1.,) * 32
    assert struct.unpack_from("<32f", sync, offset) == (0.,) * 32
    assert aggregate[-8:] == sync[-8:] == struct.pack("<d", 0.875)
    (payload / "aggregation.bin").write_bytes(bytes(len(aggregate)))
    with pytest.raises(ValueError, match="manifest"):
        replay.load_payload(payload)


@pytest.mark.parametrize("mbps", [100, 1000])
def test_chunk_deadlines(monkeypatch, mbps):
    now = [0]

    def wait(t):
        now[0] += round(t * 1e9)

    class Receiver:
        received = 0

        def sendall(self, view):
            self.received += len(view)
            assert now[0] * mbps == self.received * 8000

    monkeypatch.setattr(replay, "perf_counter_ns", lambda: now[0])
    monkeypatch.setattr(replay, "sleep", wait)
    tracker = Receiver()
    replay.send_paced(tracker, bytes(391_848), mbps)
    assert tracker.received == 391_848


def test_report_uses_measured_trials(tmp_path):
    samples = [dict(clients=n, rate_Mbps=rate, trial=i, warmup=int(i == 0),
                    communication_ns=(i or 80) * 1_000_000)
               for n in replay.CLIENTS for rate in replay.RATES for i in range(12)]
    replay.report(tmp_path, samples, {})
    with (tmp_path / "table3.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [round(float(row["volume_MB"]), 3) for row in rows] == [3.134, 7.051, 14.885, 38.389, 77.561]
    for row in rows:
        assert float(row["communication_100Mbps_s"]) == 0.006
        assert float(row["communication_1Gbps_s"]) == 0.006


@pytest.fixture
def tls_files(tmp_path):
    openssl = shutil.which("openssl")
    if not openssl:
        pytest.skip("OpenSSL CLI required for temporary localhost certificate")
    cert = tmp_path / "server.pem"
    key = tmp_path / "server.key"
    config = tmp_path / "openssl.cnf"
    config.write_text("[req]\ndistinguished_name=dn\n[dn]\nCN=localhost\n", encoding="ascii")
    subprocess.run([openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                    "-config", str(config), "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost",
                    "-keyout", str(key), "-out", str(cert)], check=True, capture_output=True)
    return cert, key


@pytest.mark.parametrize("hostname", ["localhost", "wrong.example"])
def test_tls_loopback(tmp_path, payload, tls_files, hostname, monkeypatch):
    cert, key = tls_files
    addr = "127.0.0.1"
    output = tmp_path / "results"
    ready = Event()
    port = []
    listen = socket.socket.listen

    def listening(sock, backlog):
        listen(sock, backlog)
        port.append(sock.getsockname()[1])
        ready.set()

    monkeypatch.setattr(socket.socket, "listen", listening)
    monkeypatch.setattr(replay, "CLIENTS", (5, 10))
    monkeypatch.setattr(replay, "REPEATS", 1)
    with ThreadPoolExecutor(max_workers=1) as executor:
        server = executor.submit(replay.serve, addr, addr, 0, cert, key)
        assert ready.wait(timeout=5)
        if hostname != "localhost":
            with pytest.raises(ssl.SSLCertVerificationError):
                replay.client(addr, hostname, port[0], cert, payload, output)
            with pytest.raises((ssl.SSLError, ConnectionResetError)):
                server.result(timeout=5)
            assert not output.exists()
            return
        replay.client(addr, hostname, port[0], cert, payload, output)
        server.result(timeout=5)
    protocol = json.loads((output / "timing_protocol.json").read_text())
    assert protocol["tls_connections"] == 1 and protocol["loopback"]
    with (output / "communication_samples.csv").open() as stream:
        samples = list(csv.DictReader(stream))
    assert len(samples) == 8
    for s in samples:
        size = (int(s["clients"]) - 1) * 783_440
        assert int(s["communication_ns"]) * int(s["rate_Mbps"]) >= size * 8000

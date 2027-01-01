"""Table 3 communication replay on two hosts over a single TLS connection.

Run 'prepare' in the training project. Only Python's standard library is
needed on the server. Example with a certificate valid for ring.example:

  python -m src.replay prepare --run train --payload payload
  python replay.py serve --bind 192.0.2.1 --allow-ip 192.0.2.2 --cert server.pem --key server.key
  python -m src.replay client --host 192.0.2.1 --server-name ring.example --ca ca.pem --payload payload --output results

Each logical hop reverses the physical sender. The last message always
returns to the initiating client, so elapsed times use one monotonic clock.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import ipaddress
import json
from pathlib import Path
import socket
import ssl
from statistics import median
import struct
from time import perf_counter_ns, sleep


CLIENTS = (5, 10, 20, 50, 100)
RATES = (100, 1000)
REPEATS = 11
SIZES = (391_848, 391_592)
NAMES = ("aggregation.bin", "synchronization.bin")
CHUNK = 16_384


def prepare(run: Path, payload: Path):
    """Encode the IEEE 33-bus Q-CMDP checkpoint once, outside the replay."""
    import torch
    from .scaling import message_bytes

    path = run / "model.pt"
    model = path.read_bytes()
    from io import BytesIO
    weights = torch.load(BytesIO(model), map_location="cpu", weights_only=True)
    weights.pop("config", None)
    if message_bytes(weights) != SIZES:
        raise ValueError("Expected an IEEE 33-bus Q-CMDP checkpoint")
    aggregate, sync = bytearray(), bytearray()
    for block, count in (("actor", 52_742), ("reward_critic", 22_577), ("safety_critic", 22_577)):
        tensors = weights[block]
        if sum(t.numel() for t in tensors.values()) != count:
            raise ValueError(f"Unexpected parameter count for {block}")
        for key, value in sorted(tensors.items()):
            if value.dtype != torch.float32:
                raise ValueError("Expected float32 model tensors")
            value = value.detach()
            data = value.numpy().astype("<f4", copy=False).tobytes()
            sync.extend(data)
            if key == "q_weights":
                if value.numel() != 32 or block == "actor":
                    raise ValueError("Expected 32 variational angles per critic")
                for channel in (value.sin(), value.cos()):
                    aggregate.extend(channel.numpy().astype("<f4", copy=False).tobytes())
            else:
                aggregate.extend(data)
    payload.mkdir(parents=True, exist_ok=True)
    meta = {"model_sha256": hashlib.sha256(model).hexdigest(), "files": {}}
    for name, buf, size in zip(NAMES, (aggregate, sync), SIZES):
        buf.extend(struct.pack("<d", weights["lagrange_multiplier"]))
        if len(buf) != size:
            raise ValueError(f"Unexpected message length for {name}")
        (payload / name).write_bytes(buf)
        meta["files"][name] = dict(bytes=size, sha256=hashlib.sha256(buf).hexdigest())
    (payload / "payload.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_payload(folder):
    meta = json.loads((folder / "payload.json").read_text(encoding="utf-8"))
    messages = tuple((folder / name).read_bytes() for name in NAMES)
    for name, data, size in zip(NAMES, messages, SIZES):
        if len(data) != size or meta["files"][name] != dict(bytes=size, sha256=hashlib.sha256(data).hexdigest()):
            raise ValueError(f"Payload does not match manifest: {name}")
    return messages, meta


def receive(conn, size):
    data = bytearray(size)
    remaining = memoryview(data)
    while remaining:
        n = conn.recv_into(remaining)
        if n == 0:
            raise ConnectionError("TLS stream closed before the message was complete")
        remaining = remaining[n:]
    return data


def send_paced(conn, message, mbps):
    """Release each TLS-sized chunk at its cumulative payload deadline."""
    view = memoryview(message)
    start = perf_counter_ns()
    for offset in range(0, len(view), CHUNK):
        end = min(len(view), offset + CHUNK)
        deadline = start + (end * 8_000 + mbps - 1) // mbps
        while (wait := deadline - perf_counter_ns()) > 0:
            sleep(wait / 1e9)
        conn.sendall(view[offset:end])


def replay(conn, messages, initiator):
    """Both peers run the same schedule, with opposite sender parity."""
    samples = []
    for n in CLIENTS:
        hops = (messages[0],) * (n - 1) + (messages[1],) * (n - 1)
        for rate in RATES:
            for trial in range(REPEATS + 1):
                start = perf_counter_ns()
                for i, data in enumerate(hops):
                    if (i % 2 == 0) == initiator:
                        send_paced(conn, data, rate)
                    elif receive(conn, len(data)) != data:
                        raise ValueError("Unexpected bytes in a ring message")
                elapsed = perf_counter_ns() - start
                if initiator:
                    samples.append(dict(clients=n, rate_Mbps=rate, trial=trial,
                                        warmup=int(trial == 0), communication_ns=elapsed))
            if initiator:
                print(f"Completed {n} clients at {rate} Mb/s", flush=True)
    return samples


def serve(bind, allow_ip, port, cert, key):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(certfile=cert, keyfile=key)
    allowed = ipaddress.IPv4Address(allow_ip)
    if ipaddress.IPv4Address(bind).is_unspecified or allowed.is_unspecified:
        raise ValueError("Specify a single server IPv4 address and a single source IPv4 address")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind((bind, port))
        listener.listen(1)
        listener.settimeout(300)
        print(f"Ready on {listener.getsockname()}", flush=True)
        raw, peer = listener.accept()
    with raw:
        if ipaddress.IPv4Address(peer[0]) != allowed:
            raise PermissionError("Peer address is outside the allowed source")
        raw.settimeout(60)
        raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with context.wrap_socket(raw, server_side=True) as conn:
            messages = tuple(receive(conn, size) for size in SIZES)
            conn.sendall(hashlib.sha256(b"".join(messages)).digest())
            replay(conn, messages, False)


def report(output, samples, meta):
    rows = []
    for n in CLIENTS:
        volume = (n - 1) * sum(SIZES)
        row = dict(clients=n, volume_MB=volume / 1e6, volume_bytes=volume, transmissions=2 * (n - 1))
        for rate in RATES:
            times = [s["communication_ns"] for s in samples
                     if s["clients"] == n and s["rate_Mbps"] == rate and not s["warmup"]]
            if len(times) != REPEATS:
                raise ValueError("Missing measured trials")
            label = "100Mbps" if rate == 100 else "1Gbps"
            row[f"communication_{label}_s"] = median(times) / 1e9
        rows.append(row)
    output.mkdir(parents=True, exist_ok=True)
    for file, records in (("communication_samples.csv", samples), ("table3.csv", rows)):
        with (output / file).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    meta.update(clients=CLIENTS, rates_Mbps=RATES, trials=REPEATS, warmups=1,
                bytes_per_MB=1_000_000, chunk_bytes=CHUNK, tls_connections=1,
                timing="Median of complete sequential passes, alternating physical senders per hop",
                pacing="Per hop, cumulative payload bits divided by decimal bit rate",
                excluded=["training", "aggregation", "TLS setup", "payload preparation", "warmup"])
    (output / "timing_protocol.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def client(host, server_name, port, ca, payload, output):
    messages, meta = load_payload(payload)
    context = ssl.create_default_context(cafile=str(ca))
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    with socket.create_connection((host, port), timeout=60) as raw:
        raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with context.wrap_socket(raw, server_hostname=server_name) as conn:
            meta.update(tls_version=conn.version(), cipher=conn.cipher()[0],
                        loopback=ipaddress.ip_address(conn.getpeername()[0]).is_loopback)
            preload = b"".join(messages)
            conn.sendall(preload)
            if receive(conn, 32) != hashlib.sha256(preload).digest():
                raise ValueError("Failed to preload replay messages")
            samples = replay(conn, messages, True)
    report(output, samples, meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subs = parser.add_subparsers(required=True)
    pack = subs.add_parser("prepare", help="build two binary messages from train/model.pt")
    pack.add_argument("--run", required=True, type=Path)
    pack.add_argument("--payload", required=True, type=Path)
    pack.set_defaults(func=prepare)
    server = subs.add_parser("serve", help="accept one TLS connection and exit")
    server.add_argument("--bind", required=True, help="local server IPv4 address")
    server.add_argument("--allow-ip", required=True, help="allowed client source IPv4 address")
    server.add_argument("--cert", required=True, type=Path)
    server.add_argument("--key", required=True, type=Path)
    server.set_defaults(func=serve)
    peer = subs.add_parser("client", help="run the full Table 3 schedule and save results")
    peer.add_argument("--host", required=True)
    peer.add_argument("--server-name", required=True, help="DNS name or IP in the server certificate")
    peer.add_argument("--ca", required=True, type=Path)
    peer.add_argument("--payload", required=True, type=Path)
    peer.add_argument("--output", required=True, type=Path)
    peer.set_defaults(func=client)
    for cmd in (server, peer):
        cmd.add_argument("--port", type=int, default=45443)
    params = vars(parser.parse_args())
    params.pop("func")(**params)


if __name__ == "__main__":
    main()

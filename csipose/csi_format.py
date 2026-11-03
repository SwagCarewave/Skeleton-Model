"""Parser for the raw CSI recordings (data/csi/*.bin).

The format below was reverse engineered from the recordings themselves.

File   : repeated [pc_time f64][length u16][packet]
Packet : magic 0xC5B7 u16, version u8 (3), type u8 (1=CSI, 2=status),
         rx_node u8 (1..6), entry_count u8, seq u16, then entry_count entries
Entry  : 352 bytes = 96 bytes of metadata + 256 bytes of CSI (128 int8 I/Q pairs)
         0  tx_seq u32      4  tx_time_us u64     12 rx_time_us u64
         24 tx_node u8      25 frame_kind u8      26 rssi i8     27 noise_floor i8
         96 L-LTF (64 pairs), 160+96 HT-LTF (64 pairs, 56 are used)
"""
import struct
from dataclasses import dataclass

import numpy as np

MAGIC = b"\xb7\xc5"
HEADER_SIZE = 8
ENTRY_SIZE = 352
META_SIZE = 96
NUM_NODES = 6

# Indices of the occupied HT-LTF subcarriers inside the 128 I/Q pairs.
HT_INDICES = np.r_[65:93, 100:128]
NUM_SUBCARRIERS = len(HT_INDICES)

# All directed links, tx != rx. Index with LINK_INDEX[tx - 1, rx - 1].
LINKS = [(tx, rx) for tx in range(1, NUM_NODES + 1) for rx in range(1, NUM_NODES + 1) if tx != rx]
NUM_LINKS = len(LINKS)
LINK_INDEX = np.full((NUM_NODES, NUM_NODES), -1, dtype=np.int64)
for _i, (_tx, _rx) in enumerate(LINKS):
    LINK_INDEX[_tx - 1, _rx - 1] = _i


@dataclass
class CsiFrames:
    """Decoded CSI entries, one row per received frame, sorted by arrival."""
    t: np.ndarray        # PC arrival time, seconds
    rx_time: np.ndarray  # receiver clock, seconds
    link: np.ndarray     # index into LINKS
    rssi: np.ndarray
    kind: np.ndarray     # frame_kind byte
    csi: np.ndarray      # (N, 56) complex64

    def __len__(self):
        return len(self.t)


def parse_packet(packet):
    """Return [(rx_node, entry_bytes), ...] for a CSI packet, [] for anything else."""
    if len(packet) < HEADER_SIZE or packet[:2] != MAGIC or packet[3] != 1:
        return []
    rx, count = packet[4], packet[5]
    if len(packet) != HEADER_SIZE + count * ENTRY_SIZE:
        return []
    return [(rx, packet[HEADER_SIZE + i * ENTRY_SIZE:HEADER_SIZE + (i + 1) * ENTRY_SIZE]) for i in range(count)]


def decode_entries(times, rx_nodes, entries):
    """Decode entries (bytes of ENTRY_SIZE each) into CsiFrames."""
    if not entries:
        return CsiFrames(np.zeros(0), np.zeros(0), np.zeros(0, int), np.zeros(0, np.float32),
                         np.zeros(0, np.uint8), np.zeros((0, NUM_SUBCARRIERS), np.complex64))
    raw = np.frombuffer(b"".join(entries), dtype=np.uint8).reshape(-1, ENTRY_SIZE)
    tx = raw[:, 24].astype(np.int64)
    rx = np.asarray(rx_nodes, dtype=np.int64)
    valid = (tx >= 1) & (tx <= NUM_NODES) & (rx >= 1) & (rx <= NUM_NODES) & (tx != rx)
    raw, tx, rx = raw[valid], tx[valid], rx[valid]
    times = np.asarray(times, dtype=np.float64)[valid]
    rx_time = np.frombuffer(raw[:, 12:20].tobytes(), dtype="<u8").astype(np.float64) / 1e6
    iq = raw[:, META_SIZE:].astype(np.int8).reshape(-1, 128, 2).astype(np.float32)
    csi = (iq[:, HT_INDICES, 1] + 1j * iq[:, HT_INDICES, 0]).astype(np.complex64)
    return CsiFrames(times, rx_time, LINK_INDEX[tx - 1, rx - 1], raw[:, 26].astype(np.int8).astype(np.float32),
                     raw[:, 25].copy(), csi)


def iter_file_packets(path):
    """Yield (pc_time, packet) from a raw recording."""
    with open(path, "rb") as f:
        data = f.read()
    off, n = 0, len(data)
    while off + 10 <= n:
        t, length = struct.unpack_from("<dH", data, off)
        if off + 10 + length > n:
            break
        yield t, data[off + 10:off + 10 + length]
        off += 10 + length


def load_recording(path):
    times, rx_nodes, entries = [], [], []
    for t, packet in iter_file_packets(path):
        for rx, entry in parse_packet(packet):
            times.append(t)
            rx_nodes.append(rx)
            entries.append(entry)
    return decode_entries(times, rx_nodes, entries)

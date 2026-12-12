"""Compact bit-level and framed byte serialization with explicit payload accounting."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from .params import DPLMSSParams
from .protocol import ParticipantState, PseudoShare, StageDescriptor

FORMAT_VERSION = 1


def bit_pack_elements(elements: Sequence[int], b_q: int) -> bytes:
    """Pack a sequence of b_q-bit non-negative integers tightly into bytes."""
    acc = 0
    bits = 0
    out = bytearray()
    mask = (1 << b_q) - 1
    for val in elements:
        acc = (acc << b_q) | (int(val) & mask)
        bits += b_q
        while bits >= 8:
            bits -= 8
            out.append((acc >> bits) & 0xFF)
            acc &= (1 << bits) - 1
    if bits > 0:
        out.append((acc << (8 - bits)) & 0xFF)
    return bytes(out)


def bit_unpack_elements(data: bytes, count: int, b_q: int) -> List[int]:
    """Unpack `count` b_q-bit integers from tightly bit-packed bytes."""
    expected_bytes = (count * b_q + 7) // 8
    if len(data) != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} packed bytes, got {len(data)}")
    acc = 0
    bits = 0
    idx = 0
    out: List[int] = []
    mask = (1 << b_q) - 1
    for _ in range(count):
        while bits < b_q:
            acc = (acc << 8) | data[idx]
            idx += 1
            bits += 8
        bits -= b_q
        out.append((acc >> bits) & mask)
        acc &= (1 << bits) - 1
    return out


@dataclass(frozen=True)
class MessageSizeReport:
    logical_payload_bits: int
    packed_payload_bytes: int
    serialized_bytes: int
    network_bytes: int


def serialize_stage_descriptor(desc: StageDescriptor, params: DPLMSSParams) -> Tuple[bytes, MessageSizeReport]:
    """Serialize pub_i = (i, M_{i,1}) with header (version, stage_id, rows, cols, b_q)."""
    b_q = params.b_q
    rows = len(desc.M_i1)
    cols = len(desc.M_i1[0]) if rows > 0 else 0
    flat = [val for row in desc.M_i1 for val in row]
    payload = bit_pack_elements(flat, b_q)
    header = struct.pack(">BIIIB", FORMAT_VERSION, desc.stage_id, rows, cols, b_q)
    blob = header + payload
    logical_bits = rows * cols * b_q
    report = MessageSizeReport(
        logical_payload_bits=logical_bits,
        packed_payload_bytes=len(payload),
        serialized_bytes=len(blob),
        network_bytes=len(blob),
    )
    return blob, report


def deserialize_stage_descriptor(blob: bytes) -> StageDescriptor:
    ver, stage_id, rows, cols, b_q = struct.unpack(">BIIIB", blob[:14])
    if ver != FORMAT_VERSION:
        raise ValueError(f"Unsupported version {ver}")
    flat = bit_unpack_elements(blob[14:], rows * cols, b_q)
    M_i1 = tuple(tuple(flat[r * cols : (r + 1) * cols]) for r in range(rows))
    return StageDescriptor(stage_id=stage_id, M_i1=M_i1)


def serialize_pseudo_share(ps: PseudoShare, params: DPLMSSParams) -> Tuple[bytes, MessageSizeReport]:
    """Serialize pseudo-share (participant_id, stage_id, vector)."""
    b_q = params.b_q
    L = len(ps.vector)
    payload = bit_pack_elements(ps.vector, b_q)
    header = struct.pack(">BIIIB", FORMAT_VERSION, ps.participant_id, ps.stage_id, L, b_q)
    blob = header + payload
    logical_bits = L * b_q
    report = MessageSizeReport(
        logical_payload_bits=logical_bits,
        packed_payload_bytes=len(payload),
        serialized_bytes=len(blob),
        network_bytes=len(blob),
    )
    return blob, report


def deserialize_pseudo_share(blob: bytes) -> PseudoShare:
    ver, pid, stage_id, L, b_q = struct.unpack(">BIIIB", blob[:14])
    if ver != FORMAT_VERSION:
        raise ValueError(f"Unsupported version {ver}")
    vec = tuple(bit_unpack_elements(blob[14:], L, b_q))
    return PseudoShare(participant_id=pid, stage_id=stage_id, vector=vec)


def serialize_participant_state(st: ParticipantState, params: DPLMSSParams) -> Tuple[bytes, MessageSizeReport]:
    """Serialize invariant private share (c_{j,1}, c_{j,2}, seed_j)."""
    b_q = params.b_q
    vec = list(st.c_j1) + list(st.c_j2)
    payload = bit_pack_elements(vec, b_q)
    header = struct.pack(">BIIHB", FORMAT_VERSION, st.participant_id, len(vec), len(st.seed_j), b_q)
    blob = header + st.seed_j + payload
    logical_bits = len(vec) * b_q + len(st.seed_j) * 8
    report = MessageSizeReport(
        logical_payload_bits=logical_bits,
        packed_payload_bytes=len(st.seed_j) + len(payload),
        serialized_bytes=len(blob),
        network_bytes=len(blob),
    )
    return blob, report


def deserialize_participant_state(blob: bytes, n: int) -> ParticipantState:
    ver, pid, vec_len, seed_len, b_q = struct.unpack(">BIIHB", blob[:12])
    if ver != FORMAT_VERSION:
        raise ValueError(f"Unsupported version {ver}")
    seed_j = blob[12 : 12 + seed_len]
    vec = bit_unpack_elements(blob[12 + seed_len :], vec_len, b_q)
    return ParticipantState(
        participant_id=pid,
        c_j1=tuple(vec[:n]),
        c_j2=tuple(vec[n:]),
        seed_j=seed_j,
    )

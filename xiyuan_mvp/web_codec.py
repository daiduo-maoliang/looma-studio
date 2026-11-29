"""Strict transport primitives shared by the local Web Studio endpoints."""
import base64


def encode_b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def decode_b64(value, limit: int) -> bytes:
    if not isinstance(value, str) or not 0 < len(value) <= 4 * ((limit + 2) // 3):
        raise ValueError("Invalid base64 field size")
    raw = base64.b64decode(value, validate=True)
    if not 0 < len(raw) <= limit:
        raise ValueError("Decoded field out of bounds")
    return raw

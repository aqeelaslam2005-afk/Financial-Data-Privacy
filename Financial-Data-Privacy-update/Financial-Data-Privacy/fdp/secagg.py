"""Pairwise-masked secure aggregation over the ring of integers modulo 2^64.

Each round every bank publishes an ephemeral X25519 key signed with its long-term Ed25519 key.
Each pair derives a ChaCha20 mask that cancels in the sum. All banks must take part in a round:
there is no dropout recovery, so a missing bank aborts the round (documented limitation)."""
import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

SCALE = 2.0 ** 32


def encode(v):
    return np.round(np.asarray(v) * SCALE).astype(np.int64).view(np.uint64)


def decode(u):
    return u.view(np.int64).astype(np.float64) / SCALE


class Participant:
    def __init__(self, name):
        self.name, self._sign = name, Ed25519PrivateKey.generate()
        self.identity = self._sign.public_key()

    def advertise(self, rnd):
        self._eph = X25519PrivateKey.generate()
        pub = self._eph.public_key().public_bytes_raw()
        return {"from": self.name, "round": rnd, "pub": pub, "sig": self._sign.sign(pub + str(rnd).encode())}

    def mask(self, vector, rnd, adverts, identities):
        out = encode(vector).copy()
        for name, a in adverts.items():
            identities[name].verify(a["sig"], a["pub"] + str(rnd).encode())   # raises if tampered with
            if a["round"] != rnd:
                raise ValueError("stale key advertisement")
            if name == self.name:
                continue
            shared = self._eph.exchange(X25519PublicKey.from_public_bytes(a["pub"]))
            key = HKDF(hashes.SHA256(), 32, None, b"fdp-secagg-%d" % rnd).derive(shared)
            stream = Cipher(algorithms.ChaCha20(key, b"\0" * 16), None).encryptor().update(b"\0" * (8 * len(out)))
            m = np.frombuffer(stream, dtype=np.uint64)
            out = out + m if self.name < name else out - m
        return out


def aggregate(masked, expected):
    if set(masked) != set(expected):
        raise RuntimeError(f"round aborted, missing {sorted(set(expected) - set(masked))}")
    total = np.zeros_like(next(iter(masked.values())))
    for v in masked.values():
        total = total + v
    return decode(total)

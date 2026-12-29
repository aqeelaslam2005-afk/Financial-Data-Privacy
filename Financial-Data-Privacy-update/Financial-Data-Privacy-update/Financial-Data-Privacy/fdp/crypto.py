"""Bank-held keys, keyed pseudonyms and authenticated encryption."""
import hashlib
import hmac
import os
import pathlib
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from .config import ROOT

VAULT = ROOT / "secrets"          # git-ignored; stands in for each bank's HSM or key vault


class KeyVault:
    def __init__(self, bank, root=VAULT):
        self.bank, self.dir = bank, pathlib.Path(root) / bank
        self.dir.mkdir(parents=True, exist_ok=True)
        self._cache = {}

    def key(self, name):
        if name not in self._cache:
            self._cache[name] = self._load(name)
        return self._cache[name]

    def _load(self, name):
        p = self.dir / f"{name}.key"
        if not p.exists():
            p.write_bytes(os.urandom(32))
            try:
                p.chmod(0o600)
            except OSError:
                pass
        return p.read_bytes()

    def pseudonym(self, identifier):
        return hmac.new(self.key("hmac"), str(identifier).encode(), hashlib.sha256).hexdigest()

    def encrypt(self, data, aad=b""):
        nonce = os.urandom(12)
        return nonce + AESGCM(self.key("aes")).encrypt(nonce, data, aad)

    def decrypt(self, blob, aad=b""):
        return AESGCM(self.key("aes")).decrypt(blob[:12], blob[12:], aad)

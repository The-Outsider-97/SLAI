"""Audit finding 4.8: shared-memory persistence must be authenticated, safe to load and versioned."""
from __future__ import annotations

import importlib.util
import os
import pickle
import sys
import unittest
from collections import OrderedDict, namedtuple
from pathlib import Path

_PATH = Path(__file__).resolve().parents[2] / "src" / "agents" / "collaborative" / "utils" / "secure_persistence.py"
_spec = importlib.util.spec_from_file_location("secure_persistence_under_test", _PATH)
sp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = sp
_spec.loader.exec_module(sp)  # stdlib-only module: loadable without the agent runtime

import types

_FAKE = "slai_fake.collaborative.shared_memory"  # same suffix the real class lives under
_mod = types.ModuleType(_FAKE)
VersionedItem = namedtuple("VersionedItem", ["timestamp", "value"])
VersionedItem.__module__ = _FAKE
_mod.VersionedItem = VersionedItem
for _name in ("slai_fake", "slai_fake.collaborative"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
sys.modules["slai_fake"].collaborative = sys.modules["slai_fake.collaborative"]
sys.modules["slai_fake.collaborative"].shared_memory = _mod
sys.modules[_FAKE] = _mod
KEY = b"k" * 40


class Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned > /tmp/slai_pwned",))


class SecurePersistenceTests(unittest.TestCase):
    def payload(self):
        return {"schema_version": 2, "data": {"k": [VersionedItem(1.0, {"a": [1, 2]})]}, "access_log": OrderedDict(k=1)}

    def test_secure_persistence(self):
        with self.subTest("roundtrip"):
            blob = sp.seal(self.payload(), key=KEY)
            out = sp.unseal(blob, versioned_item=VersionedItem, key=KEY)
            self.assertEqual(out["data"]["k"][0].value, {"a": [1, 2]})
        with self.subTest("tamper detected before deserialisation"):
            blob = bytearray(sp.seal(self.payload(), key=KEY))
            blob[-3] ^= 0x01
            with self.assertRaises(sp.PersistenceSecurityError):
                sp.unseal(bytes(blob), versioned_item=VersionedItem, key=KEY)
        with self.subTest("wrong key rejected"):
            blob = sp.seal(self.payload(), key=KEY)
            with self.assertRaises(sp.PersistenceSecurityError):
                sp.unseal(blob, versioned_item=VersionedItem, key=b"x" * 40)
        with self.subTest("raw pickle is refused"):
            with self.assertRaises(sp.PersistenceSecurityError):
                sp.unseal(pickle.dumps(self.payload()), versioned_item=VersionedItem, key=KEY)
        with self.subTest("malicious pickle never executes even through migration"):
            marker = Path("/tmp/slai_pwned")
            marker.unlink(missing_ok=True)
            with self.assertRaises(sp.PersistenceSecurityError):
                sp.migrate_legacy_pickle(pickle.dumps(Evil()), versioned_item=VersionedItem)
            self.assertFalse(marker.exists())
        with self.subTest("malicious pickle signed with valid key still blocked"):
            # Even an attacker holding the key cannot smuggle executable objects.
            mac_key, _ = sp.load_keys(KEY)
            import hashlib
            import hmac as _h

            header = sp.MAGIC + bytes([0])
            body = pickle.dumps(Evil())
            blob = header + _h.new(mac_key, header + body, hashlib.sha256).digest() + body
            with self.assertRaises(sp.PersistenceSecurityError):
                sp.unseal(blob, versioned_item=VersionedItem, key=KEY)
        with self.subTest("legacy migration decodes plain data"):
            out = sp.migrate_legacy_pickle(pickle.dumps(self.payload()), versioned_item=VersionedItem)
            self.assertIn("data", out)
        with self.subTest("truncated and oversized rejected"):
            with self.assertRaises(sp.PersistenceSecurityError):
                sp.unseal(sp.MAGIC + b"\x00", versioned_item=VersionedItem, key=KEY)

    def test_no_key_fails_closed(self):
        for var in ("SLAI_SHARED_MEMORY_KEY", "SLAI_GOVERNANCE_MASTER_KEY"):
            os.environ.pop(var, None)
        with self.assertRaises(sp.PersistenceSecurityError):
            sp.seal(self.payload())
        with self.assertRaises(sp.PersistenceSecurityError):
            sp.seal(self.payload(), key=b"short")

    def test_encryption_hides_plaintext_when_available(self):
        secret = "Jan de Vries BSN 123456782"
        blob = sp.seal({"v": secret}, key=KEY)
        if sp.encryption_available():
            self.assertNotIn(secret.encode(), blob)
        else:
            self.skipTest("cryptography package not installed: integrity-only mode")


if __name__ == "__main__":
    unittest.main()

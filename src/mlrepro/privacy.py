"""Privacy-aware tracking: secret redaction, metadata protection, and artifact encryption."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

SECRET_KEY_PATTERN = re.compile(
    r"(api[_-]?key|secret|token|password|passwd|pwd|private[_-]?key|"
    r"access[_-]?key|auth|bearer|credential|dsn|connection[_-]?string)",
    re.IGNORECASE,
)

SECRET_VALUE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"sk-[A-Za-z0-9]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
    re.compile(r"-----BEGIN [A-Z ]+ PRIVATE KEY-----"),
)

REDACTED = "***REDACTED***"


@dataclass
class PrivacyConfig:
    """Controls redaction, sensitive path protection, telemetry, and encryption."""

    redact_secrets: bool = True
    redact_hostname: bool = False
    hash_sensitive_paths: bool = False
    sensitive_dataset_fields: Tuple[str, ...] = ("email", "phone", "ssn", "password", "ip_address")
    telemetry_enabled: bool = False
    encrypt_artifacts: bool = False
    encryption_passphrase: Optional[str] = None


def detect_secrets_in_text(text: str) -> List[str]:
    """Identify potential secret pattern names found in text."""
    findings: List[str] = []
    for pat in SECRET_VALUE_PATTERNS:
        if pat.search(text):
            findings.append(pat.pattern)
    return findings


def redact_value(value: Any, key_hint: str = "") -> Any:
    """Redact secret strings or sensitive dictionary entries recursively."""
    if key_hint and SECRET_KEY_PATTERN.search(key_hint):
        return REDACTED

    if isinstance(value, str):
        redacted = value
        for pat in SECRET_VALUE_PATTERNS:
            redacted = pat.sub(REDACTED, redacted)
        return redacted

    if isinstance(value, dict):
        return {str(k): redact_value(v, key_hint=str(k)) for k, v in value.items()}

    if isinstance(value, list):
        return [redact_value(v) for v in value]

    if isinstance(value, tuple):
        return [redact_value(v) for v in value]

    return value


def sanitize_record_dict(
    data: Dict[str, Any],
    config: Optional[PrivacyConfig] = None,
) -> Dict[str, Any]:
    """Apply privacy policy to a serialized experiment manifest dictionary."""
    cfg = config or PrivacyConfig()
    out = dict(data)
    if cfg.redact_secrets:
        out = redact_value(out)

    env = out.get("environment")
    if isinstance(env, dict):
        if cfg.redact_hostname and env.get("hostname"):
            env["hostname"] = hashlib.sha256(str(env["hostname"]).encode("utf-8")).hexdigest()[:12]
        if cfg.hash_sensitive_paths and env.get("working_directory"):
            env["working_directory"] = "hashed:" + hashlib.sha256(
                str(env["working_directory"]).encode("utf-8")
            ).hexdigest()[:16]

    if cfg.hash_sensitive_paths:
        for ds in out.get("datasets") or []:
            if isinstance(ds, dict) and ds.get("source"):
                ds["source"] = "hashed:" + hashlib.sha256(
                    str(ds["source"]).encode("utf-8")
                ).hexdigest()[:16]

    return out


def _derive_keys(passphrase: str, salt: bytes) -> Tuple[bytes, bytes]:
    dk = hashlib.pbkdf2_hmac("sha256", passphrase.encode("utf-8"), salt, 100_000, dklen=64)
    return dk[:32], dk[32:]


def _keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
    blocks: List[bytes] = []
    counter = 0
    produced = 0
    while produced < length:
        block = hashlib.sha256(enc_key + nonce + counter.to_bytes(8, "big")).digest()
        blocks.append(block)
        produced += len(block)
        counter += 1
    return b"".join(blocks)[:length]


def encrypt_bytes(plaintext: bytes, passphrase: str) -> bytes:
    """Encrypt bytes using PBKDF2-HMAC-SHA256 + CTR keystream + HMAC-SHA256 tag."""
    salt = os.urandom(16)
    nonce = os.urandom(16)
    enc_key, mac_key = _derive_keys(passphrase, salt)
    stream = _keystream(enc_key, nonce, len(plaintext))
    ciphertext = bytes(a ^ b for a, b in zip(plaintext, stream))
    tag = hmac.new(mac_key, salt + nonce + ciphertext, hashlib.sha256).digest()
    payload = b"MLREPRO1" + salt + nonce + tag + ciphertext
    return base64.b64encode(payload)


def decrypt_bytes(token: bytes, passphrase: str) -> bytes:
    """Decrypt and authenticate bytes produced by :func:`encrypt_bytes`."""
    raw = base64.b64decode(token)
    if len(raw) < 8 + 16 + 16 + 32 or not raw.startswith(b"MLREPRO1"):
        raise ValueError("Invalid encrypted MLRepro payload header")
    salt = raw[8:24]
    nonce = raw[24:40]
    tag = raw[40:72]
    ciphertext = raw[72:]
    enc_key, mac_key = _derive_keys(passphrase, salt)
    expected_tag = hmac.new(mac_key, salt + nonce + ciphertext, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected_tag):
        raise ValueError("Encrypted payload authentication failed (wrong passphrase or tampered data)")
    stream = _keystream(enc_key, nonce, len(ciphertext))
    return bytes(a ^ b for a, b in zip(ciphertext, stream))


def encrypt_file(
    source_path: Path | str,
    passphrase: str,
    dest_path: Optional[Path | str] = None,
) -> Path:
    """Encrypt a file to ``<source>.enc`` (or ``dest_path``)."""
    src = Path(source_path)
    dst = Path(dest_path) if dest_path else Path(f"{src}.enc")
    dst.write_bytes(encrypt_bytes(src.read_bytes(), passphrase))
    return dst


def decrypt_file(
    encrypted_path: Path | str,
    passphrase: str,
    dest_path: Optional[Path | str] = None,
) -> Path:
    """Decrypt a ``.enc`` file created by :func:`encrypt_file`."""
    src = Path(encrypted_path)
    if dest_path:
        dst = Path(dest_path)
    elif src.suffix == ".enc":
        dst = src.with_suffix("")
    else:
        dst = Path(f"{src}.dec")
    dst.write_bytes(decrypt_bytes(src.read_bytes(), passphrase))
    return dst


def scan_sensitive_columns(columns: Iterable[str], config: Optional[PrivacyConfig] = None) -> List[str]:
    """Flag dataset column names matching sensitive PII indicators."""
    cfg = config or PrivacyConfig()
    tokens = tuple(t.lower() for t in cfg.sensitive_dataset_fields)
    return [c for c in columns if any(tok in str(c).lower() for tok in tokens)]

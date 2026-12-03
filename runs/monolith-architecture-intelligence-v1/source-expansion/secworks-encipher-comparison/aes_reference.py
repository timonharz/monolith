"""Generate AES round keys and independently check standard ciphertexts with OpenSSL."""
import hashlib
import random
import subprocess
from pathlib import Path


def mul(a, b):
    p = 0
    for _ in range(8):
        if b & 1:
            p ^= a
        a = ((a << 1) ^ (0x11b if a & 128 else 0)) & 255
        b >>= 1
    return p


def sbox_byte(b):
    # Inversion in GF(2^8), followed by the AES affine transformation.
    a, e, inverse = b, 254, 1
    while e:
        if e & 1:
            inverse = mul(inverse, a)
        a, e = mul(a, a), e >> 1
    y = inverse ^ 0x63
    for shift in range(1, 5):
        y ^= ((inverse << shift) | (inverse >> (8-shift))) & 255
    return y


SBOX = tuple(sbox_byte(i) for i in range(256))


def xor(a, b):
    return bytes(x ^ y for x, y in zip(a, b, strict=True))


def schedule(key):
    words = [key[i:i+4] for i in range(0, 16, 4)]
    rcon = 1
    for i in range(4, 44):
        last = words[-1]
        if i % 4 == 0:
            last = bytes(SBOX[x] for x in last[1:] + last[:1])
            last = xor(last, bytes([rcon, 0, 0, 0]))
            rcon = mul(rcon, 2)
        words.append(xor(words[-4], last))
    return [b"".join(words[i:i+4]) for i in range(0, 44, 4)]


def encrypt(block, keys):
    data = xor(block, keys[0])
    for i in range(1, 11):
        perm = bytes(SBOX[data[4*((c+r)%4)+r]] for c in range(4) for r in range(4))
        if i != 10:
            out = bytearray()
            for c in range(4):
                col = perm[4*c:4*c+4]
                for r in range(4):
                    out.append(mul(2, col[r]) ^ mul(3, col[(r+1)%4]) ^ col[(r+2)%4] ^ col[(r+3)%4])
            perm = bytes(out)
        data = xor(perm, keys[i])
    return data


def stimulus(path):
    rng = random.Random(2026120204)
    patterned_keys = [bytes(range(16)), bytes(16), bytes([255])*16, bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")]
    blocks, evidence = [], []
    for index in range(16):
        key = patterned_keys[index] if index < len(patterned_keys) else rng.randbytes(16)
        plain = [bytes.fromhex("00112233445566778899aabbccddeeff"), bytes(16), bytes([255])*16,
                 bytes.fromhex("6bc1bee22e409f96e93d7e117393172a")] + [rng.randbytes(16) for _ in range(4)]
        keys = schedule(key)
        ciphertext = [encrypt(b, keys) for b in plain]
        via_library = subprocess.check_output(["openssl", "enc", "-aes-128-ecb", "-K", key.hex(), "-nopad", "-nosalt"],
                                              input=b"".join(plain), timeout=10)
        if b"".join(ciphertext) != via_library:
            raise ValueError("Independent OpenSSL ciphertext mismatch")
        for b, cipher in zip(plain, ciphertext, strict=True):
            blocks.append((b, cipher, keys))
        evidence.append({"key": key.hex(), "blocks": len(plain), "ciphertext_sha256": hashlib.sha256(via_library).hexdigest()})
    if blocks[0][1].hex() != "69c4e0d86a7b0430d8cdb78070b4c55a":
        raise ValueError("Published AES-128 example mismatches")
    for _ in range(32):
        keys = [rng.randbytes(16) for _ in range(11)]
        b = rng.randbytes(16)
        blocks.append((b, encrypt(b, keys), keys))
    path.write_text("".join((b+c+b"".join(ks)).hex()+"\n" for b, c, ks in blocks))
    return {"standard_blocks": 128, "arbitrary_round_key_blocks": 32, "seed": 2026120204, "openssl_crosschecks": evidence,
            "openssl_version": subprocess.check_output(["openssl", "version"], text=True).strip()}

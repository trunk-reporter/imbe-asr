"""Read sdrtrunk JSON .mbe call sequences (P25 Phase 1 IMBE only).

The hex payload is a transmitted 144-bit frame, not eight decoded parameters.
The mapping and channel-code conventions can be cross-checked against OP25:
https://github.com/TrunkRecorder/trunk-recorder/blob/master/lib/op25_repeater/lib/op25_imbe_frame.h
No vocoder synthesis, model, Java runtime or native extension is needed here.
"""
import json
from functools import lru_cache
from itertools import combinations
from pathlib import Path

# Deinterleaved bit position -> transmitted frame bit (MSB first, no LDU status bits).
_IMBE_BITS = (
    0, 7, 12, 19, 24, 31, 36, 43, 48, 55, 60, 67,
    72, 79, 84, 91, 96, 103, 108, 115, 120, 127, 132, 139,
    1, 6, 13, 18, 25, 30, 37, 42, 49, 54, 61, 66,
    73, 78, 85, 90, 97, 102, 109, 114, 121, 126, 133, 138,
    2, 9, 14, 21, 26, 33, 38, 45, 50, 57, 62, 69,
    74, 81, 86, 93, 98, 105, 110, 117, 122, 129, 134, 141,
    3, 8, 15, 20, 27, 32, 39, 44, 51, 56, 63, 68,
    75, 80, 87, 92, 99, 104, 111, 116, 123, 128, 135, 140,
    4, 11, 16, 23, 28, 35, 40, 47, 52, 59, 64, 71,
    76, 83, 88, 95, 100, 107, 112, 119, 124, 131, 136, 143,
    5, 10, 17, 22, 29, 34, 41, 46, 53, 58, 65, 70,
    77, 82, 89, 94, 101, 106, 113, 118, 125, 130, 137, 142,
)
_HAMMING_PARITY = (3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15)
MAX_MBE_BYTES = 32 * 1024 * 1024


def _golay_syndrome(word):
    while word.bit_length() > 11:
        word ^= 0xC75 << (word.bit_length() - 12)
    return word


@lru_cache(maxsize=1)
def _golay_corrections():
    # The perfect binary Golay code has one <=3-bit error per syndrome.
    result = {0: 0}
    for weight in (1, 2, 3):
        for bits in combinations(range(23), weight):
            error = sum(1 << bit for bit in bits)
            result[_golay_syndrome(error)] = error
    return result


def _hamming_parity(data):
    parity = 0
    for bit, column in enumerate(_HAMMING_PARITY):
        if data & (1 << bit):
            parity ^= column
    return parity


def _hamming_decode(word):
    data = word >> 4
    syndrome = (word & 15) ^ _hamming_parity(data)
    # Parity-only errors don't change the parameters or OP25's error metric.
    if syndrome in _HAMMING_PARITY:
        return data ^ (1 << _HAMMING_PARITY.index(syndrome)), 1
    return data, 0


def decode_imbe144(raw):
    """Return (eight IMBE parameters, OP25-compatible correction count).

    Golay corrects up to three errors per protected block; Hamming corrects
    one. Beyond these limits miscorrection is possible, as with the existing
    radio decoder. The count is not a guarantee of an error-free frame.
    """
    if len(raw) != 18:
        raise ValueError("IMBE frame must contain exactly 18 bytes")
    bits = [(raw[index // 8] >> (7 - index % 8)) & 1
            for index in _IMBE_BITS]
    position = 0
    seed = 0

    def take(width):
        nonlocal position
        value = 0
        for bit in bits[position:position + width]:
            value = (value << 1) | bit
        position += width
        return value

    def mask(width):
        nonlocal seed
        value = 0
        for _ in range(width):
            seed = (173 * seed + 13849) & 65535
            value = (value << 1) | (seed >> 15)
        return value

    parameters = []
    errors = 0
    for block in range(4):
        word = take(23)
        if block:
            word ^= mask(23)
        correction = _golay_corrections()[_golay_syndrome(word)]
        data = (word ^ correction) >> 11
        errors += bin(correction).count("1")
        parameters.append(data)
        if block == 0:
            seed = data << 4
    for _ in range(3):
        data, count = _hamming_decode(take(15) ^ mask(15))
        parameters.append(data)
        errors += count
    # libimbe reserves bit zero of u7 for its internal BOT flag.
    parameters.append(take(7) << 1)
    return parameters, errors


def read_mbe(path, max_errors=10):
    """Return (ordered decoded parameter rows, talkgroup ID).

    Accepts version 2 sdrtrunk JSON. Rejects unsupported protocols/codecs,
    encrypted calls (including per-frame encryption metadata), and malformed
    frames instead of treating AMBE or encrypted data as IMBE.
    Timestamps are not used to fill gaps, matching the existing DVCF reader.
    """
    with Path(path).open("rb") as stream:
        content = stream.read(MAX_MBE_BYTES + 1)
    if len(content) > MAX_MBE_BYTES:
        raise ValueError("MBE file exceeds the 32 MiB input limit")
    call = json.loads(content)
    if not isinstance(call, dict) or type(call.get("version")) is not int or call["version"] != 2:
        raise ValueError("Expected a version 2 sdrtrunk MBE call object")
    if call.get("protocol") not in ("APCO25", "APCO25-PHASE1"):
        raise ValueError("Only P25 Phase 1 IMBE MBE files are supported; AMBE is not supported")
    if call.get("codec") not in (None, "IMBE"):
        raise ValueError("Unsupported MBE codec (expected IMBE)")
    if type(call.get("encrypted", False)) is not bool or call.get("encrypted", False):
        raise ValueError("Encrypted MBE calls are not supported")
    frames = call.get("frames")
    if not isinstance(frames, list):
        raise ValueError("MBE frames must be an array")
    # Validate all entries before decoding; never return a silently truncated call.
    raw_frames = []
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise ValueError("Invalid MBE frame %d" % index)
        if any(key.startswith("encryption_") and value is not None
               for key, value in frame.items()):
            raise ValueError("Encrypted frame metadata in MBE frame %d" % index)
        encoded = frame.get("hex")
        if not isinstance(encoded, str) or len(encoded) != 36:
            raise ValueError("MBE frame %d must contain 36 hex characters" % index)
        try:
            raw = bytes.fromhex(encoded)
        except ValueError as exc:
            raise ValueError("Invalid hex in MBE frame %d" % index) from exc
        if len(raw) != 18:
            raise ValueError("MBE frame %d must contain exactly 18 bytes" % index)
        raw_frames.append(raw)
    tgid = 0
    if call.get("call_type") == "GROUP" and call.get("to") is not None:
        try:
            tgid = int(call["to"])
        except (ValueError, TypeError) as exc:
            raise ValueError("Invalid MBE talkgroup ID") from exc
        if not 0 <= tgid <= 0xFFFFFFFF:
            raise ValueError("Invalid MBE talkgroup ID")
    result = []
    for raw in raw_frames:
        parameters, errors = decode_imbe144(raw)
        if max_errors >= 0 and errors > max_errors:
            continue
        if len(set(parameters)) == 1:
            continue
        result.append(parameters)
    return result, tgid

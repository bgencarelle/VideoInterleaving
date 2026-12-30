"""Small standard-library-only protocol shared by the preview endpoints."""
import itertools
import os
import struct


MAGIC = b'VIIP'
HEADER = struct.Struct('!4sQIQB')
STAGE_CODES = {'source': 1, 'resized': 2, 'sent': 3}

# macOS limits a UDP datagram to net.inet.udp.maxdgram, 9216 bytes by default,
# and rejects a larger one with EMSGSIZE ("Message too long", errno 40); Linux
# allows far more, which hid this. A picture that is larger goes in pieces.
MAX_DATAGRAM_BYTES = 8*1024
PIECE_MAGIC = b'VIPP'
PIECE = struct.Struct('!4sIHH')          # which message, which piece, of how many
_messages = itertools.count(int.from_bytes(os.urandom(4), 'big'))


def split_message(message):
    """The datagrams that carry one message; ``Joiner`` puts them together."""
    if len(message) <= MAX_DATAGRAM_BYTES:
        return [message]
    size = MAX_DATAGRAM_BYTES-PIECE.size
    number = next(_messages) & 0xffffffff
    pieces = [message[at:at+size] for at in range(0, len(message), size)]
    return [PIECE.pack(PIECE_MAGIC, number, index, len(pieces))+piece
            for index, piece in enumerate(pieces)]


class Joiner:
    """Whole messages from datagrams; one with a lost piece is dropped."""

    def __init__(self, open_messages=8):
        self._open = {}
        self._most = open_messages

    def feed(self, datagram):
        """The message this datagram completes, or None."""
        if not datagram.startswith(PIECE_MAGIC) or len(datagram) < PIECE.size:
            return datagram
        _magic, number, index, count = PIECE.unpack_from(datagram)
        pieces = self._open.setdefault(number, {})
        pieces[index] = datagram[PIECE.size:]
        if len(pieces) >= count:
            del self._open[number]
            return b''.join(pieces[key] for key in sorted(pieces))
        while len(self._open) > self._most:
            del self._open[next(iter(self._open))]
        return None


CODE_STAGES = {code: stage for stage, code in STAGE_CODES.items()}


def pack_preview_datagram(counter, aspect, handoff_ns, stage, jpeg):
    try:
        stage_code = STAGE_CODES[str(stage)]
    except KeyError as exc:
        raise ValueError(f'unknown image preview stage: {stage}') from exc
    return (HEADER.pack(MAGIC, int(counter) & 0xffffffffffffffff,
                        int(aspect) & 0xffffffff, int(handoff_ns),
                        stage_code) +
            bytes(jpeg))


def parse_preview_datagram(data):
    """Return counter, aspect, handoff time, stage, and image bytes."""
    data = bytes(data)
    if len(data) <= HEADER.size:
        return None
    magic, counter, aspect, handoff_ns, stage_code = HEADER.unpack_from(data)
    if magic != MAGIC:
        return None
    stage = CODE_STAGES.get(stage_code)
    if stage is None:
        return None
    return counter, aspect, handoff_ns, stage, data[HEADER.size:]

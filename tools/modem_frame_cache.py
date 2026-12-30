"""One-picture preparation cache for the live sender's capture mailbox."""


class PreparedFrameCache:
    """Reuse only an explicitly identified capture and unchanged live settings.

    Retain the source object as well as its generation: object identity alone
    cannot identify sources that reuse an array, and an id can be recycled.
    No token means the caller has no stable capture identity, so do not reuse.
    """

    def __init__(self):
        self.frame = None
        self.key = None
        self.result = None

    def prepare(self, frame, token, settings, compute):
        key = (token, settings)
        if token is None or self.frame is not frame or self.key != key:
            self.result = compute()
            self.frame, self.key = frame, key
        return self.result


def preparation_settings(brightness, gamma, rotation=0, mirror=False,
                         preview=False):
    """What the prepared picture depends on besides the frame."""
    return (brightness, gamma, rotation, mirror, preview)

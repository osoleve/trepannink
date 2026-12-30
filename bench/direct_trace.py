"""Optional Linux direct writer for the four-client benchmark's binary stream."""
import mmap
import os

from trepannink.engine import ROW_BYTES


class DirectTrace:
    """Write one payload or token at a time, retaining less than one disk block.

    The trace format and digest cover exactly the supplied bytes. The last
    write is zero-padded for direct I/O and truncated before acknowledgement.
    This requires a filesystem supporting O_DIRECT with 4 KiB alignment.
    """
    BLOCK = 4096

    def __init__(self, path):
        if not hasattr(os, "O_DIRECT"):
            raise OSError("direct trace writes require O_DIRECT")
        self.buf = mmap.mmap(-1, ROW_BYTES + self.BLOCK)
        try:
            self.fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_DIRECT, 0o600)
        except BaseException:
            self.buf.close()
            raise
        self.pending = self.length = 0
        self.failed = False

    def _emit(self, size):
        self.failed = True
        with memoryview(self.buf)[:size] as view:
            if os.write(self.fd, view) != size:
                raise OSError("short direct trace write")
        self.failed = False

    def write(self, data):
        if self.fd is None or self.failed or len(data) > ROW_BYTES:
            raise ValueError("invalid direct trace write")
        end = self.pending + len(data)
        self.buf[self.pending:end] = data
        complete = end - end % self.BLOCK
        if complete:
            self._emit(complete)
            self.buf[:end-complete] = self.buf[complete:end]
        self.pending = end-complete
        self.length += len(data)
        return len(data)

    def close(self):
        if self.fd is None:
            return
        try:
            if self.pending and not self.failed:
                self.buf[self.pending:self.BLOCK] = bytes(self.BLOCK-self.pending)
                self._emit(self.BLOCK)
                os.ftruncate(self.fd, self.length)
        finally:
            fd, self.fd = self.fd, None
            self.buf.close()
            os.close(fd)

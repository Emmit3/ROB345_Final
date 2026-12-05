import cv2
import numpy as np
import urllib.request


class MJPEGStream:
    """Connects to the camera's raw multipart/x-mixed-replace MJPEG stream and
    reads one JPEG frame at a time. cv2.VideoCapture() can't reliably parse
    this stream type even though a browser plays it fine, so this reads the
    HTTP bytes directly and extracts each frame using the part's actual
    Content-Length header (not by scanning for JPEG start/end byte markers,
    which is flaky -- that byte pattern can also occur inside a frame's own
    compressed data)."""

    def __init__(self, source, timeout=5):
        self._resp = urllib.request.urlopen(source, timeout=timeout)
        self._buf = b''

        content_type = self._resp.headers.get('Content-Type', '')
        boundary = None
        if 'boundary=' in content_type:
            boundary = content_type.split('boundary=')[-1].strip().strip('"')
            boundary = boundary.lstrip('-')
        self._boundary = (boundary or 'frame').encode()

    def read(self):
        while True:
            # Try to satisfy this read from whatever is already buffered
            # before pulling more off the socket -- a previous chunk can
            # easily contain more than one frame already.
            b_idx = self._buf.find(self._boundary)
            if b_idx != -1:
                header_end = self._buf.find(b'\r\n\r\n', b_idx)
                if header_end != -1:
                    header_block = self._buf[b_idx:header_end].decode('ascii', errors='ignore')
                    length = None
                    for line in header_block.split('\r\n'):
                        if line.lower().startswith('content-length:'):
                            length = int(line.split(':', 1)[1].strip())
                            break

                    if length is None:
                        self._buf = self._buf[header_end + 4:]
                        continue

                    jpg_start = header_end + 4
                    jpg_end = jpg_start + length
                    if len(self._buf) >= jpg_end:
                        jpg = self._buf[jpg_start:jpg_end]
                        self._buf = self._buf[jpg_end:]
                        frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                        return frame is not None, frame

            if len(self._buf) > 5_000_000:  # safety valve against a stuck/corrupt stream
                return False, None

            chunk = self._resp.read(4096)
            if not chunk:
                return False, None  # connection closed
            self._buf += chunk

    def release(self):
        self._resp.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preview the MJPEG camera. Press q to close.")
    parser.add_argument("stream_url")
    cap = MJPEGStream(parser.parse_args().stream_url)
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                raise RuntimeError("Camera stream stopped")
            cv2.imshow("frame", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        for _ in range(5):
            cv2.waitKey(1)

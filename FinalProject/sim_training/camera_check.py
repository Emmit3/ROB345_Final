"""Preview the flight camera or verify a feed without starting the flight stack."""

import argparse
from time import perf_counter

import cv2


def open_source(camera=0, stream_url=None, file=None, backend="auto"):
    if stream_url:
        from MPEGstream import MJPEGStream

        return MJPEGStream(stream_url)
    backends = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}
    capture = cv2.VideoCapture(file if file else camera, backends[backend])
    if not capture.isOpened():
        capture.release()
        raise OSError("Could not open the selected camera or file")
    if file is None:
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check the flight camera. Press Q or Esc to close the preview.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0, help="local camera index (default 0)")
    source.add_argument("--stream-url", help="raw multipart MJPEG receiver URL")
    source.add_argument("--file", help="recorded clip for an offline check")
    parser.add_argument("--backend", choices=("auto", "dshow", "msmf"), default="auto",
                        help="local camera backend (default auto)")
    parser.add_argument("--frames", type=int, help="stop after this many decoded frames")
    parser.add_argument("--headless", action="store_true", help="count frames without opening a window")
    args = parser.parse_args(argv)
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    if args.headless and args.frames is None:
        parser.error("--headless requires --frames")
    if args.backend != "auto" and (args.file or args.stream_url):
        parser.error("--backend is for local cameras")

    capture = None
    window = "ROB345 camera check | Q or Esc to quit"
    count, started = 0, perf_counter()
    dimensions = ""
    try:
        capture = open_source(args.camera, args.stream_url, args.file, args.backend)

        while args.frames is None or count < args.frames:
            ok, frame = capture.read()
            if not ok:
                if args.file and count and args.frames is None:
                    break
                raise OSError(f"Source stopped after {count} frames")
            count += 1
            if count == 1:
                height, width = frame.shape[:2]
                dimensions = f"{width}x{height}"
                print(f"First frame {dimensions}", flush=True)
            if not args.headless:
                cv2.imshow(window, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except (OSError, cv2.error) as exc:
        raise SystemExit(f"Camera check failed. {exc}") from exc
    finally:
        if capture is not None:
            capture.release()
        if not args.headless and count:
            cv2.destroyAllWindows()

    elapsed = perf_counter() - started
    print(f"Decoded {count} frames at {dimensions} in {elapsed:.2f} s")


if __name__ == "__main__":
    main()

"""Linux screen capture: a GStreamer pipeline writes BGR frames to a pipe.

A Wayland session shares one monitor through the xdg-desktop-portal ScreenCast
interface and PipeWire. The desktop asks for consent in a dialog; a restore
token skips the dialog on later runs. An X11 session reads the X server
directly. Like Windows Graphics Capture, a compositor delivers frames only
when the screen changes.
"""

import fcntl
import itertools
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time

import numpy as np

from lumine2_client.env import linux_x11

CAPTURE_FPS = 60  # upper bound; the model samples at 5 Hz and wants the newest frame
X11_CAPTURE_FPS = 30  # the X server is polled, which costs more than compositor frames
DEFAULT_SIZE = (1920, 1080)
FIRST_FRAME_SECONDS = 10
STOP_SECONDS = 2  # for the pipeline to exit, and again for the reader to finish
CONSENT_TIMEOUT_SECONDS = 120
SETUP_HELP = ("Check that GStreamer (gst-launch-1.0, base and good plugins) and its PipeWire "
              "plugin are installed; see client/docs/INSTALL.md (Linux).")

_PORTAL_NAME = "org.freedesktop.portal.Desktop"
_PORTAL_PATH = "/org/freedesktop/portal/desktop"
_SCREENCAST = "org.freedesktop.portal.ScreenCast"
_SOURCE_MONITOR = 1
_CURSOR_EMBEDDED = 2
_PERSIST_UNTIL_REVOKED = 2


def start_capture(monitor_index, *, store_frame, capture_failed, capture_closed, stop_event):
    """Start capturing; return a control whose stop() ends the pipeline."""
    launcher = shutil.which("gst-launch-1.0")
    if launcher is None:
        raise RuntimeError(f"gst-launch-1.0 was not found. {SETUP_HELP}")
    connection = None
    inherited = ()
    if os.environ.get("WAYLAND_DISPLAY") or os.environ.get("XDG_SESSION_TYPE") == "wayland":
        if monitor_index != 1:
            print("Note: --monitor-index has no effect on Wayland; pick the monitor in the "
                  "screen-sharing dialog.", flush=True)
        connection, pipewire_fd, node_id, size = open_portal_stream(stop_event)
        inherited = (pipewire_fd,)
        if size is None:
            size = DEFAULT_SIZE
            print("Note: the desktop portal did not report the monitor size. Frames are fitted "
                  f"into {size[0]}x{size[1]}; a monitor of another shape gets black borders "
                  "and is not stretched.", flush=True)
        width, height = size
        source = ["pipewiresrc", f"fd={pipewire_fd}", f"path={node_id}", "do-timestamp=true"]
        # The stream is in physical pixels and the reported size may be a
        # logical or assumed one, so the picture is fitted, never stretched.
        keep_aspect = True
    else:
        x, y, width, height = _x11_monitor(monitor_index)
        source = ["ximagesrc", f"display-name={os.environ['DISPLAY']}", "use-damage=false",
                  "show-pointer=true", f"startx={x}", f"starty={y}",
                  f"endx={x + width - 1}", f"endy={y + height - 1}",
                  "!", f"video/x-raw,framerate={X11_CAPTURE_FPS}/1"]
        # The region is read at exactly its size. ximagesrc derives a pixel
        # aspect ratio from the screen's physical size, which must not turn
        # into borders here.
        keep_aspect = False
    capture = Capture(
        lambda output_fd: [launcher, "-q", *pipeline(source, width, height, output_fd,
                                                     keep_aspect=keep_aspect)],
        width, height, store_frame=store_frame, capture_failed=capture_failed,
        capture_closed=capture_closed, stop_event=stop_event, inherited_fds=inherited,
        on_stop=connection.close if connection is not None else None)
    try:
        capture.start()
        capture.wait_for_first_frame()
    except BaseException:
        capture.stop()
        raise
    return capture


def pipeline(source, width, height, output_fd, *, keep_aspect):
    """gst-launch arguments from a source to fixed-size BGR frames on output_fd.

    The frame size must be known to split the byte stream, so the picture is
    scaled to width x height; at 100% display scaling that changes nothing.
    With keep_aspect a picture of another shape is fitted inside the frame and
    padded with black borders. That needs square output pixels: otherwise the
    scaler keeps the shape by declaring a pixel aspect ratio, which is a
    stretched picture in the raw bytes read here.
    The pipeline has no rate limit of its own: Capture reads at most
    CAPTURE_FPS frames a second, fdsink blocks in between, and the leaky queue
    ahead of the conversion then keeps only the newest frame. No frame is ever
    repeated, so a stalled capture looks stale to the caller.
    """
    caps = f"video/x-raw,format=BGR,width={width},height={height}"
    if keep_aspect:
        caps += ",pixel-aspect-ratio=1/1"
    return [*source,
            "!", "queue", "max-size-buffers=1", "max-size-bytes=0", "max-size-time=0",
            "leaky=downstream",
            "!", "videoscale", f"add-borders={'true' if keep_aspect else 'false'}",
            "!", "videoconvert",
            "!", caps,
            "!", "fdsink", f"fd={output_fd}", "sync=false"]


def _x11_monitor(monitor_index):
    display = linux_x11.open_display()
    if display is None:
        raise RuntimeError("No desktop session found: neither WAYLAND_DISPLAY nor DISPLAY "
                           "points to a running display server.")
    try:
        monitors = display.monitors()
    finally:
        display.close()
    if not 1 <= monitor_index <= len(monitors):
        raise RuntimeError(f"--monitor-index {monitor_index} is out of range: "
                           f"the X server reports {len(monitors)} monitor(s)")
    return monitors[monitor_index - 1]


class Capture:
    """A running pipeline and the thread that splits its output into frames."""

    def __init__(self, command, width, height, *, store_frame, capture_failed, capture_closed,
                 stop_event, inherited_fds=(), on_stop=None):
        self._command = command  # output fd -> argument list
        self._width, self._height = width, height
        # GStreamer pads each 24-bit row to a multiple of four bytes.
        self._stride = (width * 3 + 3) & ~3
        self._store_frame, self._capture_failed = store_frame, capture_failed
        self._capture_closed, self._stop_event = capture_closed, stop_event
        self._inherited_fds, self._on_stop = tuple(inherited_fds), on_stop
        self._process = self._thread = self._errors = None
        self._stopping = False
        self._first_frame = threading.Event()
        self.failure = None

    def start(self):
        read_fd, write_fd = os.pipe()
        try:
            try:
                # Fewer wakeups per frame than the default 64 KiB, yet too small
                # for a finished frame to wait, and age, inside the pipe.
                capacity = max(1 << 16, min(1 << 20, self._stride * self._height // 2))
                fcntl.fcntl(read_fd, getattr(fcntl, "F_SETPIPE_SZ", 1031), capacity)
            except OSError:
                pass
            self._errors = tempfile.TemporaryFile()
            # Its own session keeps the terminal's Ctrl+C from reaching the
            # pipeline first and looking like a capture failure.
            self._process = subprocess.Popen(
                self._command(write_fd), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=self._errors, pass_fds=(write_fd, *self._inherited_fds),
                start_new_session=True)
        except BaseException:
            os.close(read_fd)
            raise
        finally:
            os.close(write_fd)
            for fd in self._inherited_fds:
                os.close(fd)
            self._inherited_fds = ()
        thread = threading.Thread(target=self._read, args=(read_fd,),
                                  name="general-game-capture", daemon=True)
        try:
            thread.start()
        except BaseException:
            os.close(read_fd)
            raise
        self._thread = thread

    def wait_for_first_frame(self):
        """Fail now, with the pipeline's own error, rather than after the countdown."""
        deadline = time.monotonic() + FIRST_FRAME_SECONDS
        while not self._first_frame.wait(0.05):
            if self._stop_event.is_set():
                raise KeyboardInterrupt
            if not self._thread.is_alive():
                # A stop between the check above and the reader's exit ends the
                # pipeline too; that is an interrupt, not a failure to start.
                if self._stop_event.is_set():
                    raise KeyboardInterrupt
                if self.failure is None:
                    raise RuntimeError("Screen capture stopped before its first frame")
                raise RuntimeError(f"Screen capture could not start: {self.failure}. {SETUP_HELP}")
            if time.monotonic() >= deadline:
                print("Screen capture has not delivered a frame yet; still waiting.", flush=True)
                return

    def _read(self, read_fd):
        buffer = bytearray(self._stride * self._height)
        view = memoryview(buffer)
        frame = np.ndarray((self._height, self._width, 3), dtype=np.uint8, buffer=buffer,
                           strides=(self._stride, 3, 1))
        try:
            with os.fdopen(read_fd, "rb", buffering=0) as stream:
                while True:
                    started = time.monotonic()
                    filled = 0
                    while filled < len(buffer):
                        count = 0 if self._stopping else stream.readinto(view[filled:])
                        if not count:
                            self._ended()
                            return
                        filled += count
                    self._store_frame(frame)  # the receiver copies the frame
                    self._first_frame.set()
                    # Not reading is the rate limit: see pipeline().
                    delay = started + 1 / CAPTURE_FPS - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
        except Exception as exc:
            self.failure = exc
            self._capture_failed(exc)
        finally:
            # Closed by the thread that reads it, so stop() cannot leak the
            # file by giving up on a reader that is still busy.
            self._errors.close()

    def _ended(self):
        try:
            code = self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            code = None
        if self._stopping or self._stop_event.is_set():
            self._capture_closed()
            return
        self._errors.seek(0)
        details = self._errors.read().decode("utf-8", "replace").strip()[-1500:]
        self.failure = RuntimeError(
            f"the capture pipeline ended (gst-launch-1.0 exit code {code}): "
            f"{details or 'no error output'}")
        self._capture_failed(self.failure)

    def stop(self):
        self._stopping = True
        try:
            if self._process is not None and self._process.poll() is None:
                self._process.terminate()
                try:
                    self._process.wait(timeout=STOP_SECONDS)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait()
            if self._thread is not None:
                self._thread.join(timeout=STOP_SECONDS)
        finally:
            for fd in self._inherited_fds:
                os.close(fd)
            self._inherited_fds = ()
            if self._errors is not None and self._thread is None:
                self._errors.close()  # the reader thread, which closes it otherwise, never ran
            if self._on_stop is not None:
                self._on_stop, on_stop = None, self._on_stop
                on_stop()


def open_portal_stream(stop_event):
    """Ask the desktop to share a monitor.

    Returns (connection, pipewire_fd, node_id, size). The stream lasts until
    the D-Bus connection is closed; size is (width, height) or None.
    """
    try:
        import jeepney
        from jeepney.io.blocking import open_dbus_connection
        from jeepney.wrappers import DBusErrorResponse, unwrap_msg
    except ImportError as exc:
        raise RuntimeError("Wayland screen capture needs the 'jeepney' package; "
                           "rerun client/install.sh.") from exc

    portal = jeepney.DBusAddress(_PORTAL_PATH, bus_name=_PORTAL_NAME, interface=_SCREENCAST)
    try:
        connection = open_dbus_connection(bus="SESSION", enable_fds=True)
    except Exception as exc:
        raise RuntimeError(f"Cannot reach the D-Bus session bus for screen capture: {exc}") from exc
    tokens = itertools.count()

    def call(message):
        return unwrap_msg(connection.send_and_get_reply(message, timeout=10))

    def request(method, signature, arguments, options):
        """Call a portal method, then wait for the Response signal of its request."""
        token = f"lumine2_{os.getpid()}_{next(tokens)}"
        rule = jeepney.MatchRule(type="signal", interface="org.freedesktop.portal.Request",
                                 member="Response", path=request_path(connection.unique_name, token))
        call(jeepney.message_bus.AddMatch(rule))
        with connection.filter(rule) as responses:
            options = {**options, "handle_token": ("s", token)}
            call(jeepney.new_method_call(portal, method, signature, (*arguments, options)))
            deadline = time.monotonic() + CONSENT_TIMEOUT_SECONDS
            while True:
                if stop_event.is_set():
                    raise KeyboardInterrupt
                try:
                    response = connection.recv_until_filtered(responses, timeout=0.2)
                    break
                except TimeoutError:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(
                            "Timed out waiting for the screen-sharing dialog") from None
        call(jeepney.message_bus.RemoveMatch(rule))
        code, results = response.body
        if code == 1:
            raise RuntimeError("Screen sharing was declined in the desktop's dialog")
        if code != 0:
            raise RuntimeError(f"The desktop portal ended {method} with response {code}")
        return results

    try:
        try:
            version = call(jeepney.Properties(portal).get("version"))[0][1]
        except DBusErrorResponse as exc:
            raise RuntimeError(
                "This desktop offers no ScreenCast portal. Wayland capture needs "
                "xdg-desktop-portal with its KDE, GNOME or wlroots backend, in a regular "
                "desktop session (not Steam Gaming Mode).") from exc
        session = request("CreateSession", "a{sv}", (),
                          {"session_handle_token": ("s", f"lumine2_{os.getpid()}")})
        session = session["session_handle"][1]
        options = {"types": ("u", _SOURCE_MONITOR), "multiple": ("b", False)}
        if version >= 2:
            try:
                modes = call(jeepney.Properties(portal).get("AvailableCursorModes"))[0][1]
            except DBusErrorResponse:
                modes = 0
            if modes & _CURSOR_EMBEDDED:
                options["cursor_mode"] = ("u", _CURSOR_EMBEDDED)
        if version >= 4:
            options["persist_mode"] = ("u", _PERSIST_UNTIL_REVOKED)
            token = _read_restore_token()
            if token:
                options["restore_token"] = ("s", token)
                print("Screen capture: using the saved monitor selection. To choose another "
                      f"monitor, remove {_restore_token_path()} and start again.", flush=True)
        request("SelectSources", "oa{sv}", (session,), options)
        print("Screen capture: if a screen-sharing dialog appears, select the monitor that "
              "shows the game and confirm.", flush=True)
        results = request("Start", "osa{sv}", (session, ""), {})
        node_id, size = first_stream(results)
        if "restore_token" in results:
            _write_restore_token(results["restore_token"][1])
        descriptor = call(jeepney.new_method_call(
            portal, "OpenPipeWireRemote", "oa{sv}", (session, {})))[0]
        return connection, descriptor.to_raw_fd(), node_id, size
    except BaseException:
        connection.close()
        raise


def request_path(unique_name, token):
    """Object path on which the portal answers a request made with this token."""
    return f"{_PORTAL_PATH}/request/{unique_name.lstrip(':').replace('.', '_')}/{token}"


def first_stream(results):
    """Return (node_id, size) from the results of ScreenCast.Start."""
    streams = results.get("streams", (None, []))[1]
    if not streams:
        raise RuntimeError("The desktop portal returned no screen-capture stream")
    node_id, properties = streams[0]
    size = properties.get("size", (None, None))[1]
    if not (size and len(size) == 2 and all(isinstance(value, int) and 0 < value <= 16384
                                           for value in size)):
        size = None
    return node_id, tuple(size) if size else None


def _restore_token_path():
    state = os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"),
                                                              ".local", "state")
    return Path(state) / "lumine2-client" / "screencast-restore-token"


def _read_restore_token():
    try:
        return _restore_token_path().read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _write_restore_token(token):
    path = _restore_token_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            os.fchmod(fd, 0o600)  # the token re-grants screen sharing without a dialog
            stream.write(token)
    except OSError:
        pass  # The dialog simply appears again next time.

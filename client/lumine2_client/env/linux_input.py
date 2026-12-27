"""Linux keyboard and relative mouse input through a uinput virtual device.

The kernel delivers these events like those of a physical keyboard and mouse,
so X11, XWayland (Proton/Wine) and native Wayland games all receive them. Key
names match windows_input.KEYBOARD_MAPPING and, like its scan codes, address
physical key positions. Requires write access to /dev/uinput (docs/INSTALL.md).

The kernel releases every held key when the device is destroyed, including
when this process dies.
"""

import fcntl
import glob
import os
import struct
import threading
import time

DEVICE_NAME = "Lumine2 virtual input"
UINPUT_PATH = "/dev/uinput"
# A compositor needs a moment to adopt a new device; earlier events are lost.
SETTLE_SECONDS = 1.0

EV_SYN, EV_KEY, EV_REL = 0x00, 0x01, 0x02
SYN_REPORT = 0
REL_X, REL_Y, REL_WHEEL = 0x00, 0x01, 0x08
BUS_VIRTUAL = 0x06
KEY_LEFTCTRL, KEY_RIGHTCTRL, KEY_F12 = 29, 97, 88
MOUSE_BUTTONS = {"left": 0x110, "right": 0x111, "middle": 0x112}

# Linux key codes (linux/input-event-codes.h) for the names in windows_input.
KEYBOARD_MAPPING = {
    'escape': 1,
    'esc': 1,
    'f1': 59,
    'f2': 60,
    'f3': 61,
    'f4': 62,
    'f5': 63,
    'f6': 64,
    'f7': 65,
    'f8': 66,
    'f9': 67,
    'f10': 68,
    'f11': 87,
    'f12': 88,
    'printscreen': 99,
    'prntscrn': 99,
    'prtsc': 99,
    'prtscr': 99,
    'scrolllock': 70,
    'pause': 119,
    '`': 41,
    '1': 2,
    '2': 3,
    '3': 4,
    '4': 5,
    '5': 6,
    '6': 7,
    '7': 8,
    '8': 9,
    '9': 10,
    '0': 11,
    '-': 12,
    '=': 13,
    'backspace': 14,
    'insert': 110,
    'home': 102,
    'pageup': 104,
    'pagedown': 109,
    # numpad
    'numlock': 69,
    'divide': 98,
    'multiply': 55,
    'subtract': 74,
    'add': 78,
    'decimal': 83,
    'numpadenter': 96,
    'numpad1': 79,
    'numpad2': 80,
    'numpad3': 81,
    'numpad4': 75,
    'numpad5': 76,
    'numpad6': 77,
    'numpad7': 71,
    'numpad8': 72,
    'numpad9': 73,
    'numpad0': 82,
    # end numpad
    'tab': 15,
    'q': 16,
    'w': 17,
    'e': 18,
    'r': 19,
    't': 20,
    'y': 21,
    'u': 22,
    'i': 23,
    'o': 24,
    'p': 25,
    '[': 26,
    ']': 27,
    '\\': 43,
    'del': 111,
    'delete': 111,
    'end': 107,
    'capslock': 58,
    'a': 30,
    's': 31,
    'd': 32,
    'f': 33,
    'g': 34,
    'h': 35,
    'j': 36,
    'k': 37,
    'l': 38,
    ';': 39,
    "'": 40,
    'enter': 28,
    'return': 28,
    'shift': 42,
    'shiftleft': 42,
    'z': 44,
    'x': 45,
    'c': 46,
    'v': 47,
    'b': 48,
    'n': 49,
    'm': 50,
    ',': 51,
    '.': 52,
    '/': 53,
    'shiftright': 54,
    'ctrl': 29,
    'ctrlleft': 29,
    'win': 125,
    'winleft': 125,
    'alt': 56,
    'altleft': 56,
    ' ': 57,
    'space': 57,
    'altright': 100,
    'winright': 126,
    'apps': 127,
    'ctrlright': 97,
    'up': 103,
    'left': 105,
    'down': 108,
    'right': 106,
}

_IOC_WRITE, _IOC_READ = 1, 2


def _ioc(direction, kind, number, size):
    """Linux _IOC() request number (asm-generic layout: x86, ARM, RISC-V)."""
    return (direction << 30) | (size << 16) | (ord(kind) << 8) | number


_SETUP = struct.Struct("HHHH80sI")  # struct uinput_setup
_EVENT = struct.Struct("llHHi")  # struct input_event; the kernel stamps the time
UI_DEV_CREATE = _ioc(0, "U", 1, 0)
UI_DEV_DESTROY = _ioc(0, "U", 2, 0)
UI_DEV_SETUP = _ioc(_IOC_WRITE, "U", 3, _SETUP.size)
UI_SET_EVBIT = _ioc(_IOC_WRITE, "U", 100, 4)
UI_SET_KEYBIT = _ioc(_IOC_WRITE, "U", 101, 4)
UI_SET_RELBIT = _ioc(_IOC_WRITE, "U", 102, 4)
_KEY_BITMAP_BYTES = 96  # KEY_CNT / 8
EVIOCGKEY = _ioc(_IOC_READ, "E", 0x18, _KEY_BITMAP_BYTES)
EVIOCGBIT_KEY = _ioc(_IOC_READ, "E", 0x20 + EV_KEY, _KEY_BITMAP_BYTES)

UINPUT_HELP = (
    "Grant the logged-in user access to /dev/uinput (or reboot after the first line):\n"
    "  echo 'KERNEL==\"uinput\", SUBSYSTEM==\"misc\", TAG+=\"uaccess\", "
    "OPTIONS+=\"static_node=uinput\"' | sudo tee /etc/udev/rules.d/60-lumine2-uinput.rules\n"
    "  sudo modprobe uinput && sudo udevadm control --reload-rules "
    "&& sudo udevadm trigger /dev/uinput\n"
    "See client/docs/INSTALL.md (Linux)."
)


class _Device:
    """One virtual device carrying every supported key, mouse button and axis."""

    def __init__(self):
        try:
            # Blocking on purpose: a write then either takes every event or
            # fails, instead of dropping a key release with EAGAIN.
            self.fd = os.open(UINPUT_PATH, os.O_WRONLY)
        except FileNotFoundError as exc:
            raise RuntimeError(f"{UINPUT_PATH} does not exist; load the kernel module with "
                               "'sudo modprobe uinput'.") from exc
        except PermissionError as exc:
            raise RuntimeError(f"No permission to open {UINPUT_PATH} for keyboard and mouse "
                               f"input.\n{UINPUT_HELP}") from exc
        try:
            fcntl.ioctl(self.fd, UI_SET_EVBIT, EV_KEY)
            for code in sorted({*KEYBOARD_MAPPING.values(), *MOUSE_BUTTONS.values()}):
                fcntl.ioctl(self.fd, UI_SET_KEYBIT, code)
            fcntl.ioctl(self.fd, UI_SET_EVBIT, EV_REL)
            for code in (REL_X, REL_Y, REL_WHEEL):
                fcntl.ioctl(self.fd, UI_SET_RELBIT, code)
            fcntl.ioctl(self.fd, UI_DEV_SETUP,
                        _SETUP.pack(BUS_VIRTUAL, 0x4C32, 0x0001, 1, DEVICE_NAME.encode(), 0))
            fcntl.ioctl(self.fd, UI_DEV_CREATE)
        except BaseException:
            os.close(self.fd)
            raise
        self.ready_at = time.monotonic() + SETTLE_SECONDS

    def emit(self, events):
        delay = self.ready_at - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        payload = memoryview(b"".join(_EVENT.pack(0, 0, *event)
                                      for event in (*events, (EV_SYN, SYN_REPORT, 0))))
        # The kernel consumes whole events, so the rest of a short write starts
        # at an event boundary and can be sent as it is.
        while payload:
            written = os.write(self.fd, payload)
            if written <= 0:
                return False
            payload = payload[written:]
        return True

    def close(self):
        try:
            fcntl.ioctl(self.fd, UI_DEV_DESTROY)
        finally:
            os.close(self.fd)


_device = None
_lock = threading.Lock()


def open_device():
    """Create the virtual device ahead of the first event, so it can settle."""
    global _device
    with _lock:
        if _device is None:
            _device = _Device()


def close_device():
    global _device
    with _lock:
        device, _device = _device, None
        if device is not None:
            device.close()


def _emit(*events):
    global _device
    with _lock:
        if _device is None:
            _device = _Device()
        return _device.emit(events)


def set_key(key, pressed):
    """Press or release one key; report whether the kernel accepted the event."""
    code = KEYBOARD_MAPPING.get(key)
    if code is None:
        return False
    return _emit((EV_KEY, code, int(bool(pressed))))


def set_mouse_button(button, pressed):
    return _emit((EV_KEY, MOUSE_BUTTONS[button], int(bool(pressed))))


def move_mouse(dx, dy):
    return _emit(*((EV_REL, axis, value) for axis, value in ((REL_X, dx), (REL_Y, dy)) if value))


def scroll(clicks):
    # One click is one wheel detent, like WHEEL_DELTA on Windows; positive is up.
    return _emit((EV_REL, REL_WHEEL, clicks))


def open_keyboards():
    """Open the keyboards this user may read (usually needs the 'input' group)."""
    keyboards = []
    for path in sorted(glob.glob("/dev/input/event*")):
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        except OSError:
            continue
        try:
            keys = bytearray(_KEY_BITMAP_BYTES)
            fcntl.ioctl(fd, EVIOCGBIT_KEY, keys)
            is_keyboard = _bit(keys, KEY_F12) and _bit(keys, KEY_LEFTCTRL)
        except OSError:
            is_keyboard = False
        if is_keyboard:
            keyboards.append(fd)
        else:
            os.close(fd)
    return keyboards


def stop_chord_pressed(keyboards):
    """Report Ctrl+F12 across the given keyboards; unplugged ones are dropped."""
    ctrl = f12 = False
    for fd in list(keyboards):
        keys = bytearray(_KEY_BITMAP_BYTES)
        try:
            fcntl.ioctl(fd, EVIOCGKEY, keys)
        except OSError:
            keyboards.remove(fd)
            os.close(fd)
            continue
        ctrl = ctrl or _bit(keys, KEY_LEFTCTRL) or _bit(keys, KEY_RIGHTCTRL)
        f12 = f12 or _bit(keys, KEY_F12)
    return ctrl and f12


def _bit(bitmap, code):
    return bool(bitmap[code >> 3] & (1 << (code & 7)))

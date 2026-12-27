#!/usr/bin/env bash
# Client installation (Linux): client/docs/INSTALL.md "Linux"; run in a terminal of your Linux desktop session.
# Steps: prepare Python → install Client → check the entry point → check the desktop setup.
set -euo pipefail
APP_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CACHE_DIR="$APP_DIR/.install-cache"
usage() {
    cat <<'EOF'
Usage: bash client/install.sh
Installs Python 3.13 and the client into client/.venv, then checks screen capture and input access.
System packages and permissions are only checked, never changed; follow the printed hints.
EOF
}
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown option: $1 (use --help)" ;;
    esac
done
trap 'printf "Installation failed at line %s. Fix the error above and rerun install.sh.\n" "$LINENO" >&2' ERR
[[ $(uname -s) == Linux ]] || fail 'Run client/install.sh on Linux. On Windows, run install.ps1 in PowerShell.'
cd "$APP_DIR"

# Keep Python and download caches beside the project.
export UV_PYTHON_INSTALL_DIR="$CACHE_DIR/python"
export UV_MANAGED_PYTHON=1
export UV_CACHE_DIR="$CACHE_DIR/uv-cache"
export PIP_CACHE_DIR="$CACHE_DIR/pip"
export TMPDIR="$CACHE_DIR/tmp"
mkdir -p "$TMPDIR" "$UV_PYTHON_INSTALL_DIR" "$UV_CACHE_DIR" "$PIP_CACHE_DIR"

# 1/4 · Prepare Python
# Use uv to prepare Python 3.13, or reuse a valid Linux environment; never share it with Windows.
printf '[1/4] Preparing a Linux Python environment\n'
if [[ ! -e "$APP_DIR/.venv" ]]; then
    if command -v uv >/dev/null; then
        UV_BIN=$(command -v uv)
    else
        # Keep bootstrap tools in a local cache without modifying the user's PATH.
        # Ubuntu 26.04 desktops ship wget but not curl; the uv installer accepts either.
        if command -v curl >/dev/null; then
            curl --fail --location --retry 3 https://astral.sh/uv/install.sh -o "$CACHE_DIR/install-uv.sh"
        elif command -v wget >/dev/null; then
            wget --tries=3 -O "$CACHE_DIR/install-uv.sh" https://astral.sh/uv/install.sh
        else
            fail 'curl or wget is needed to download uv. Install one of them, or uv, then rerun install.sh.'
        fi
        UV_INSTALL_DIR="$CACHE_DIR/uv" UV_NO_MODIFY_PATH=1 sh "$CACHE_DIR/install-uv.sh"
        UV_BIN="$CACHE_DIR/uv/uv"
    fi
    "$UV_BIN" venv --python 3.13 --seed "$APP_DIR/.venv"
fi
PYTHON="$APP_DIR/.venv/bin/python"
[[ -x "$PYTHON" ]] || fail 'client/.venv is not a Linux environment. Move it aside and rerun install.sh.'
"$PYTHON" -c "import sys; assert sys.platform.startswith('linux') and sys.version_info >= (3, 10), 'Linux Python 3.10+ required'"

# 2/4 · Install Client
# Install dependencies and the local package in client/.venv; stop on failure and allow a rerun.
printf '[2/4] Installing the client\n'
"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install -e "$APP_DIR"

# 3/4 · Check the entry point
printf '[3/4] Checking the client entry point\n'
"$PYTHON" -m lumine2_client --help

# 4/4 · Check the desktop setup
# Screen capture needs GStreamer (plus its PipeWire plugin on Wayland); input needs write access to /dev/uinput.
printf '[4/4] Checking screen capture and input access\n'
WARNINGS=0
warn() { printf 'WARNING: %s\n' "$*"; WARNINGS=$((WARNINGS + 1)); }
os_field() { sed -n "s/^$1=//p" /etc/os-release 2>/dev/null | head -n 1 | tr -d '"'; }
# KDE Plasma can hand out frames directly; GStreamer is then only the fallback
# for a KWin that refuses, or for CAPTURE_BACKEND=portal.
KWIN_CAPTURE=0
if [[ "${XDG_CURRENT_DESKTOP:-}" == *KDE* ]] && command -v busctl >/dev/null 2>&1 && \
        busctl --user introspect org.kde.KWin /org/kde/KWin/ScreenShot2 2>/dev/null \
        | grep -q 'CaptureScreen'; then
    KWIN_CAPTURE=1
    printf 'KDE Plasma: KWin capture is available; GStreamer is only needed as its fallback.\n'
fi
capture_warn() { if ((KWIN_CAPTURE)); then printf 'NOTE: %s\n' "$*"; else warn "$@"; fi; }
if [[ -n "${WAYLAND_DISPLAY:-}" || "${XDG_SESSION_TYPE:-}" == wayland ]]; then
    SOURCE_ELEMENT=pipewiresrc
else
    SOURCE_ELEMENT=ximagesrc
fi
MISSING_GSTREAMER=0
if command -v gst-launch-1.0 >/dev/null && command -v gst-inspect-1.0 >/dev/null; then
    for element in "$SOURCE_ELEMENT" queue videoscale videoconvert fdsink; do
        if ! gst-inspect-1.0 --exists "$element" >/dev/null 2>&1; then
            capture_warn "GStreamer element '$element' is missing."
            MISSING_GSTREAMER=1
        fi
    done
else
    capture_warn 'gst-launch-1.0 / gst-inspect-1.0 not found; screen capture needs GStreamer.'
    MISSING_GSTREAMER=1
fi
if ((MISSING_GSTREAMER)); then
    case " $(os_field ID) $(os_field ID_LIKE) " in
        *' arch '*)
            printf '  sudo pacman -S --needed gstreamer gst-plugins-base gst-plugins-good gst-plugin-pipewire\n' ;;
        *' fedora '*)
            if command -v rpm-ostree >/dev/null; then
                printf '  rpm-ostree install gstreamer1-plugins-base gstreamer1-plugins-good pipewire-gstreamer   # then reboot\n'
            else
                printf '  sudo dnf install gstreamer1 gstreamer1-plugins-base gstreamer1-plugins-good pipewire-gstreamer\n'
            fi ;;
        *' debian '*|*' ubuntu '*)
            printf '  sudo apt install gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-pipewire\n' ;;
        *)
            printf '  Install GStreamer with its base, good and PipeWire plugins using your package manager.\n' ;;
    esac
fi
if [[ ! -e /dev/uinput ]]; then
    warn '/dev/uinput does not exist; load it with: sudo modprobe uinput'
elif [[ ! -w /dev/uinput ]]; then
    warn 'No write access to /dev/uinput, which keyboard and mouse input needs. Grant it with:'
    cat <<'EOF'
  echo 'KERNEL=="uinput", SUBSYSTEM=="misc", TAG+="uaccess", OPTIONS+="static_node=uinput"' | sudo tee /etc/udev/rules.d/60-lumine2-uinput.rules
  sudo modprobe uinput && sudo udevadm control --reload-rules && sudo udevadm trigger /dev/uinput
EOF
fi

if ((WARNINGS)); then
    printf 'Client installation complete, with %s desktop warning(s) above. Fix them (see docs/INSTALL.md, Linux) before running.\n' "$WARNINGS"
else
    printf 'Client installation complete. Start Server and open your game.\n'
fi
printf 'From client/: ./.venv/bin/python run.py --game <game> --instruction <task> --process-name <game.exe>\n'

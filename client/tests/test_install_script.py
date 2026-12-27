"""Installer tests using native-command shims on macOS/Linux.

Run with PWSH=/path/to/pwsh python -m unittest discover -s client/tests -p test_install_script.py.
The PowerShell tests need pwsh; the install.sh tests need bash on Linux.
These do not substitute for a Windows + GPU or Linux desktop end-to-end test.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
PWSH = os.environ.get('PWSH') or shutil.which('pwsh')


@unittest.skipUnless(PWSH and os.name != 'nt', 'Requires pwsh and POSIX command shims')
class PowerShellInstallerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "Lumine space's 中文"
        self.client = self.root / 'client'
        self.client.mkdir(parents=True)
        shutil.copy2(ROOT / 'client/install.ps1', self.client / 'install.ps1')
        self.python = self.client / '.venv/Scripts/python.exe'
        self.python.parent.mkdir(parents=True)
        self.template = f'#!{sys.executable}\n' + '''import json, os, sys
with open(os.environ['CALL_LOG'], 'a') as f:
    f.write(json.dumps({'args': sys.argv[1:], 'cwd': os.getcwd(),
                        'api': os.getenv('MODEL_API_URL'),
                        'storage': {key: os.getenv(key) for key in ('UV_PYTHON_INSTALL_DIR',
                            'UV_CACHE_DIR', 'PIP_CACHE_DIR', 'TEMP', 'TMP')}}) + '\\n')
if os.getenv('FAIL_NATIVE'):
    sys.exit(19)
'''
        self.python.write_text(self.template)
        self.python.chmod(0o755)
        self.log = self.root / 'calls.jsonl'
        self.env = {**os.environ, 'OS': 'Windows_NT', 'CALL_LOG': str(self.log),
                    'TEST_ROOT': str(self.root)}
        self.harness = self.root / 'harness.ps1'
        self.harness.write_text('''$ErrorActionPreference = 'Stop'
$oldApi = 'http://old-endpoint/v1/chat/completions'
$env:MODEL_API_URL = $oldApi
$oldLocation = (Get-Location).Path
$oldStorage = @{}
foreach ($name in @('UV_PYTHON_INSTALL_DIR', 'UV_CACHE_DIR', 'PIP_CACHE_DIR', 'TEMP', 'TMP', 'UV_MANAGED_PYTHON')) {
    $oldStorage[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
try {
    & "$env:TEST_ROOT/client/install.ps1"
} finally {
    if ($env:MODEL_API_URL -ne $oldApi) { throw 'API environment was not restored' }
    if ((Get-Location).Path -ne $oldLocation) { throw 'Working directory was not restored' }
    foreach ($name in $oldStorage.Keys) {
        if ([Environment]::GetEnvironmentVariable($name, 'Process') -ne $oldStorage[$name]) {
            throw "Storage environment was not restored: $name"
        }
    }
}
''')

    def run_ps(self, **extra):
        return subprocess.run([PWSH, '-NoProfile', '-File', str(self.harness)],
                              cwd=self.root, env={**self.env, **extra},
                              capture_output=True, text=True, timeout=20)

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_installer_runs_dependency_install_and_help(self):
        result = self.run_ps()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(['-m', 'pip', 'install', '-e', str(self.client)], [c['args'] for c in self.calls()])
        self.assertEqual(self.calls()[-1]['args'], ['-m', 'lumine2_client', '--help'])
        for value in self.calls()[-1]['storage'].values():
            self.assertTrue(Path(value).resolve().is_relative_to((self.client / '.install-cache').resolve()))

    def test_installer_stops_on_native_failure(self):
        result = self.run_ps(FAIL_NATIVE='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(self.calls()), 1)
        self.assertNotIn('Client installation complete', result.stdout)

    def test_first_install_creates_its_own_environment_with_uv(self):
        shutil.rmtree(self.client / '.venv')
        shim_dir = self.root / 'tools'
        shim_dir.mkdir()
        template = self.root / 'python-shim'
        template.write_text(self.template)
        uv = shim_dir / 'uv'
        uv.write_text(f'#!{sys.executable}\n' + '''import os, sys
from pathlib import Path
assert sys.argv[1:5] == ['venv', '--python', '3.13', '--seed'], sys.argv
target = Path(sys.argv[5]) / 'Scripts/python.exe'
target.parent.mkdir(parents=True)
target.write_text(Path(os.environ['PYTHON_TEMPLATE']).read_text())
target.chmod(0o755)
''')
        uv.chmod(0o755)
        result = self.run_ps(PYTHON_TEMPLATE=str(template),
                             PATH=f'{shim_dir}:{os.environ["PATH"]}')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.python.exists())
        self.assertEqual(self.calls()[-1]['args'], ['-m', 'lumine2_client', '--help'])


@unittest.skipUnless(sys.platform.startswith('linux') and shutil.which('bash'), 'Requires bash on Linux')
class BashInstallerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "Lumine space's ünïcode"
        self.client = self.root / 'client'
        self.client.mkdir(parents=True)
        shutil.copy2(ROOT / 'client/install.sh', self.client / 'install.sh')
        self.log = self.root / 'calls.jsonl'
        self.template = f'#!{sys.executable}\n' + '''import json, os, sys
with open(os.environ['CALL_LOG'], 'a') as f:
    f.write(json.dumps({'args': sys.argv[1:],
                        'storage': {key: os.getenv(key) for key in ('UV_PYTHON_INSTALL_DIR',
                            'UV_CACHE_DIR', 'PIP_CACHE_DIR', 'TMPDIR')}}) + '\\n')
if os.getenv('FAIL_NATIVE'):
    sys.exit(19)
'''
        self.python = self.client / '.venv/bin/python'
        self.python.parent.mkdir(parents=True)
        self.python.write_text(self.template)
        self.python.chmod(0o755)
        self.tools = self.root / 'tools'
        self.tools.mkdir()
        self.env = {**os.environ, 'CALL_LOG': str(self.log),
                    'PATH': f'{self.tools}:{os.environ["PATH"]}'}

    def tool(self, name, body):
        path = self.tools / name
        path.write_text(f'#!{sys.executable}\n{body}')
        path.chmod(0o755)

    def run_sh(self, *arguments, **extra):
        return subprocess.run(['bash', str(self.client / 'install.sh'), *arguments],
                              cwd=self.root, env={**self.env, **extra},
                              capture_output=True, text=True, timeout=20)

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_installer_runs_dependency_install_and_help(self):
        result = self.run_sh()
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = [call['args'] for call in self.calls()]
        self.assertIn(['-m', 'pip', 'install', '-e', str(self.client)], arguments)
        self.assertEqual(arguments[-1], ['-m', 'lumine2_client', '--help'])
        for value in self.calls()[-1]['storage'].values():
            self.assertTrue(Path(value).is_relative_to(self.client / '.install-cache'))
        self.assertIn('Client installation complete', result.stdout)

    def test_installer_stops_on_native_failure(self):
        result = self.run_sh(FAIL_NATIVE='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(self.calls()), 1)
        self.assertNotIn('Client installation complete', result.stdout)
        self.assertIn('Installation failed', result.stderr)

    def test_first_install_creates_its_own_environment_with_uv(self):
        shutil.rmtree(self.client / '.venv')
        template = self.root / 'python-shim'
        template.write_text(self.template)
        self.tool('uv', '''import os, sys
from pathlib import Path
assert sys.argv[1:5] == ['venv', '--python', '3.13', '--seed'], sys.argv
target = Path(sys.argv[5]) / 'bin/python'
target.parent.mkdir(parents=True)
target.write_text(Path(os.environ['PYTHON_TEMPLATE']).read_text())
target.chmod(0o755)
''')
        result = self.run_sh(PYTHON_TEMPLATE=str(template))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.python.exists())
        self.assertEqual(self.calls()[-1]['args'], ['-m', 'lumine2_client', '--help'])

    def test_missing_capture_plugin_is_a_warning_not_a_failure(self):
        self.tool('gst-launch-1.0', '')
        self.tool('gst-inspect-1.0', "import sys\nsys.exit(sys.argv[-1] == 'pipewiresrc')\n")
        result = self.run_sh(WAYLAND_DISPLAY='wayland-0', XDG_CURRENT_DESKTOP='GNOME')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("GStreamer element 'pipewiresrc' is missing", result.stdout)
        self.assertNotIn("'videoconvert' is missing", result.stdout)
        self.assertIn('desktop warning(s)', result.stdout)
        # An X11 session needs ximagesrc instead, which this shim provides.
        result = self.run_sh(WAYLAND_DISPLAY='', XDG_SESSION_TYPE='x11',
                             XDG_CURRENT_DESKTOP='GNOME')
        self.assertNotIn('GStreamer element', result.stdout)

    def test_with_kwin_capture_missing_gstreamer_is_only_a_note(self):
        self.tool('busctl', "print('.CaptureScreen method sa{sv}h a{sv} -')\n")
        self.tool('gst-launch-1.0', '')
        self.tool('gst-inspect-1.0', "import sys\nsys.exit(sys.argv[-1] == 'pipewiresrc')\n")
        result = self.run_sh(WAYLAND_DISPLAY='wayland-0', XDG_CURRENT_DESKTOP='KDE')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('KWin capture is available', result.stdout)
        self.assertIn("NOTE: GStreamer element 'pipewiresrc' is missing", result.stdout)
        self.assertNotIn("WARNING: GStreamer", result.stdout)
        # Without the KWin interface, KDE needs GStreamer like any other desktop.
        self.tool('busctl', "print('.Version property u 4')\n")
        result = self.run_sh(WAYLAND_DISPLAY='wayland-0', XDG_CURRENT_DESKTOP='KDE')
        self.assertIn("WARNING: GStreamer element 'pipewiresrc' is missing", result.stdout)

    def test_unknown_option_is_rejected_before_any_work(self):
        result = self.run_sh('--bogus')
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.log.exists())

    def without_curl_or_uv(self):
        """A PATH of basic commands without curl, wget or uv (a fresh desktop)."""
        shutil.rmtree(self.client / '.venv')
        system = self.root / 'system'
        system.mkdir()
        for name in ('bash', 'sh', 'cat', 'chmod', 'cp', 'cut', 'dirname', 'env', 'grep', 'head',
                     'mkdir', 'rm', 'sed', 'tail', 'tr', 'uname'):
            found = shutil.which(name)
            if found:
                (system / name).symlink_to(found)
        return f'{self.tools}:{system}'

    def test_uv_is_downloaded_with_wget_when_curl_is_missing(self):
        # Fresh Ubuntu 26.04 desktops have wget, but neither curl nor uv.
        path = self.without_curl_or_uv()
        template = self.root / 'python-shim'
        template.write_text(self.template)
        fake_uv = self.root / 'uv-shim'
        fake_uv.write_text(f'#!{sys.executable}\n' + '''import os, sys
from pathlib import Path
target = Path(sys.argv[5]) / 'bin/python'
target.parent.mkdir(parents=True)
target.write_text(Path(os.environ['PYTHON_TEMPLATE']).read_text())
target.chmod(0o755)
''')
        # The downloaded "installer" puts uv where install.sh asks for it.
        self.tool('wget', '''import json, os, sys
with open(os.environ['CALL_LOG'], 'a') as f:
    f.write(json.dumps({'wget': sys.argv[1:]}) + '\\n')
target = sys.argv[sys.argv.index('-O') + 1]
with open(target, 'w') as f:
    f.write('mkdir -p "$UV_INSTALL_DIR" && cp "$UV_SHIM" "$UV_INSTALL_DIR/uv" && chmod +x "$UV_INSTALL_DIR/uv"\\n')
''')
        result = self.run_sh(PATH=path, PYTHON_TEMPLATE=str(template), UV_SHIM=str(fake_uv))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        downloads = [call['wget'] for call in self.calls() if 'wget' in call]
        self.assertEqual(len(downloads), 1)
        self.assertIn('https://astral.sh/uv/install.sh', downloads[0])
        self.assertTrue((self.client / '.install-cache/uv/uv').exists())
        self.assertTrue(self.python.exists())

    def test_without_curl_and_wget_the_installer_names_both(self):
        result = self.run_sh(PATH=self.without_curl_or_uv())
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('curl or wget is needed to download uv', result.stderr)
        self.assertFalse(self.log.exists())


if __name__ == '__main__':
    unittest.main()

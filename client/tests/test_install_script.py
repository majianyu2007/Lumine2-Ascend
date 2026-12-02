"""PowerShell installer tests using native-command shims on macOS/Linux.

Run with PWSH=/path/to/pwsh python -m unittest discover -s client/tests -p test_install_script.py.
These do not substitute for a Windows + GPU end-to-end test.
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


if __name__ == '__main__':
    unittest.main()

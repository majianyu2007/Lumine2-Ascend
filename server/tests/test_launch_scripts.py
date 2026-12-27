"""Exercise installation failure handling and saved settings without a GPU/downloads."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SERVER = Path(__file__).resolve().parents[1]


class LaunchScriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.server = self.root / "server space's 中文"
        self.server.mkdir()
        for name in ('start.sh', 'install.sh', 'install_rocm.sh'):
            shutil.copy2(SERVER / name, self.server / name)
        (self.server / 'sash').mkdir()
        (self.server / 'sash/server.py').touch()
        self.model = self.root / "model ' 中文 $(touch SHOULD_NOT_EXIST)"
        self.model.mkdir()
        (self.model / 'config.json').write_text('{}')
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        self.executable(self.bin / 'uname', '#!/bin/sh\ncase "$1" in -s) echo Linux;; -m) echo x86_64;; esac\n')
        self.executable(self.bin / 'nvidia-smi', '#!/bin/sh\nexit "${FAIL_GPU:-0}"\n')
        for name in ('apt-get', 'dpkg', 'c++', 'git'):
            self.executable(self.bin / name, '#!/bin/sh\nexit 0\n')
        self.executable(self.bin / 'sudo', '#!/bin/sh\nexec "$@"\n')
        self.executable(self.bin / 'curl', '#!/bin/sh\necho "Unexpected network access" >&2\nexit 99\n')
        self.cuda = self.root / 'cuda space'
        (self.cuda / 'bin').mkdir(parents=True)
        self.executable(self.cuda / 'bin/nvcc', '#!/bin/sh\necho "Cuda compilation tools, release 13.0, V13.0"\n')
        python = self.server / '.venv/bin/python'
        python.parent.mkdir(parents=True)
        self.executable(python, f'#!{sys.executable}\n' + '''import json, os, sys
with open(os.environ['CALL_LOG'], 'a') as f:
    f.write(json.dumps({'args': sys.argv[1:], 'model': os.getenv('MODEL_PATH'),
                        'cuda': os.getenv('CUDA_HOME'), 'rocm': os.getenv('ROCM_PATH'),
                        'aotriton': os.getenv('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL'),
                        'hsa_override': os.getenv('HSA_OVERRIDE_GFX_VERSION'),
                        'cwd': os.getcwd(),
                        'storage': {key: os.getenv(key) for key in ('UV_PYTHON_INSTALL_DIR',
                            'UV_CACHE_DIR', 'PIP_CACHE_DIR', 'TMPDIR', 'HF_HOME',
                            'TRITON_CACHE_DIR', 'TORCH_EXTENSIONS_DIR', 'CUDA_CACHE_PATH')}}) + '\\n')
if 'get_device_capability' in ' '.join(sys.argv):
    print(os.getenv('GPU_ARCH', '120'))
if sys.argv[1:] == ['-']:
    print(os.environ['DOWNLOADED_MODEL'])
if os.getenv('FAIL_PIP') and sys.argv[1:3] == ['-m', 'pip']:
    sys.exit(17)
''')
        self.log = self.root / 'calls.jsonl'
        self.env = {**os.environ, 'PATH': f'{self.bin}:{os.environ["PATH"]}',
                    'CUDA_HOME': str(self.cuda), 'CALL_LOG': str(self.log)}
        for key in ('MODEL_PATH', 'MODEL_REPO', 'PYTHON_BIN', 'VENV_DIR', 'APP_DIR',
                    'TMPDIR', 'HF_HOME', 'TRITON_CACHE_DIR', 'TORCH_EXTENSIONS_DIR',
                    'CUDA_CACHE_PATH', 'XDG_CACHE_HOME', 'ROCM_PATH',
                    'TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL', 'HSA_ENABLE_DXG_DETECTION',
                    'HSA_OVERRIDE_GFX_VERSION', 'ROCPROFILER_REGISTER_ENABLED'):
            self.env.pop(key, None)

    @staticmethod
    def executable(path, text):
        path.write_text(text)
        path.chmod(0o755)

    def run_script(self, name, *args, **env):
        return subprocess.run(['bash', str(self.server / name), *args],
                              env={**self.env, **env}, cwd=self.root,
                              stdin=subprocess.DEVNULL,
                              text=True, capture_output=True)

    def install(self, *args, **env):
        return self.run_script('install.sh', '--model-path', str(self.model), *args, **env)

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_install_and_restart_preserve_literal_model_path(self):
        result = self.install()
        self.assertEqual(result.returncode, 0, result.stderr)
        result = self.run_script('start.sh', '--port', '8001')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls()[-1]['model'], str(self.model))
        self.assertEqual(self.calls()[-1]['cuda'], str(self.cuda))
        self.assertIn('8001', self.calls()[-1]['args'])
        self.assertFalse((self.root / 'SHOULD_NOT_EXIST').exists())

    def test_explicit_model_overrides_saved_path(self):
        self.assertEqual(self.install().returncode, 0)
        other = self.root / 'other model'
        other.mkdir()
        (other / 'config.json').touch()
        result = self.run_script('start.sh', MODEL_PATH=str(other))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls()[-1]['model'], str(other))

    def test_model_repo_download_is_not_masked_by_saved_path(self):
        self.assertEqual(self.install().returncode, 0)
        other = self.root / 'downloaded model'
        other.mkdir()
        (other / 'config.json').touch()
        result = self.run_script('start.sh', MODEL_REPO='owner/repo', DOWNLOADED_MODEL=str(other))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls()[-1]['model'], str(other))

    def test_failed_dependency_install_does_not_replace_saved_settings(self):
        self.assertEqual(self.install().returncode, 0)
        settings = self.server / '.install-cache/launch.env'
        before = settings.read_bytes()
        result = self.install(FAIL_PIP='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Installation failed', result.stderr)
        self.assertEqual(settings.read_bytes(), before)
        self.assertNotIn('Server installation complete', result.stdout)

    def test_gpu_failure_stops_before_installing_packages(self):
        result = self.install(FAIL_GPU='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.log.exists())

    def test_missing_model_fails_before_installing_packages(self):
        result = self.run_script('install.sh', '--model-path', str(self.root / 'missing'))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('No config.json', result.stderr)
        self.assertFalse(self.log.exists())

    def test_hopper_installs_fa3(self):
        result = self.install(GPU_ARCH='90')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(any('subdirectory=hopper' in ' '.join(c['args']) for c in self.calls()))

    def test_install_does_not_start_server_and_repeat_reuses_settings(self):
        result = self.install(MODEL_PATH='/old/environment/model')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any(c['args'][:2] == ['-m', 'sash.server'] for c in self.calls()))
        result = self.run_script('install.sh')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any(c['args'][:2] == ['-m', 'sash.server'] for c in self.calls()))
        result = self.run_script('start.sh')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls()[-1]['model'], str(self.model))

    def test_first_install_creates_python_environment_with_uv(self):
        template = self.root / 'python-template'
        shutil.copy2(self.server / '.venv/bin/python', template)
        shutil.rmtree(self.server / '.venv')
        self.executable(self.bin / 'uv', f'#!{sys.executable}\n' + '''import os, sys
from pathlib import Path
assert sys.argv[1:5] == ['venv', '--python', '3.13', '--seed'], sys.argv
target = Path(sys.argv[5]) / 'bin/python'
target.parent.mkdir(parents=True)
target.write_text(Path(os.environ['PYTHON_TEMPLATE']).read_text())
target.chmod(0o755)
''')
        result = self.install(PYTHON_TEMPLATE=str(template))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.server / '.install-cache/launch.env').is_file())

    def test_install_and_runtime_caches_follow_project_directory(self):
        result = self.install()
        self.assertEqual(result.returncode, 0, result.stderr)
        cache = self.server / '.install-cache'
        for key in ('UV_PYTHON_INSTALL_DIR', 'UV_CACHE_DIR', 'PIP_CACHE_DIR', 'TMPDIR',
                    'TRITON_CACHE_DIR', 'TORCH_EXTENSIONS_DIR', 'CUDA_CACHE_PATH'):
            self.assertTrue(Path(self.calls()[-1]['storage'][key]).is_relative_to(cache), key)
        result = self.run_script('start.sh')
        self.assertEqual(result.returncode, 0, result.stderr)
        for key in ('TMPDIR', 'HF_HOME', 'TRITON_CACHE_DIR', 'TORCH_EXTENSIONS_DIR', 'CUDA_CACHE_PATH'):
            self.assertTrue(Path(self.calls()[-1]['storage'][key]).is_relative_to(cache), key)

    def test_install_rocm_and_start_preserve_settings_and_caches(self):
        rocm = self.root / 'rocm space'
        (rocm / 'bin').mkdir(parents=True)
        (rocm / 'lib').mkdir(parents=True)
        # Missing --model-path in non-interactive mode must fail rather than guessing $HOME/models.
        missing = self.run_script('install_rocm.sh', ROCM_PATH=str(rocm))
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn('--model-path', missing.stderr)

        result = self.run_script(
            'install_rocm.sh', '--model-path', str(self.model),
            ROCM_PATH=str(rocm), HSA_OVERRIDE_GFX_VERSION='11.0.0',
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        cache = self.server / '.install-cache'
        for key in ('TMPDIR', 'HF_HOME', 'TRITON_CACHE_DIR', 'TORCH_EXTENSIONS_DIR', 'CUDA_CACHE_PATH'):
            self.assertTrue(Path(self.calls()[-1]['storage'][key]).is_relative_to(cache), key)
        self.assertEqual(self.calls()[-1]['args'], ['-m', 'sash.check_install', '--smoke'])
        self.assertEqual(self.calls()[-1]['hsa_override'], '11.0.0')
        self.assertEqual((cache / 'launch.env').stat().st_mode & 0o777, 0o600)

        # Re-running install_rocm.sh without arguments reuses saved model, ROCm, and override settings.
        repeat = self.run_script('install_rocm.sh')
        self.assertEqual(repeat.returncode, 0, repeat.stderr)
        self.assertEqual(self.calls()[-1]['rocm'], str(rocm))
        self.assertEqual(self.calls()[-1]['hsa_override'], '11.0.0')

        result = self.run_script('start.sh', '--port', '8002')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls()[-1]['model'], str(self.model))
        self.assertEqual(self.calls()[-1]['rocm'], str(rocm))
        self.assertEqual(self.calls()[-1]['aotriton'], '1')
        self.assertEqual(self.calls()[-1]['hsa_override'], '11.0.0')
        self.assertIn('8002', self.calls()[-1]['args'])
        self.assertFalse((self.root / 'SHOULD_NOT_EXIST').exists())

    def test_install_rocm_creates_cache_dir_when_all_caches_overridden(self):
        rocm = self.root / 'rocm-ext'
        (rocm / 'bin').mkdir(parents=True)
        (rocm / 'lib').mkdir(parents=True)
        ext = self.root / 'ext-cache'
        result = self.run_script(
            'install_rocm.sh', '--model-path', str(self.model),
            ROCM_PATH=str(rocm),
            XDG_CACHE_HOME=str(ext / 'xdg'),
            HF_HOME=str(ext / 'hf'),
            TMPDIR=str(ext / 'tmp'),
            TORCH_EXTENSIONS_DIR=str(ext / 'ext'),
            TRITON_CACHE_DIR=str(ext / 'triton'),
            CUDA_CACHE_PATH=str(ext / 'cuda'),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.server / '.install-cache/launch.env').is_file())


if __name__ == '__main__':
    unittest.main()

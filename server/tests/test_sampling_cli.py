"""Check the real startup parser up to engine initialization, without GPU imports."""
import argparse
import ast
import contextlib
import io
import math
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sash import config


class EngineReady(Exception):
    pass


class SamplingCliTests(unittest.TestCase):
    def run_startup(self, flags, env=None):
        source = ast.parse((ROOT / 'sash/server.py').read_text())
        main = next(node for node in source.body
                    if isinstance(node, ast.FunctionDef) and node.name == 'main')

        def init_engine():
            # Capture the settings at the exact point the executor will read them.
            self.settings = config.snapshot()
            raise EngineReady

        ns = dict(argparse=argparse, config=config, math=math, os=os,
                  _install_log_handlers=lambda _: None, init_engine=init_engine)
        exec(compile(ast.Module(body=[main], type_ignores=[]), 'server.py', 'exec'), ns)
        with patch.dict(os.environ, env or {}, clear=True), patch.object(sys, 'argv', ['server', *flags]):
            ns['main']()

    def test_flags_override_environment_before_engine_initialization(self):
        with self.assertRaises(EngineReady):
            self.run_startup([
                '--reasoning-temperature', '0.7', '--reasoning-top-p', '0.8',
                '--action-temperature', '0.9', '--action-top-p', '1.0',
            ], dict(REASONING_TEMPERATURE='1.2', REASONING_TOP_P='0.5',
                    ACTION_TEMPERATURE='1.3', ACTION_TOP_P='0.6'))
        for name, value in [('REASONING_TEMPERATURE', '0.7'), ('REASONING_TOP_P', '0.8'),
                            ('ACTION_TEMPERATURE', '0.9'), ('ACTION_TOP_P', '1.0')]:
            self.assertEqual(self.settings[name], value)

    def test_omitted_flags_preserve_environment_and_defaults(self):
        with self.assertRaises(EngineReady):
            self.run_startup(['--no-reasoning'], {'ACTION_TOP_P': '0.85'})
        self.assertEqual(self.settings['ACTION_TOP_P'], '0.85')
        self.assertEqual(self.settings['REASONING_TOP_P'], '0.95')
        self.assertEqual(self.settings['ACTION_TEMPERATURE'], '1.0')

    def test_invalid_values_fail_before_engine_initialization(self):
        for flag in ('--reasoning-temperature', '--action-temperature',
                     '--reasoning-top-p', '--action-top-p'):
            values = ['0', '-1', 'nan', 'inf', 'oops']
            if flag.endswith('top-p'):
                values.append('1.1')
            for value in values:
                with self.subTest(flag=flag, value=value), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as result:
                        self.run_startup([flag, value])
                    self.assertEqual(result.exception.code, 2)

    def test_reasoning_sampling_flags_rejected_with_no_reasoning(self):
        for flag, value in (('--reasoning-temperature', '0.8'), ('--reasoning-top-p', '0.9')):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as result:
                    self.run_startup(['--no-reasoning', flag, value])
                self.assertEqual(result.exception.code, 2)


if __name__ == '__main__':
    unittest.main()

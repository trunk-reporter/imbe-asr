"""Synthetic fixtures only. No models, network or private recordings required."""
import contextlib
import importlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src import inference
from src.mbe import _IMBE_BITS, decode_imbe144, read_mbe

GOLDEN = json.loads(Path(__file__).with_name('imbe144-synthetic.json').read_text())


def call():
    return {'version': 2, 'protocol': 'APCO25-PHASE1', 'call_type': 'GROUP',
            'to': '123', 'encrypted': False,
            'frames': [{'time': i * 20, 'hex': row['hex']} for i, row in enumerate(GOLDEN)]}


def write_call(path, value=None):
    path.write_text(json.dumps(call() if value is None else value))
    return path


def dvcf():
    result = b''
    for i, row in enumerate(GOLDEN):
        payload = struct.pack('<IIIQBBBB', 123, 456, 1, i * 20000, 0, 8, 0, 0)
        payload += struct.pack('<8I', *row['parameters'])
        result += struct.pack('<2sBBI', b'SY', 2, 1, len(payload)) + payload
    return result


class MbeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_reference_synthetic_vectors(self):
        # Golden frames encoded independently with OP25, not the reader under test.
        for row in GOLDEN:
            self.assertEqual(decode_imbe144(bytes.fromhex(row['hex'])), (row['parameters'], 0))

    def test_every_protected_single_bit_and_golay_three_bit_correction(self):
        row = GOLDEN[0]
        for positions in [[p] for p in range(137)] + [[0, 7, 22], [23, 30, 45]]:
            raw = bytearray.fromhex(row['hex'])
            for position in positions:
                bit = _IMBE_BITS[position]
                raw[bit // 8] ^= 1 << (7 - bit % 8)
            self.assertEqual(decode_imbe144(raw)[0], row['parameters'])

    def test_file_matches_dvcf_parameters_and_filtering(self):
        mbe = write_call(self.root / 'call.mbe')
        tap = self.root / 'call.dvcf'; tap.write_bytes(dvcf())
        frames, tg = inference._read_codec_file(mbe, strip_silence=False)
        expected, expected_tg = inference._read_codec_file(tap, strip_silence=False)
        np.testing.assert_array_equal(frames, expected)
        self.assertEqual(tg, expected_tg)
        self.assertEqual(frames.shape, (len(GOLDEN), 8))
        self.assertEqual(frames.dtype, np.int16)
        damaged = call(); raw = bytearray.fromhex(damaged['frames'][0]['hex'])
        raw[_IMBE_BITS[0] // 8] ^= 1 << (7 - _IMBE_BITS[0] % 8)
        damaged['frames'][0]['hex'] = raw.hex()
        write_call(mbe, damaged)
        self.assertEqual(len(read_mbe(mbe, max_errors=0)[0]), len(GOLDEN) - 1)
        self.assertEqual(len(read_mbe(mbe, max_errors=-1)[0]), len(GOLDEN))

    def test_invalid_unsupported_and_encrypted_inputs(self):
        changes = [{'version': 3}, {'version': True}, {'protocol': 'APCO25-PHASE2'},
                   {'protocol': 'DMR'}, {'protocol': 'NXDN'}, {'codec': 'AMBE+2'},
                   {'encrypted': True}, {'encrypted': 'false'}, {'frames': {}}, {'to': '-1'}]
        for change in changes:
            value = call(); value.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                read_mbe(write_call(self.root / 'invalid.mbe', value))
        for value in ['Z' * 36, '0' * 18, ' ' * 36]:
            bad = call(); bad['frames'][0]['hex'] = value
            with self.assertRaises(ValueError): read_mbe(write_call(self.root / 'bad.mbe', bad))
        bad = call(); bad['frames'][-1]['encryption_algorithm'] = 'AES'
        with self.assertRaises(ValueError): read_mbe(write_call(self.root / 'encrypted.mbe', bad))

    def test_empty_and_individual_calls(self):
        value = call(); value['frames'] = []; value['call_type'] = 'INDIVIDUAL'
        fv, tg = inference._read_mbe_file(write_call(self.root / 'empty.mbe', value))
        self.assertEqual(fv.shape, (0, 8)); self.assertEqual(tg, 0)

    def test_retry_only_after_partial_file_changes(self):
        path = self.root / 'call.mbe'; path.write_text('{')
        pending = {}
        self.assertTrue(inference._retry_codec_path(path, pending))
        with self.assertRaises(json.JSONDecodeError): read_mbe(path)
        self.assertFalse(inference._retry_codec_path(path, pending))
        write_call(path)
        self.assertTrue(inference._retry_codec_path(path, pending))
        self.assertEqual(len(read_mbe(path)[0]), len(GOLDEN))

    def test_cli_single_file_and_watch(self):
        path = self.root / 'arbitrary-name.mbe'
        # Exercise the real CLI and watcher with only feature extraction/model prediction stubbed.
        for watching in (False, True):
            if path.exists(): path.unlink()
            ticks = [0]
            def sleep(seconds):
                if seconds == 0.5:
                    ticks[0] += 1
                    if ticks[0] == 1: path.write_text('{')
                    elif ticks[0] == 2: write_call(path)
                    else: raise KeyboardInterrupt
            if not watching: write_call(path)
            args = ['inference', '--checkpoint', 'unused', '--device', 'cpu', '--min-frames', '1']
            args += ['--watch', str(self.root)] if watching else ['--mbe-file', str(path)]
            with patch.object(sys, 'argv', args), patch.object(inference, 'load_model', return_value=(object(), 'cpu', {})), \
                 patch.object(inference, 'load_stats', return_value=(np.zeros(170), np.ones(170))), \
                 patch.object(inference, '_strip_silence_frames', side_effect=lambda fv: fv), \
                 patch('src.precompute.decode_frame_vectors', side_effect=lambda fv: np.ones((len(fv), 170))), \
                 patch.object(inference, 'transcribe', return_value='SYNTHETIC') as transcribe, \
                 patch.object(inference.time, 'sleep', side_effect=sleep), contextlib.redirect_stdout(io.StringIO()):
                inference.main()
                self.assertEqual(transcribe.call_count, 1)
                self.assertEqual(transcribe.call_args.args[1].shape, (len(GOLDEN), 170))

    def test_all_convenience_scripts_use_feature_decoder(self):
        path = write_call(self.root / 'call.mbe')
        tap = self.root / 'call.dvcf'; tap.write_bytes(dvcf())
        for module in ('transcribe_p25', 'transcribe_base', 'transcribe_large'):
            script = importlib.import_module('scripts.' + module)
            for file in (path, tap):
                def model(features, lengths):
                    self.assertEqual(features.shape, (1, len(GOLDEN), 170))
                    return np.zeros((1, len(GOLDEN), 40)), lengths
                with patch.object(inference, '_strip_silence_frames', side_effect=lambda fv: fv), \
                     patch('src.precompute.decode_frame_vectors', side_effect=lambda fv: np.ones((len(fv), 170))), \
                     patch('src.tokenizer.decode_greedy', return_value='SYNTHETIC'):
                    self.assertEqual(script.transcribe_file(str(file), model, np.zeros(170), np.ones(170), None), 'SYNTHETIC')

    def test_convenience_watchers_retry_incomplete_mbe(self):
        for module in ('transcribe_p25', 'transcribe_base', 'transcribe_large'):
            script = importlib.import_module('scripts.' + module)
            path = self.root / (module + '.mbe'); ticks = [0]
            def sleep(_):
                ticks[0] += 1
                if ticks[0] == 1: path.write_text('{')
                elif ticks[0] == 2: write_call(path)
                else: raise KeyboardInterrupt
            def transcribe(path, *args):
                self.assertEqual(len(read_mbe(path)[0]), len(GOLDEN))
                return 'SYNTHETIC'
            with patch.object(script.time, 'sleep', side_effect=sleep), \
                 patch.object(script, 'transcribe_file', side_effect=transcribe) as read, \
                 contextlib.redirect_stdout(io.StringIO()):
                script.watch_directory(str(self.root), None, None, None, None)
                self.assertEqual(read.call_count, 2)

    def test_http_upload_and_rejection(self):
        try:
            from fastapi.testclient import TestClient
            from server import app as server
        except ImportError:
            self.skipTest('HTTP test requires server requirements and httpx')
        with patch.object(server, '_model', object()), patch.object(server, '_min_frames', 1), \
             patch.object(server, '_mean', np.zeros(170)), patch.object(server, '_std', np.ones(170)), \
             patch.object(server, '_beam_decoder', None), \
             patch.object(inference, '_strip_silence_frames', side_effect=lambda fv: fv), \
             patch.object(server, 'decode_frame_vectors', side_effect=lambda fv: np.ones((len(fv), 170))), \
             patch.object(server, 'transcribe', return_value='SYNTHETIC'):
            # No lifespan/model startup: only the real upload route and parser run.
            client = TestClient(server.app)
            for filename, content in [('call.mbe', json.dumps(call()).encode()), ('call.dvcf', dvcf())]:
                response = client.post('/v1/audio/transcriptions', files={'file': (filename, content)})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json(), {'text': 'SYNTHETIC', 'duration': 0.1})
            for content in [b'{', json.dumps(dict(call(), protocol='DMR')).encode(),
                            json.dumps(dict(call(), encrypted=True)).encode()]:
                response = client.post('/v1/audio/transcriptions', files={'file': ('bad.mbe', content)})
                self.assertEqual(response.status_code, 422, response.text)


if __name__ == '__main__':
    unittest.main()

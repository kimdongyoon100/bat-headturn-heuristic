"""Release installation checks using tiny local fixtures; no network or inference."""
import hashlib
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import download_evaluation_audio as download


def sha256(data):
    return hashlib.sha256(data).hexdigest()


class DatasetDownloadTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.audio = b'tiny fixture standing in for frozen WAV bytes'
        self.notice = b'Source attribution and data license\n'
        self.records = [{'sound_type': 'Ringtone', 'clip_id': 'example',
                         'actual_angle_deg': 20,
                         'audio_path_30': 'example_30.wav',
                         'audio_path_70': 'example_70.wav',
                         'audio_sha256_30': sha256(self.audio),
                         'audio_sha256_70': sha256(self.audio)}]
        self.manifest = json.dumps(self.records).encode('utf-8')
        self.members = [('headturn/manifest.json', self.manifest),
                        ('headturn/example_30.wav', self.audio),
                        ('headturn/example_70.wav', self.audio),
                        ('headturn/DATA_LICENSE.md', self.notice)]

    def archive(self, extra=(), symlink=None):
        path = self.root / 'audio.tar.gz'
        with tarfile.open(path, 'w:gz') as archive:
            for name, content in self.members + list(extra):
                info = tarfile.TarInfo(name)
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))
            if symlink:
                info = tarfile.TarInfo(symlink)
                info.type = tarfile.SYMTYPE
                info.linkname = '/tmp/elsewhere.wav'
                archive.addfile(info)
        asset = {'mode': 'headturn', 'name': path.name,
                 'sha256': download.digest(path), 'size_bytes': path.stat().st_size,
                 'scene_count': 1, 'wav_count': 2,
                 'uncompressed_audio_bytes': len(self.audio) * 2,
                 'manifest_sha256': sha256(self.manifest),
                 'extra_files': {'DATA_LICENSE.md': sha256(self.notice)}}
        return path, asset

    def test_install_and_verify_exact_files_without_overwrite(self):
        archive, asset = self.archive()
        destination = download.install_archive(archive, self.root / 'output', asset)
        download.verify_directory(destination, asset)
        self.assertEqual((destination / 'example_30.wav').read_bytes(), self.audio)
        with self.assertRaises(FileExistsError):
            download.install_archive(archive, self.root / 'output', asset)
        self.assertEqual((destination / 'example_30.wav').read_bytes(), self.audio)

    def test_corrupt_archive_rejected_before_output_creation(self):
        archive, asset = self.archive()
        archive.write_bytes(archive.read_bytes() + b'corruption')
        with self.assertRaisesRegex(ValueError, 'size mismatch'):
            download.install_archive(archive, self.root / 'output', asset)
        self.assertFalse((self.root / 'output').exists())

    def test_traversal_rejected_even_with_matching_archive_hash(self):
        archive, asset = self.archive(extra=[('headturn/../../escape.wav', b'escape')])
        with self.assertRaisesRegex(ValueError, 'Unsafe archive member'):
            download.install_archive(archive, self.root / 'output', asset)
        self.assertFalse((self.root / 'output/headturn').exists())
        self.assertFalse((self.root / 'escape.wav').exists())

    def test_symlinks_rejected_even_with_matching_archive_hash(self):
        archive, asset = self.archive(symlink='headturn/link.wav')
        with self.assertRaisesRegex(ValueError, 'regular file'):
            download.install_archive(archive, self.root / 'output', asset)
        self.assertFalse((self.root / 'output/headturn').exists())

    def test_audio_and_manifest_changes_detected(self):
        archive, asset = self.archive()
        destination = download.install_archive(archive, self.root / 'output', asset)
        audio = destination / 'example_30.wav'
        audio.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            download.verify_directory(destination, asset)
        self.records[0]['audio_sha256_30'] = sha256(b'changed')
        (destination / 'manifest.json').write_text(json.dumps(self.records), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch.*manifest.json'):
            download.verify_directory(destination, asset)

    def test_extra_or_missing_files_are_not_accepted(self):
        archive, asset = self.archive(extra=[('headturn/unlisted.wav', b'extra')])
        with self.assertRaisesRegex(ValueError, 'Unexpected dataset files'):
            download.install_archive(archive, self.root / 'output', asset)
        self.assertFalse((self.root / 'output/headturn').exists())
        self.members = [item for item in self.members if not item[0].endswith('DATA_LICENSE.md')]
        archive, asset = self.archive()
        with self.assertRaisesRegex(ValueError, 'regular file'):
            download.install_archive(archive, self.root / 'output', asset)

    def test_both_reuses_verified_headturn_and_only_downloads_baseline(self):
        archive, headturn = self.archive()
        output = self.root / 'output'
        destination = download.install_archive(archive, output, headturn)
        original = (destination / 'example_30.wav').read_bytes()
        baseline = dict(headturn, mode='baseline', name='baseline.tar.gz')
        catalog = self.root / 'catalog.json'
        catalog.write_text(json.dumps({'assets': [baseline, headturn]}), encoding='utf-8')
        args = ['download_evaluation_audio.py', '--mode', 'both', '--catalog', str(catalog),
                '--output-dir', str(output)]
        with patch.object(sys, 'argv', args), redirect_stdout(io.StringIO()):
            with patch.object(download, 'download_asset', return_value=archive) as fetch:
                with patch.object(download, 'install_archive', return_value=output / 'baseline') as install:
                    download.main()
        fetch.assert_called_once_with(baseline, output / '.downloads')
        install.assert_called_once_with(archive, output, baseline)
        self.assertEqual((destination / 'example_30.wav').read_bytes(), original)


if __name__ == '__main__':
    unittest.main()

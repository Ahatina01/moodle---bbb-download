import importlib.util
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

F = Path(__file__).resolve().parents[1] / 'scripts' / 'bbb.py'
spec = importlib.util.spec_from_file_location('bbb', F)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class Tests(unittest.TestCase):
    def test_valid_playback_no_token_leak(self):
        details = mod.playback_details('https://bbb.example.com/playback/presentation/123?token=SECRET')
        self.assertEqual(details['host'], 'bbb.example.com')
        self.assertNotIn('SECRET', str(details))
    def test_invalid_urls(self):
        for url in ('https://example.com/course/view.php?id=2',
                    'http://bbb.example.com/playback/a',
                    'https://user:pass@bbb.example.com/playback/a',
                    'file:///playback/foo'):
            with self.subTest(url=url), self.assertRaises(ValueError):
                mod.playback_details(url)
    def test_dry_run_text(self):
        with tempfile.TemporaryDirectory() as t:
            src = Path(t) / 'lecture.txt'
            src.write_text('example', encoding='utf-8')
            args = SimpleNamespace(input=src, output_dir=None, summary_script=None,
                transcribe_script=None, model_dir=None, backend='faster-whisper',
                repo_dir=None, dry_run=True, skip_summary=False, overwrite=False,
                fast=False, resume=False)
            result = mod.process(args)
            self.assertEqual(result['kind'], 'text')
            self.assertTrue(result['summarize'])
    def test_text_pipeline_without_ollama(self):
        with tempfile.TemporaryDirectory() as t:
            src = Path(t) / 'lecture.txt'
            src.write_text('Лекция', encoding='utf-8')
            args = SimpleNamespace(input=src, output_dir=Path(t)/'done', summary_script=None,
                transcribe_script=None, model_dir=None, backend='faster-whisper',
                repo_dir=None, dry_run=False, skip_summary=True, overwrite=False,
                fast=False, resume=False)
            result = mod.process(args)
            self.assertEqual(Path(result['transcript']).read_text(encoding='utf-8'), 'Лекция')
    def test_resume_reuses_transcript(self):
        with tempfile.TemporaryDirectory() as t:
            src = Path(t) / 'lecture.mp4'
            src.write_bytes(b'media')
            target = Path(t) / 'done'
            target.mkdir()
            (target / 'transcript.txt').write_text('Готовая расшифровка', encoding='utf-8')
            args = SimpleNamespace(input=src, output_dir=target, summary_script=None,
                transcribe_script=None, model_dir=None, backend='faster-whisper',
                repo_dir=None, dry_run=False, skip_summary=True, overwrite=False,
                fast=False, resume=True)
            mod.process(args)
            self.assertEqual((target / 'transcript.txt').read_text(encoding='utf-8'), 'Готовая расшифровка')

if __name__ == '__main__': unittest.main()

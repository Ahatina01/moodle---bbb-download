#!/usr/bin/env python3
"""Authorized Moodle/BigBlueButton workflow: validate, then process *local* recordings.

Downloading remains in upstream BBB Downloader's own UI because its ZIP source
has not yet been audited. Never handles Moodle credentials or session cookies.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import urlsplit

MEDIA = {'.mp4', '.mkv', '.mov', '.avi', '.webm', '.mp3', '.wav', '.flac', '.m4a', '.ogg', '.opus', '.oga'}


def playback_details(url: str) -> dict[str, str]:
    parsed = urlsplit(url.strip())
    if parsed.scheme not in ('https', 'http') or not parsed.netloc or not parsed.hostname:
        raise ValueError('Нужна полная ссылка http(s) на запись BigBlueButton')
    if parsed.username is not None or parsed.password is not None:
        raise ValueError('Не вставляй учётные данные внутрь URL')
    if parsed.scheme == 'http' and parsed.hostname not in ('localhost', '127.0.0.1'):
        raise ValueError('Для внешнего сервера требуется HTTPS')
    try:
        ip = ipaddress.ip_address(parsed.hostname)
    except ValueError:
        ip = None
    if ip and not ip.is_global and not ip.is_loopback:
        raise ValueError('Частные IP не поддерживаются этим помощником')
    if '/playback/' not in parsed.path.lower():
        raise ValueError('Нужна прямая ссылка /playback/..., а не страница Moodle курса')
    # Avoid echoing query/fragment: they may contain temporary access tokens.
    return {'host': parsed.hostname, 'path': parsed.path,
            'note': 'Вставь исходный URL в интерфейс оригинального BBB Downloader. В чат токены не отправляй.'}


def validate_file(path: Path) -> str:
    if not path.is_file():
        raise ValueError(f'Локальный файл не найден: {path}')
    if path.suffix.lower() not in MEDIA | {'.txt'}:
        raise ValueError('Поддерживаются MP4/другие медиа или готовая TXT-расшифровка')
    if path.stat().st_size == 0:
        raise ValueError('Пустой файл')
    return 'text' if path.suffix.lower() == '.txt' else 'media'


def other_script(skill: str, filename: str) -> Path:
    return Path(__file__).resolve().parents[2] / skill / 'scripts' / filename


def process(args) -> dict[str, str]:
    kind = validate_file(args.input)
    target = args.output_dir or args.input.parent / (args.input.stem + '_lecture')
    reusable = args.resume and not args.overwrite and (target / 'transcript.txt').is_file()
    summary = args.summary_script or other_script('local-ollama-summary', 'summarize.py')
    transcriber = args.transcribe_script or other_script('local-transcriber', 'transcribe.py')
    if not args.skip_summary and not summary.is_file():
        raise ValueError(f'Не установлен навык суммаризации: {summary}')
    if kind == 'media' and not reusable:
        if not transcriber.is_file():
            raise ValueError(f'Не установлен навык расшифровки: {transcriber}')
        if args.backend == 'faster-whisper':
            if args.model_dir is None or not (args.model_dir / 'model.bin').is_file():
                raise ValueError('Укажи --model-dir с уже загруженной моделью faster-whisper')
        elif args.repo_dir is None or not (args.repo_dir / 'core.py').is_file():
            raise ValueError('Укажи --repo-dir с клонированным local-transcriber')
    details = {'source': str(args.input), 'kind': kind, 'output_dir': str(target),
               'transcribe': kind == 'media', 'summarize': not args.skip_summary}
    if args.dry_run:
        return details
    if (target / 'transcript.txt').exists() and not (args.overwrite or args.resume):
        raise ValueError(f'Результат уже существует: {target}. Добавь --overwrite для замены')
    target.mkdir(parents=True, exist_ok=True)
    transcript = target / 'transcript.txt'
    if reusable:
        pass
    elif kind == 'text':
        if transcript.resolve() != args.input.resolve():
            shutil.copyfile(args.input, transcript)
    else:
        cmd = [sys.executable, str(transcriber), '--input', str(args.input),
               '--output-dir', str(target), '--backend', args.backend]
        if args.overwrite:
            cmd.append('--overwrite')
        if args.fast and args.backend == 'faster-whisper':
            cmd.append('--fast')
        if args.backend == 'faster-whisper':
            cmd.extend(['--model-dir', str(args.model_dir)])
        else:
            cmd.extend(['--repo-dir', str(args.repo_dir)])
        subprocess.run(cmd, check=True)
    if not transcript.is_file():
        raise RuntimeError('Расшифровка не создана')
    details['transcript'] = str(transcript)
    if not args.skip_summary:
        summary_path = target / 'summary.md'
        if args.resume and not args.overwrite and summary_path.is_file():
            details['summary'] = str(summary_path)
            return details
        cmd = [sys.executable, str(summary), '--input', str(transcript),
               '--output', str(summary_path), '--model', args.ollama_model,
               '--ollama-url', args.ollama_url]
        if args.overwrite:
            cmd.append('--overwrite')
        if args.fast:
            cmd.extend(['--chunk-size', '7000', '--overlap', '100'])
        subprocess.run(cmd, check=True)
        details['summary'] = str(summary_path)
    return details


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Помощник Moodle/BBB для разрешённых записей')
    sub = parser.add_subparsers(dest='command', required=True)
    link = sub.add_parser('check-link', help='Проверить прямую ссылку BBB без сетевого запроса')
    link.add_argument('--url', required=True)
    pr = sub.add_parser('process', help='Расшифровать и законспектировать уже скачанный MP4/TXT')
    pr.add_argument('--input', type=Path, required=True)
    pr.add_argument('--output-dir', type=Path)
    pr.add_argument('--backend', choices=('faster-whisper', 'upstream'), default='faster-whisper')
    pr.add_argument('--model-dir', type=Path)
    pr.add_argument('--repo-dir', type=Path)
    pr.add_argument('--ollama-model', default='qwen3:4b-instruct')
    pr.add_argument('--ollama-url', default='http://127.0.0.1:11434')
    pr.add_argument('--transcribe-script', type=Path, help=argparse.SUPPRESS)
    pr.add_argument('--summary-script', type=Path, help=argparse.SUPPRESS)
    pr.add_argument('--skip-summary', action='store_true')
    pr.add_argument('--fast', action='store_true', help='Speed settings for transcription and summary')
    pr.add_argument('--resume', action='store_true', help='Reuse completed transcript and summary')
    pr.add_argument('--overwrite', action='store_true', help='Explicitly replace existing results')
    pr.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    try:
        result = playback_details(args.url) if args.command == 'check-link' else process(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f'ОШИБКА: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

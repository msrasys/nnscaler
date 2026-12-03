#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Run pytest test cases in queued batches, without pytest-xdist.

Usage:
    python utility/parallel_pytest.py -j 4
    python utility/parallel_pytest.py -j 2 --batch-size 5 tests/cli
    python utility/parallel_pytest.py -j 4 --coverage
    python utility/parallel_pytest.py -j 4 --coverage-file coverage.txt
    python utility/parallel_pytest.py -j 8 --retries 3

Recommended arguments for this repo:
    -j 8 --batch-size 8 --retries 1

Each batch has its own pytest process, working directory, MASTER_PORT and log.
All workers see the existing CUDA_VISIBLE_DEVICES; GPUs are not partitioned.
Failed batches are retried up to three times, with fresh ports and attempt logs.
Each batch also gets a private HOME seeded from ``~/.cache/nnscaler/autodist`` so that
concurrent batches never read or write the same autodist profile cache files.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
import errno
import io
import os
from pathlib import Path
import random
import shutil
import signal
import site
import socket
import subprocess
import sys
import tempfile
import threading
import time


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError('must be a nonnegative integer')
    return number


def available_port(used_ports):
    # TCPStore ports must not compete with automatically allocated client ports.
    ephemeral_start = int(Path('/proc/sys/net/ipv4/ip_local_port_range').read_text().split()[0])
    candidates = list(range(1024, ephemeral_start))
    random.SystemRandom().shuffle(candidates)
    for port in candidates:
        if port in used_ports:
            continue
        with socket.socket() as sock:
            try:
                sock.bind(('', port))
            except OSError as error:
                if error.errno == errno.EADDRINUSE:
                    continue
                raise
            used_ports.add(port)
            return port
    raise RuntimeError('No free MASTER_PORT below the system ephemeral port range')


class Collector:
    def pytest_collection_finish(self, session):
        # Absolute paths also work when selectors point outside the repository.
        self.nodeids = []
        for item in session.items:
            _, separator, name = item.nodeid.partition('::')
            self.nodeids.append(f'{item.path}{separator}{name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-j', '--workers', type=positive_int, default=4)
    parser.add_argument('--batch-size', type=positive_int, default=10)
    parser.add_argument('--retries', type=nonnegative_int, default=3, help='retries after a failed batch (default: 3; 0 disables retries)')
    parser.add_argument('--batch-timeout', type=positive_int, default=1800, metavar='SECONDS',
                        help='kill a batch running longer than this and count it as failed (default: 1800)')
    parser.add_argument('--coverage', action='store_true', help='print combined coverage to the terminal')
    parser.add_argument('--coverage-file', type=Path, help='save combined coverage as text to this file (enables coverage)')
    parser.add_argument('--log-dir', type=Path)
    parser.add_argument('--shared-home', action='store_true',
                        help='do not isolate HOME per batch (only for reproducing autodist profile cache races)')
    parser.add_argument('paths', nargs='*', default=['tests'], help='pytest file, directory or node ID selectors')
    args = parser.parse_args()
    args.coverage = args.coverage or args.coverage_file is not None
    coverage_file = args.coverage_file.resolve() if args.coverage_file else None
    log_dir = args.log_dir.resolve() if args.log_dir else Path(tempfile.mkdtemp(prefix='nnscaler-pytest-'))
    log_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parents[1]
    os.chdir(repo_root)
    sys.path.insert(0, str(repo_root))
    # Tests invoking bare `python` must use the runner's interpreter as well.
    os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get('PATH', '')
    print(f'Logs: {log_dir}', flush=True)

    used_ports = set()
    os.environ['MASTER_PORT'] = str(available_port(used_ports))
    import pytest

    if args.coverage:
        import coverage
        import pytest_cov

        print(f'Coverage {coverage.__version__}, pytest-cov {pytest_cov.__version__}', flush=True)
        coverage_dir = Path(tempfile.mkdtemp(prefix='coverage-', dir=log_dir))

    collector = Collector()
    collection_log = log_dir / 'collection.log'
    with collection_log.open('w') as output, redirect_stdout(output), redirect_stderr(output):
        result = pytest.main(['--collect-only', '-q', *args.paths], plugins=[collector])
    if result:
        print(f'Collection failed (exit {result}); see {collection_log}', file=sys.stderr)
        return int(result)

    batches = [
        collector.nodeids[start:start + args.batch_size]
        for start in range(0, len(collector.nodeids), args.batch_size)
    ]
    print(f'{len(collector.nodeids)} tests, {len(batches)} batches, {args.workers} workers', flush=True)
    processes = {}
    lock = threading.Lock()
    stopping = threading.Event()

    def kill_process_group(process):
        # pytest, torchrun and its ranks share one session;
        # SIGTERM lets them clean up first.
        # Keep checking the process group even after pytest exits,
        # so lingering children holding GPU resources still receive SIGKILL.
        pgid = process.pid
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            process.wait()
            return
        deadline = time.monotonic() + 5
        while True:
            if process.poll() is None:
                try:
                    process.wait(timeout=min(0.1, max(0.0, deadline - time.monotonic())))
                except subprocess.TimeoutExpired:
                    pass
            if process.poll() is not None:
                try:
                    os.killpg(pgid, 0)
                except ProcessLookupError:
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(0.05, remaining))
            elif time.monotonic() >= deadline:
                break
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        kill_deadline = time.monotonic() + 2
        while time.monotonic() < kill_deadline:
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.05)

    def run_attempt(index, nodeids, attempt):
        name = f'batch-{index:04d}' + (f'-retry-{attempt}' if attempt else '')
        log = log_dir / f'{name}.log'
        # Capture only the pytest process's own Python-level output. Child processes
        # (torchrun ranks, autodist profiler workers) then write straight into the batch log,
        # so a child that dies leaves its traceback behind instead of vanishing with fd capture.
        command = [sys.executable, '-m', 'pytest', '-q', '-ra', '--tb=short', '--capture=sys', *nodeids]
        env = dict(os.environ)
        env['PYTHONPATH'] = str(repo_root) + os.pathsep + env.get('PYTHONPATH', '')
        if args.coverage:
            batch_coverage = coverage_dir / name
            batch_coverage.mkdir()
            env['COVERAGE_FILE'] = str(batch_coverage / '.coverage')
            command.extend(['--cov=nnscaler', '--cov-report=', '--cov-config', str(repo_root / 'pyproject.toml')])
        started = time.monotonic()
        with log.open('w') as output, tempfile.TemporaryDirectory(prefix=f'work-{index:04d}-', dir=log_dir) as work_dir:
            # autodist resolves its profile cache through HOME and rewrites the JSON files in place
            # after every profiling run; a profiler child in another batch that reads a half-written
            # file dies before reporting and leaves that batch blocked until the timeout.
            # A private HOME seeded from the real cache keeps batches isolated without losing hits.
            # The other caches are not shared state, so they keep pointing at their usual locations.
            if not args.shared_home:
                home = Path(work_dir) / 'home'
                autodist_cache = Path.home() / '.cache' / 'nnscaler' / 'autodist'
                if autodist_cache.is_dir():
                    shutil.copytree(autodist_cache, home / '.cache' / 'nnscaler' / 'autodist')
                home.mkdir(exist_ok=True)
                env['HOME'] = str(home)
                user_base = site.getuserbase()
                if user_base:
                    env.setdefault('PYTHONUSERBASE', user_base)
                env.setdefault('CUDA_CACHE_PATH', str(Path.home() / '.nv' / 'ComputeCache'))
                env.setdefault('TORCH_HOME', str(Path.home() / '.cache' / 'torch'))
                env.setdefault('TRITON_CACHE_DIR', str(Path.home() / '.triton'))
            with lock:
                if stopping.is_set():
                    return 130
                # Allocate only when this batch starts, not while it is queued.
                port = available_port(used_ports)
                env['MASTER_PORT'] = str(port)
                output.write(f'MASTER_PORT={port}\nCommand: {command!r}\n')
                output.flush()
                process = subprocess.Popen(
                    command, stdout=output, stderr=subprocess.STDOUT,
                    env=env, cwd=work_dir, start_new_session=True,
                )
                processes[index] = process
            try:
                status = process.wait(timeout=args.batch_timeout)
            except subprocess.TimeoutExpired:
                # A hung rank or profiler subprocess would otherwise block the whole run.
                kill_process_group(process)
                status = 'timeout'
                output.write(f'\nBatch killed after {args.batch_timeout}s timeout.\n')
            finally:
                # Also tear down the process group when pytest exits on its own,
                # so children outliving a crashed pytest cannot linger into retries.
                kill_process_group(process)
                with lock:
                    del processes[index]
        print(
            f'[{index}/{len(batches)}] attempt={attempt + 1} exit={status} tests={len(nodeids)} '
            f'port={port} time={time.monotonic() - started:.1f}s log={log}',
            flush=True,
        )
        return status

    def run_batch(index, nodeids):
        for attempt in range(args.retries + 1):
            status = run_attempt(index, nodeids, attempt)
            if status == 0 or stopping.is_set():
                return status
            if attempt < args.retries:
                print(
                    f'[{index}/{len(batches)}] Retrying failed batch '
                    f'({attempt + 1}/{args.retries})',
                    flush=True,
                )
        return status

    class _Terminated(BaseException):
        pass

    terminated = False

    def handle_sigterm(_signum, _frame):
        nonlocal terminated
        if not terminated:
            terminated = True
            raise _Terminated()

    previous_sigterm = signal.signal(signal.SIGTERM, handle_sigterm)
    executor = ThreadPoolExecutor(max_workers=args.workers)
    futures = []
    failed = 0
    try:
        for index, batch in enumerate(batches, 1):
            futures.append(executor.submit(run_batch, index, batch))
        for future in as_completed(futures):
            if future.result() != 0:
                failed += 1
    except KeyboardInterrupt:
        print('Interrupted; stopping pytest processes and distributed ranks.', file=sys.stderr)
        return 130
    except _Terminated:
        print('Terminated; stopping pytest processes and distributed ranks.', file=sys.stderr)
        return 128 + signal.SIGTERM
    finally:
        terminated = True
        stopping.set()
        for future in futures:
            future.cancel()
        with lock:
            active = list(processes.values())
        for process in active:
            kill_process_group(process)
        executor.shutdown(wait=True, cancel_futures=True)
        signal.signal(signal.SIGTERM, previous_sigterm)

    print(f'Finished: {len(batches) - failed} passed batches, {failed} failed batches. Logs: {log_dir}')
    if args.coverage:
        combined = coverage.Coverage(
            data_file=str(coverage_dir / '.coverage'), config_file=str(repo_root / 'pyproject.toml'),
        )
        combined.combine(
            data_paths=[str(path) for path in sorted(coverage_dir.glob('batch-*/.coverage*'))],
            strict=True, keep=True,
        )
        combined.save()
        # Relative run exclusions may not match inside isolated batch directories.
        omit = (combined.get_option('run:omit') or []) + (combined.get_option('report:omit') or [])
        output = io.StringIO()
        combined.report(file=output, show_missing=False, omit=omit)
        report = output.getvalue()
        print(report, end='')
        if coverage_file:
            coverage_file.parent.mkdir(parents=True, exist_ok=True)
            coverage_file.write_text(report)
            print(f'Coverage report: {coverage_file}')
    return 1 if failed else 0


if __name__ == '__main__':
    started = time.monotonic()
    try:
        sys.exit(main())
    finally:
        print(f'Total time: {time.monotonic() - started:.1f}s', flush=True)

"""Bounded background JSONL logging; wall times use the local timezone with its UTC offset."""

from datetime import datetime
import json
import queue
import threading


def wall_time(timestamp):
    # astimezone() attaches the local offset (DST-aware), so values stay unambiguous.
    return (datetime.fromtimestamp(timestamp).astimezone().isoformat(timespec="milliseconds")
            if timestamp is not None else None)


def format_record(record, step, action_observation_index):
    row = {key: value for key, value in record.items() if not key.endswith("_monotonic")}
    row.update(step=step, executed_action_observation_index=action_observation_index,
               log_timezone=datetime.now().astimezone().isoformat()[-6:])
    for key, value in list(row.items()):
        if key.endswith("_at_unix"):
            row[key[:-5]] = wall_time(value)
    timestamp = row.get("response_received_at_unix")
    if timestamp is None:
        timestamp = row.get("inference_finished_at_unix")
    if timestamp is None:
        timestamp = row.get("event_finished_at_unix", row.get("timestamp"))
    row.update(timestamp=timestamp, wall_time=wall_time(timestamp))
    return row


class StepLogger:
    """No file/console IO runs on the coordinator or input worker.

    A full queue or failed writer stops evaluation instead of silently losing
    steps or letting an unlimited backlog of screenshots accumulate.
    """

    def __init__(self, fout, *, capacity=64, close_timeout=5, console_enabled=True):
        self.fout = fout
        self.queue = queue.Queue(maxsize=capacity)
        self.console = queue.Queue(maxsize=16)
        self.closing = threading.Event()
        self.error = None
        self.close_timeout = close_timeout
        self.console_enabled = console_enabled
        self.thread = threading.Thread(target=self._write, name="evaluation-log", daemon=True)
        self.console_thread = threading.Thread(target=self._print, name="evaluation-console", daemon=True)
        self.thread.start()
        self.console_thread.start()

    def check(self):
        if self.error is not None:
            raise RuntimeError(f"Execution log writer failed: {self.error}") from self.error

    def submit(self, record, step, action_observation_index):
        self.check()
        if self.closing.is_set():
            raise RuntimeError("Execution log writer is closed")
        try:
            self.queue.put_nowait((record, step, action_observation_index))
        except queue.Full as exc:
            raise RuntimeError("Execution log queue is full; stopping before records are lost") from exc

    def _write(self):
        try:
            while not self.closing.is_set() or not self.queue.empty():
                try:
                    args = self.queue.get(timeout=0.02)
                except queue.Empty:
                    continue
                row = format_record(*args)
                self.fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                self.fout.flush()
                if not self.console_enabled:
                    continue
                try:
                    self.console.put_nowait(row)
                except queue.Full:
                    pass  # Console progress is optional; the JSONL is complete.
        except Exception as exc:
            self.error = exc

    def _print(self):
        while self.thread.is_alive() or not self.console.empty():
            try:
                row = self.console.get(timeout=0.02)
            except queue.Empty:
                continue
            try:
                print(f"[{row['wall_time']}] Step: {row['step']}, "
                      f"reasoning={row.get('reasoning_emitted', False)}, "
                      f"status={row.get('action_status', row.get('inference_status', 'recorded'))}, "
                      f"Thought: {row.get('thought', '')}"
                      f", Action: {row.get('action_string', row.get('action', []))}"
                      f"{', Error: ' + str(row['error']) if 'error' in row else ''}", flush=True)
            except Exception:
                return  # A closed console must not discard execution records.

    def close(self):
        self.closing.set()
        self.thread.join(timeout=self.close_timeout)
        if self.thread.is_alive():
            raise RuntimeError("Execution log writer did not finish within the shutdown timeout")
        self.check()

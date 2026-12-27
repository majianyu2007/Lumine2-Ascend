"""Real-time evaluation: send a fresh frame once the reply and action are complete."""

from collections import deque
from dataclasses import dataclass
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import time

from lumine2_client.step_log import StepLogger
from lumine2_client.cli import run_evaluation


RETRY_BACKOFF_SECONDS = 0.25
MAX_RETRY_BACKOFF_SECONDS = 2.0
INVALID_ACTION_RESET_THRESHOLD = 5
INPUT_HANDOFF_GRACE_SECONDS = 0.100


@dataclass
class RetryBackoff:
    delay: float = 0.0
    deadline: float = 0.0

    def defer(self):
        self.delay = min(max(RETRY_BACKOFF_SECONDS, self.delay * 2), MAX_RETRY_BACKOFF_SECONDS)
        self.deadline = time.perf_counter() + self.delay
        return self.delay

    def reset(self):
        self.delay = self.deadline = 0.0

    def remaining(self):
        return max(0.0, self.deadline - time.perf_counter())


def _execute_batch(game, action, timing, release_keys, next_response=None, *, continuity=None,
                   next_requested_at=0.0, predicted_latency=0.0):
    def successor_ready():
        game._check_realtime_input()
        # While the next batch is still being inferred, release_keys (movement,
        # from config.json) stop at the boundary. Other held inputs may bridge a
        # short inference delay, without replaying mouse movement or actions.
        if next_response is not None and not next_response.done():
            game._release_keys(game.active_keys & release_keys)
            if game.active_keys:
                started = time.perf_counter()
                deadline = started + INPUT_HANDOFF_GRACE_SECONDS
                try:
                    while not next_response.done():
                        game._check_realtime_input()
                        remaining = deadline - time.perf_counter()
                        if remaining <= 0:
                            return False
                        wait((next_response,), timeout=min(0.005, remaining))
                    game._check_realtime_input()
                finally:
                    timing["action_input_grace_ms"] = (time.perf_counter() - started) * 1000
        # Inspect the immutable inference result at the action boundary. A
        # merely submitted request (or a failed/empty reply) cannot hold keys.
        if next_response is None or not next_response.done() or next_response.cancelled():
            return False
        if next_response.exception() is not None:
            return False
        _, next_action, record = next_response.result()
        return bool(next_action) and "error" not in record and not game.stop_event.is_set()

    batch_finished_at = None

    def batch_completed():
        nonlocal batch_finished_at
        batch_finished_at = time.monotonic()
        finished = time.perf_counter()
        duration_ms = (finished - timing["action_started_monotonic"]) * 1000
        timing.update(action_slices_finished_at_unix=time.time(), action_slices_finished_monotonic=finished,
                      action_slices_duration_ms=duration_ms,
                      action_overrun_ms=max(0.0, duration_ms - timing["action_target_duration_ms"]))

    handoff = successor_ready
    on_slice = None
    if continuity is not None:
        focus = game.continuity_focus()
        observation = game.continuity_observation(continuity.settings.visual_feedback)
        trace = {"model_frames": action, "executed_frames": [], "extension": None,
                 "predicted_latency_ms": predicted_latency * 1000,
                 "next_request_monotonic": next_requested_at if next_response is not None else None,
                 "observation_monotonic": observation.captured_at if observation is not None else None,
                 "reason": "action_interrupted"}
        timing["action_continuity"] = trace
        on_slice = trace["executed_frames"].append

        def adaptive_handoff():
            return continuity.handoff(game, action, next_response, next_requested_at, predicted_latency,
                                      focus, observation, trace, batch_finished_at=batch_finished_at)

        handoff = adaptive_handoff

    timing.update(action_started_at_unix=time.time(), action_started_monotonic=time.perf_counter(),
                  action_target_duration_ms=len(action) * game.action_duration * 1000)
    try:
        game.step(action, keep_inputs=handoff, on_slice=on_slice, on_batch_complete=batch_completed)
    finally:
        timing.update(action_finished_at_unix=time.time(), action_finished_monotonic=time.perf_counter())


def run_loop(game, model_client, args, fout, *, system_prompt):
    from lumine2_client.env.action_continuity import ActionContinuity, ContinuitySettings, LatencyEstimate
    from lumine2_client.env.mouse_guard import UserMouseGuard
    from lumine2_client.model.action_protocol import parse_output
    from lumine2_client.model.inference import infer_action, error_details, process_frame, cancelled_record

    instruction = args.instruction
    user_mouse_pause_secs = max(0.0, float(getattr(args, "user_mouse_pause_ms", 0.0)) / 1000.0)
    settings = getattr(args, "action_continuity", ContinuitySettings())
    continuity = ActionContinuity(settings, args.action_profile) if settings.mode == "adaptive" else None
    latency = LatencyEstimate() if continuity is not None else None
    requested_at = 0.0

    inference_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="general-game-inference")
    action_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="general-game-action")
    logger = StepLogger(fout)
    pending = executing = queued = None
    active_record = None
    active_timing = {}
    records = deque()
    observations = {}
    requests = 0
    invalid_actions = 0
    recovery_record = None
    retry = RetryBackoff()
    started = time.perf_counter()

    def flush_records():
        # Preserve observation order for history/video readers, including an
        # inference error received before the preceding action finishes.
        while records and records[0]["action_status"] not in {"queued", "executing"}:
            if records[0].get("context_recovery_status") in {"pending", "retrying"}:
                break
            record = records[0]
            action_index = (record["observation_index"]
                            if "action_started_elapsed_ms" in record else None)
            logger.submit(record, record["observation_index"] + 1, action_index)
            records.popleft()

    def submit_observation():
        nonlocal requests, requested_at
        game._check_stop()
        obs, metadata = game.observe()
        if continuity is not None:
            requested_at = time.monotonic()
        observations[requests] = dict(metadata, request_queued_at_unix=time.time(), instruction=instruction)
        future = inference_executor.submit(
            infer_action, model_client, obs,
            instruction, {"role": "system", "content": system_prompt},
            requests, process_frame, parse_output,
        )
        requests += 1
        return future

    def collect_action():
        try:
            executing.result()
        except BaseException as exc:
            active_record.update(action_status="interrupted",
                                 action_error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            active_record.update(active_timing)
            if "action_started_monotonic" in active_timing:
                active_record["action_started_elapsed_ms"] = (active_timing["action_started_monotonic"] - started) * 1000
            if "action_slices_finished_monotonic" in active_timing:
                active_record["action_slices_finished_elapsed_ms"] = (
                    active_timing["action_slices_finished_monotonic"] - started) * 1000
            if "action_finished_monotonic" in active_timing:
                active_record["action_finished_elapsed_ms"] = (active_timing["action_finished_monotonic"] - started) * 1000
        active_record.update(action_status="executed",
                             action_completed_at_unix=active_timing["action_finished_at_unix"],
                             action_completed_elapsed_ms=active_record["action_finished_elapsed_ms"])

    def collect_response(future):
        thought, action, record = future.result()
        received_at = record.get("response_received_monotonic")
        if received_at is None:
            received_at = record["inference_finished_monotonic"]
        record.update(observations.pop(record["observation_index"], {}))
        if latency is not None and action and "error" not in record:
            latency.observe(record.get("inference_latency_ms", 0.0) / 1000,
                            reasoning_emitted=record.get("reasoning_emitted", False))
        record.update(
            response_elapsed_ms=(received_at - started) * 1000,
            action_status="inference_error" if "error" in record else "empty_action",
        )
        records.append(record)
        return thought, action, record

    try:
        model_client.reset()
        game.reset()
        with UserMouseGuard(pause_seconds=user_mouse_pause_secs) as mouse_guard:
            mouse_paused = False
            pending = submit_observation()
            while True:
                game._check_stop()
                logger.check()
                if mouse_guard.is_paused():
                    if not mouse_paused:
                        mouse_paused = True
                        pause_ms = int(round(user_mouse_pause_secs * 1000))
                        print(f"[Paused: user mouse takeover ({pause_ms}ms idle wait)] "
                              "Releasing inputs until clear...", flush=True)
                    if executing is not None:
                        wait((executing,), timeout=0.3)
                        if executing.done():
                            collect_action()
                            executing = None
                            active_record = None
                    if executing is None:
                        game._execute_no_op_action()
                    if queued is not None:
                        _, qrec = queued
                        qrec["action_status"] = "discarded"
                        queued = None
                    if pending is not None and pending.done():
                        _, _, prec = collect_response(pending)
                        prec["action_status"] = "discarded"
                        pending = None
                    flush_records()
                    game._wait(0.02)
                    continue
                elif mouse_paused:
                    mouse_paused = False
                    print("[Resumed] User mouse idle; resuming control.", flush=True)

                if executing is not None and executing.done():
                    collect_action()
                    executing = None
                    active_record = None

                if pending is not None and pending.done():
                    _, action, record = collect_response(pending)
                    pending = None
                    # A failed request must not insert a timed six-frame empty action.
                    if "error" not in record and action:
                        invalid_actions = 0
                        retry.reset()
                        record["action_status"] = "queued"
                        queued = (action, record)
                    else:
                        invalid_output = ("error" not in record or
                                          (record.get("error_phase") == "parse"
                                           and record.get("retryable", False)))
                        # Retry recoverable failures until stopped or the request
                        # limit is reached; permanent errors still fail fast.
                        if not record.get("retryable", True):
                            raise RuntimeError(f"Inference stopped for a non-retryable error: "
                                               f"{record.get('error', 'Model returned no action frames')}")
                        if invalid_output:
                            invalid_actions += 1
                            record["consecutive_invalid_actions"] = invalid_actions
                            if invalid_actions >= INVALID_ACTION_RESET_THRESHOLD:
                                recovery_record = record
                                record.update(context_recovery_status="pending",
                                              context_recovery_attempts=[])
                        record["retry_delay_seconds"] = retry.defer()
                        failure_kind = "invalid model action" if invalid_output else "inference request failed"
                        print(f"Observation {record['observation_index']}: {failure_kind}; "
                              f"discarding and retrying in {retry.delay:g}s: "
                              f"{record.get('error', 'Model returned no action frames')}", flush=True)

                if pending is None and executing is None:
                    # An early reply waits for the current batch to finish. A late
                    # reply ends the idle wait immediately. In both cases sample
                    # NOW, before dispatching the returned action, not at reply
                    # arrival or batch completion if the other is still pending.
                    if (args.max_steps == 0 or requests < args.max_steps) and retry.remaining() == 0:
                        if recovery_record is not None:
                            # Both workers are idle; no request or action can race
                            # the server reset. Capture a new frame only afterwards.
                            game._execute_no_op_action()
                            attempt = {"started_at_unix": time.time()}
                            recovery_record["context_recovery_attempts"].append(attempt)
                            print("Repeated invalid actions; clearing model history and KV cache.", flush=True)
                            try:
                                model_client.reset_context()
                            except Exception as exc:
                                details = error_details(exc, "request")
                                attempt.update(error=str(exc), **details)
                                recovery_record["context_recovery_status"] = (
                                    "retrying" if details["retryable"] else "failed")
                                if not details["retryable"]:
                                    raise
                                retry.defer()
                                print(f"Model context reset failed; retrying in {retry.delay:g}s: {exc}", flush=True)
                            else:
                                recovery_record["context_recovery_status"] = "completed"
                                recovery_record = None
                                invalid_actions = 0
                                instruction = args.instruction
                                retry.reset()
                                print("Model context reset; capturing a new frame and continuing.", flush=True)
                            finally:
                                attempt["finished_at_unix"] = time.time()
                        if recovery_record is None:
                            pending = submit_observation()

                if executing is None and queued is not None:
                    action, active_record = queued
                    queued = None
                    game._check_stop()
                    active_timing = {}
                    handoff = {} if latency is None else dict(continuity=continuity, next_requested_at=requested_at,
                                                             predicted_latency=latency.seconds)
                    executing = action_executor.submit(_execute_batch, game, action, active_timing,
                                                        args.handoff_release_keys, pending, **handoff)
                    active_record["action_status"] = "executing"

                flush_records()
                futures = [future for future in (pending, executing) if future is not None]
                if futures:
                    # Future completion wakes this immediately; the timeout only
                    # bounds stop checks while both workers are still busy.
                    wait(futures, timeout=0.02, return_when=FIRST_COMPLETED)
                elif args.max_steps and requests >= args.max_steps:
                    break
                else:
                    # Only consecutive inference failures take this backoff path.
                    # A normal late response still hands off immediately.
                    game._wait(min(0.02, retry.remaining()))
    finally:
        if recovery_record is not None and recovery_record.get("context_recovery_status") in {"pending", "retrying"}:
            recovery_record["context_recovery_status"] = "cancelled"
        # Both workers share this event. Never release keys on the coordinator
        # while the action worker can still press them.
        game.stop_event.set()
        if pending is not None:
            pending.cancel()
        action_executor.shutdown(wait=True, cancel_futures=True)
        if active_record is not None and active_record["action_status"] == "executing":
            # Stop can race with a successfully completed batch. Read its real
            # outcome after the input worker has drained instead of guessing.
            try:
                collect_action()
            except BaseException:
                pass  # Status/error are logged; preserve the original exit.
        try:
            try:
                game._execute_no_op_action()
            finally:
                inference_executor.shutdown(wait=True, cancel_futures=True)
                if pending is not None and not pending.cancelled() and pending.exception() is None:
                    # Retain an already-completed late reply without executing it.
                    _, action, record = collect_response(pending)
                    if action and "error" not in record:
                        record["action_status"] = "discarded"
                elif pending is not None:
                    # An interrupted HTTP wait is still a requested step. Keep
                    # its identity and known times without inventing a reply.
                    index = requests - 1
                    record = cancelled_record(
                        model_client, index, observations.pop(index, {}),
                        cancelled=pending.cancelled())
                    records.append(record)
                for record in records:
                    if record["action_status"] == "queued":
                        record["action_status"] = "discarded"
                flush_records()
        finally:
            logger.close()


def main(argv=None):
    run_evaluation(run_loop, argv)


if __name__ == "__main__":
    main()

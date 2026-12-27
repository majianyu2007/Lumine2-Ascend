"""Command line, prompt loading, and startup for the evaluation loop."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import sys
import threading

from lumine2_client.config import CONFIG_PATH, apply_config
from lumine2_client.env.stop_hotkey import StopController
from lumine2_client.model.action_protocol import ACTION_FPS, OBS_FPS
from lumine2_client.model.frame_size import DEFAULT_FRAME_SIZE, parse_frame_size
from lumine2_client.model.interruptible import InterruptibleModel
from lumine2_client.paths import PROMPT_ROOT


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Manually open a game and run real-time evaluation. Press Ctrl+F12 to stop.")
    parser.add_argument("--instruction",
                        help="Task instruction; overrides games.<game>.instruction and "
                             "default_instruction in config.json")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--process-name",
                        help="Running game executable name, e.g. GTA5.exe (used to focus the game window); "
                             "overrides games.<game>.process_name in config.json")
    target.add_argument("--window-id", type=window_id,
                        help="Handle of the open game window to focus and control: an HWND on Windows, "
                             "an X11 window id on Linux (decimal or 0x hex); process_name in "
                             "config.json is ignored")
    parser.add_argument("--game", help="Prompt name in prompts/games/; omit to choose interactively")
    parser.add_argument("--start-delay", type=float, default=5,
                        help="Seconds before focusing/controlling the game (default: %(default)s)")
    parser.add_argument("--monitor-index", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0, help="0 runs until Ctrl+F12")
    parser.add_argument("--frame-size", default=None,
                        help="Max model input resolution WxH (e.g. 1280x720, 960x540, 864x480, 640x360, or auto; capped at 1920x1080; overrides LUMINE_FRAME_SIZE, default: 1280x720)")
    parser.add_argument("--no-crop-window", action="store_true",
                        help="Capture the full monitor instead of cropping to the focused game window")
    parser.add_argument("--user-mouse-pause-ms", type=float, default=0.0,
                        help="Pause agent for N ms after physical user mouse input (0 disables; try 750 when enabling; default: %(default)s)")
    parser.add_argument("--execution-data-path", type=Path)
    parser.add_argument("--config", type=Path,
                        help=f"JSON config file (default: {CONFIG_PATH.name} in the client directory)")
    parser.add_argument("--model-api-url", metavar="URL",
                        help="Use a compatible model service for this run; overrides MODEL_API_URL and MODEL_BASE_URL")
    parser.add_argument("--stop-on-stdin-close", action="store_true",
                        help="Stop as soon as standard input closes, so that a program which started "
                             "the client (a launcher) can stop it on any system; requires --game")
    args = parser.parse_args(argv)
    if args.stop_on_stdin_close:
        try:
            args.stop_descriptor = sys.stdin.fileno()
        except (AttributeError, OSError, ValueError):
            parser.error("--stop-on-stdin-close needs an open standard input")
        if args.game is None:
            parser.error("--stop-on-stdin-close needs --game")
    if args.model_api_url is not None:
        from lumine2_client.model.client import normalize_endpoint

        try:
            args.model_api_url = normalize_endpoint(args.model_api_url)
        except ValueError as exc:
            parser.error(f"--model-api-url: {exc}")
    if args.process_name is not None:
        args.process_name = args.process_name.strip()
        if not args.process_name:
            parser.error("--process-name must not be empty")
    if args.instruction is not None and not args.instruction.strip():
        parser.error("--instruction must not be empty")
    if not 0 <= args.start_delay < float("inf"):
        parser.error("--start-delay must be finite and >= 0")
    if not 0 <= args.user_mouse_pause_ms < float("inf"):
        parser.error("--user-mouse-pause-ms must be finite and >= 0")
    if args.monitor_index < 1 or args.max_steps < 0:
        parser.error("--monitor-index must be >= 1 and --max-steps must be >= 0")
    args.frame_size = args.frame_size or os.environ.get("LUMINE_FRAME_SIZE") or DEFAULT_FRAME_SIZE
    try:
        parse_frame_size(args.frame_size)
    except ValueError as exc:
        parser.error(f"--frame-size: {exc}")
    return args


def window_id(text):
    """Parse a window handle given in decimal or 0x hexadecimal notation."""
    try:
        value = int(text, 0)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a window id: {text!r}") from None
    if value <= 0:
        raise argparse.ArgumentTypeError("a window id must be positive")
    return value


def stop_when_closed(descriptor, stop_event):
    """Set the stop event once the input behind this file descriptor ends.

    The process that started the client holds the other end. It stops the
    client by closing it, and the client also stops if that process dies.
    The descriptor is read directly: a daemon thread left waiting inside
    sys.stdin would abort the interpreter when the client exits on its own.
    """
    def watch():
        try:
            while os.read(descriptor, 4096):
                pass
        except OSError:
            pass  # a broken input is a closed one
        stop_event.set()

    threading.Thread(target=watch, name="general-game-stop-stream", daemon=True).start()


# prompts/games/<game>.txt holds everything up to the mode section and is shared by
# both modes; prompts/modes/<mode>[.en].txt supplies the mode-specific ending.
# Games whose name ends in "_en" (or "-en") use the English mode endings.
GAME_ROOT = PROMPT_ROOT / "games"
MODE_ROOT = PROMPT_ROOT / "modes"


def prompt_language(game):
    """Prompt language: "en" for games named "*_en" (or "*-en"), otherwise "zh"."""
    return "en" if game.endswith(("_en", "-en")) else "zh"


def list_games():
    """Prompt names in prompts/games/, which are also the game names in config.json."""
    return sorted((path.stem for path in GAME_ROOT.glob("*.txt")), key=str.casefold)


def select_game(args, games):
    """Resolve --game, or ask for it, before connecting to the model server."""
    if not games:
        raise ValueError(f"No game prompts found in {GAME_ROOT}")
    if args.game is None:
        print(f"Select a game prompt ({GAME_ROOT}):", flush=True)
        for index, game in enumerate(games, 1):
            print(f"  {index}. {game}")
        while True:
            try:
                choice = input("Enter a game number or full game name: ").strip()
            except EOFError as exc:
                raise ValueError("Cannot choose interactively; pass --game with a prompt name.") from exc
            if choice in games:
                args.game = choice
                break
            if choice.isdecimal() and 1 <= int(choice) <= len(games):
                args.game = games[int(choice) - 1]
                break
            print("Invalid choice; enter a number or full game name from the list.", flush=True)
    if args.game not in games:
        raise ValueError(f"No prompt for game {args.game!r}; omit --game to list and choose one.")
    return args.game


def load_prompt(game, mode):
    """Join the shared game prompt with the ending for the server-selected mode."""
    game_path = GAME_ROOT / f"{game}.txt"
    suffix = "" if prompt_language(game) == "zh" else f".{prompt_language(game)}"
    mode_path = MODE_ROOT / f"{mode}{suffix}.txt"
    body = game_path.read_text(encoding="utf-8-sig").rstrip()
    if not body:
        raise ValueError(f"Empty system prompt: {game_path}")
    ending = mode_path.read_text(encoding="utf-8-sig").strip()
    print(f"Using game prompt ({mode} mode): {game_path} + {mode_path.name}", flush=True)
    return body + "\n\n" + ending


def build_system_prompt(template, instruction, history_rounds=None):
    """Fill the runtime placeholders of a complete system prompt template."""
    if "<instruction>" not in template:
        raise ValueError("System prompt template is missing the <instruction> placeholder")
    if "<history_rounds>" in template:
        if history_rounds is None:
            raise ValueError("Template contains <history_rounds>, but the server did not report reasoning_history_rounds")
        template = template.replace("<history_rounds>", str(history_rounds))
    return template.replace("<instruction>", instruction)


def run_evaluation(run_loop, argv=None):
    args = parse_args(argv)
    games = list_games()
    select_game(args, games)
    apply_config(args, games)
    print(f"Instruction: {args.instruction}", flush=True)
    print(f"Keys released at batch handoff: {', '.join(sorted(args.handoff_release_keys)) or '(none)'}", flush=True)
    from lumine2_client.env.game_env import CAPTURE_BEFORE_COUNTDOWN, GeneralGameEnv
    from lumine2_client.model.client import make_model_client
    from lumine2_client.model.inference import set_target_frame_size
    resolved_size = set_target_frame_size(args.frame_size)
    size_label = f"{resolved_size[0]}x{resolved_size[1]}" if resolved_size else "auto (capped at 1920x1080)"
    # Window cropping is implemented for Windows only; Linux captures the monitor.
    crop_to_window = not args.no_crop_window and sys.platform == "win32"
    print(f"Capture: {'game window crop' if crop_to_window else 'full monitor'} -> model input {size_label}", flush=True)
    save_path = args.execution_data_path or Path(
        f"execution_data/general_game_async_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Execution log: {save_path.resolve()}", flush=True)
    print("Press Ctrl+F12 to stop at any time (Ctrl+C also works).", flush=True)
    try:
        with StopController() as stop, make_model_client(endpoint=args.model_api_url) as client:
            if args.stop_on_stdin_close:
                stop_when_closed(args.stop_descriptor, stop.event)
            server_config = stop.call(client.check_server_config, log_path=save_path)
            prompt = load_prompt(args.game, client.mode)
            system_prompt = build_system_prompt(
                prompt, args.instruction, server_config.get("reasoning_history_rounds"))
            model = InterruptibleModel(client, stop)
            # Reset before the countdown so server setup cannot consume switch time.
            model.reset()

            def open_game():
                return GeneralGameEnv(obs_fps=OBS_FPS, action_fps=ACTION_FPS,
                                      monitor_index=args.monitor_index, stop_event=stop.event,
                                      process_name=args.process_name, window_id=args.window_id,
                                      crop_to_window=crop_to_window)

            # Linux asks for screen-sharing consent, which must not eat into the
            # countdown or cover the game; Windows starts capture afterwards.
            game = open_game() if CAPTURE_BEFORE_COUNTDOWN else None
            try:
                if args.window_id is not None:
                    print(f"Model ready; focusing game window {args.window_id:#x} in {args.start_delay:g}s.", flush=True)
                elif args.process_name:
                    print(f"Model ready; focusing game process {args.process_name} in {args.start_delay:g}s.", flush=True)
                else:
                    print(f"Model ready; switch to the open game within {args.start_delay:g}s.", flush=True)
                stop.wait(args.start_delay)
                if game is None:
                    game = open_game()
                with save_path.open("a", encoding="utf-8") as fout:
                    run_loop(game, model, args, fout, system_prompt=system_prompt)
            finally:
                if game is not None:
                    game.close()
    except KeyboardInterrupt:
        print("Stopped. Model-controlled keys and mouse buttons released.", flush=True)

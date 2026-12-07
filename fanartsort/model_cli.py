"""Command-line tools for managing and trying the image-recognition models.

Examples::

    python3 -m fanartsort.model_cli list
    python3 -m fanartsort.model_cli doctor
    python3 -m fanartsort.model_cli setup
    python3 -m fanartsort.model_cli download defaults
    python3 -m fanartsort.model_cli download clip-vit-b32
    python3 -m fanartsort.model_cli verify clip-vit-b32
    python3 -m fanartsort.model_cli embed fanart.jpg
    python3 -m fanartsort.model_cli similar a.jpg b.jpg
    python3 -m fanartsort.model_cli recommend fanart.jpg --root ~/Pictures/haikyuu

The app's suggestions panel uses the same catalog/store/inference modules.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import ml_env
from .core import find_folders, find_images
from .model_catalog import (
    MODEL_CATALOG,
    ModelSpec,
    default_embedder,
    get_model,
    human_size,
    embedder_models,
)
from .model_store import (
    DownloadCancelled,
    DownloadProgress,
    ModelStore,
    ModelStoreError,
    free_space,
)


def _store() -> ModelStore:
    return ModelStore()


def _select_models(words: list[str], *, default_all: bool = False) -> list[ModelSpec]:
    if not words:
        if default_all:
            return list(MODEL_CATALOG)
        raise ValueError("Specify at least one model id, or 'all'/'defaults'")

    selected: list[ModelSpec] = []
    seen: set[str] = set()

    def add(spec: ModelSpec) -> None:
        if spec.id not in seen:
            seen.add(spec.id)
            selected.append(spec)

    for word in words:
        if word == "all":
            for spec in MODEL_CATALOG:
                add(spec)
        elif word == "defaults":
            add(default_embedder())
        elif word == "embedders":
            for spec in embedder_models():
                add(spec)
        else:
            add(get_model(word))
    return selected


def _status(store: ModelStore, spec: ModelSpec) -> str:
    if store.is_installed(spec):
        return "installed"
    if any(
        store.part_path(spec, file).exists() for file in spec.files
    ):
        return "partial"
    return "missing"


def cmd_list(_args: argparse.Namespace) -> int:
    store = _store()
    print(f"Models directory: {store.root}")
    print()

    print("Embedders:")
    for spec in embedder_models():
        markers = []
        if spec.default:
            markers.append("default")
        if spec.experimental:
            markers.append("experimental")
        marker = f"  [{', '.join(markers)}]" if markers else ""
        cutoff = spec.data_cutoff or "not published"
        print(
            f"  {spec.id:<22} {spec.label:<24} "
            f"data: {cutoff:<13} {spec.size_label:>8}  "
            f"{_status(store, spec)}{marker}"
        )
        if spec.quality:
            print(f"  {'':<22} {spec.quality}")
    print()
    return 0


def _progress_printer():
    state = {"last": 0.0}

    def callback(progress: DownloadProgress) -> None:
        now = time.monotonic()
        if progress.fraction < 1.0 and now - state["last"] < 0.5:
            return
        state["last"] = now
        width = 28
        filled = int(progress.fraction * width)
        bar = "#" * filled + "." * (width - filled)
        line = (
            f"\r[{bar}] {progress.fraction:5.1%}  "
            f"{human_size(progress.overall_downloaded)}/"
            f"{human_size(progress.overall_total)}  "
            f"{progress.model.id} {progress.file_index + 1}/"
            f"{progress.file_count} {progress.file.path}"
        )
        print(line, end="", file=sys.stderr, flush=True)
        if progress.fraction >= 1.0:
            print(file=sys.stderr)

    return callback


def cmd_download(args: argparse.Namespace) -> int:
    store = _store()
    try:
        specs = _select_models(args.models)
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    pending = [spec for spec in specs if not store.is_installed(spec)]
    if not pending:
        failed = False
        for spec in specs:
            if args.verify:
                problems = store.verify(spec)
                if problems:
                    failed = True
                    print(
                        f"{spec.id}: verification failed", file=sys.stderr
                    )
                    for problem in problems:
                        print(f"  {problem}", file=sys.stderr)
                    print(
                        f"  remove it with: python3 -m fanartsort.model_cli "
                        f"remove {spec.id} -y",
                        file=sys.stderr,
                    )
                else:
                    print(f"{spec.id}: installed and verified")
            else:
                print(f"{spec.id}: already installed")
        return 1 if failed else 0

    need = sum(store.missing_bytes(spec) for spec in pending)
    free = free_space(store.root)
    print(
        f"Downloading {len(pending)} model(s), {human_size(need)} "
        f"into {store.root}"
    )
    print(f"Free space: {human_size(free)}")
    if free and need > free:
        print(
            "error: not enough free disk space "
            f"({human_size(need)} needed, {human_size(free)} free)",
            file=sys.stderr,
        )
        return 2

    callback = _progress_printer()
    try:
        for spec in pending:
            print(f"==> {spec.id} ({spec.label}, {spec.size_label})")
            store.ensure(spec, progress=callback)
    except KeyboardInterrupt:
        print(
            "\nCancelled. Partial files were kept and will resume next time.",
            file=sys.stderr,
        )
        return 130
    except DownloadCancelled as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 130
    except ModelStoreError as exc:
        print(f"\nerror: {exc}", file=sys.stderr)
        return 1

    for spec in pending:
        problems = store.verify(spec) if args.verify else []
        if problems:
            print(f"{spec.id}: verification failed", file=sys.stderr)
            for problem in problems:
                print(f"  {problem}", file=sys.stderr)
            return 1
        print(f"Installed {spec.id} -> {store.model_dir(spec)}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    store = _store()
    try:
        if args.models:
            specs = _select_models(args.models)
        else:
            specs = store.installed_models()
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not specs:
        print("No installed models to verify.")
        return 0

    failed = False
    for spec in specs:
        print(f"{spec.id}: verifying {spec.size_label} ...")
        problems = store.verify(spec)
        if problems:
            failed = True
            print(f"  FAILED ({len(problems)} problem(s))")
            for problem in problems:
                print(f"    {problem}")
        else:
            print("  OK")
    return 1 if failed else 0


def cmd_remove(args: argparse.Namespace) -> int:
    store = _store()
    try:
        specs = _select_models(args.models)
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for spec in specs:
        if not args.yes:
            if not sys.stdin.isatty():
                print(
                    "error: refusing to remove models without --yes "
                    "in a non-interactive session",
                    file=sys.stderr,
                )
                return 2
            answer = input(f"Remove {spec.id} ({spec.size_label})? [y/N] ")
            if answer.strip().lower() not in ("y", "yes"):
                print(f"{spec.id}: skipped")
                continue
        try:
            removed = store.remove(spec)
        except ModelStoreError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"{spec.id}: {'removed' if removed else 'not installed'}")
    return 0


def cmd_dir(_args: argparse.Namespace) -> int:
    print(_store().root)
    return 0


def _install_stage_printer(stream=None):
    if stream is None:
        stream = sys.stderr
    state = {"stage": None, "message": None}

    def callback(stage: ml_env.InstallStage) -> None:
        if stage.stage != state["stage"]:
            print(f"\n==> {stage.message}", file=stream, flush=True)
            state["stage"] = stage.stage
            state["message"] = stage.message
        elif stage.message != state["message"]:
            print(f"    {stage.message}", file=stream, flush=True)
            state["message"] = stage.message

    return callback


def _status_lines(
    status: ml_env.EnvironmentStatus, *, include_python: bool = True
) -> list[str]:
    lines: list[str] = []
    if include_python:
        lines.append(
            f"Python: {status.python} "
            f"({'.'.join(str(part) for part in status.version)})"
        )
    for dependency in ml_env.DEPENDENCIES:
        if dependency in status.missing:
            lines.append(f"  {dependency.module:<12} missing")
        else:
            version = status.versions.get(dependency.package, "unknown")
            lines.append(f"  {dependency.module:<12} {version}")
    if status.error:
        lines.append(f"  error: {status.error}")
    return lines


def cmd_setup(args: argparse.Namespace) -> int:
    env_dir = ml_env.default_env_dir()
    if (
        not args.dry_run
        and not args.force
        and ml_env.current_ready()
    ):
        print(
            "Image-recognition dependencies are already available in the "
            "current interpreter; no private environment is needed."
        )
        print("Use --force to create one anyway.")
        return 0

    try:
        status = ml_env.install(
            force=args.force,
            dry_run=args.dry_run,
            progress=_install_stage_printer(),
        )
    except ml_env.InstallCancelled:
        print(
            "\nCancelled. Partial files were kept and can be reused.",
            file=sys.stderr,
        )
        return 130
    except KeyboardInterrupt:
        print(
            "\nCancelled. Partial files were kept and can be reused.",
            file=sys.stderr,
        )
        return 130
    except ml_env.MlEnvError as exc:
        print(f"error: {exc}", file=sys.stderr)
        if not isinstance(exc, ml_env.MissingMlDependency):
            print(ml_env.install_hint(), file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - keep the CLI traceback-free
        ml_env.log(f"setup failed: {exc}")
        print(f"error: {exc}", file=sys.stderr)
        print(ml_env.install_hint(), file=sys.stderr)
        return 1

    if args.dry_run:
        print(f"Dry run only; nothing was installed. Environment: {env_dir}")
        return 0

    print(f"ML environment ready: {env_dir}")
    if status is not None:
        print(
            f"Python: {status.python} "
            f"({'.'.join(str(part) for part in status.version)})"
        )
        for line in _status_lines(status, include_python=False):
            print(f"  {line}")
    print()
    print(
        "Next: python3 -m fanartsort.model_cli download defaults"
    )
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    current = ml_env.probe()
    current_ready = ml_env.current_ready()
    env_dir = ml_env.default_env_dir()
    env = ml_env.env_status(env_dir)
    env_ready = ml_env.env_usable_for_host(env_dir, write_marker=False)

    if current_ready:
        recommendation = (
            "ML dependencies are available in the current interpreter; "
            "no private environment is needed."
        )
    elif env_ready:
        recommendation = (
            f"Image-recognition commands will use {ml_env.env_python(env_dir)}."
        )
    elif ml_env.auto_install_enabled():
        recommendation = (
            "Run this to prepare the private environment now, or let the "
            "app/CLI install it automatically on first use:\n"
            "  python3 -m fanartsort.model_cli setup"
        )
    else:
        recommendation = (
            "Automatic installation is disabled by "
            f"{ml_env.AUTO_VAR}=0.\n" + ml_env.install_hint()
        )

    ready = current_ready or env_ready
    if args.json:
        payload = {
            "platform": sys.platform,
            "distro": ml_env.distro_name(),
            "auto_install": ml_env.auto_install_enabled(),
            "current": {
                **current.to_dict(),
                "usable": current_ready,
            },
            "environment": {
                "path": str(env_dir),
                "python": str(ml_env.env_python(env_dir)),
                "ready": env_ready,
                "status": env.to_dict() if env is not None else None,
            },
            "ready": ready,
            "recommendation": recommendation,
        }
        print(json.dumps(payload, indent=2))
        return 0 if ready else 1

    print(f"Platform: {sys.platform}")
    distro = ml_env.distro_name()
    if distro:
        print(f"Distro: {distro}")
    auto = "enabled" if ml_env.auto_install_enabled() else "disabled"
    print(f"Auto-install: {auto}")
    print()
    print("Current interpreter:")
    for line in _status_lines(current):
        print(f"  {line}")
    if current.ready and not current_ready:
        print("  import check: failed")
    print()
    print(f"Managed ML environment: {env_dir}")
    if env is None:
        if env_dir.exists():
            print("  incomplete or not a virtual environment")
        else:
            print("  not created")
    elif env_ready:
        print(f"  ready ({ml_env.env_python(env_dir)})")
        for line in _status_lines(env):
            print(f"  {line}")
    else:
        print("  incomplete or stale")
        for line in _status_lines(env):
            print(f"  {line}")
    print()
    print(f"Log: {ml_env.log_path()}")
    print()
    print("Recommendation:")
    for line in recommendation.splitlines():
        print(f"  {line}")
    return 0 if ready else 1


def _load_embedder(args: argparse.Namespace, *, ensure: bool = False):
    from .inference import ImageEmbedder

    spec = get_model(args.model) if args.model else default_embedder()
    if spec.role != "embedder":
        raise ValueError(f"{spec.id} is not an embedder")
    store = _store()
    if ensure and not store.is_installed(spec):
        print(
            f"Downloading {spec.id} ({spec.size_label}) into {store.root}",
            file=sys.stderr,
        )
        store.ensure(spec, progress=_progress_printer())
    if not store.is_installed(spec):
        raise ModelStoreError(
            f"{spec.id} is not installed. Run: "
            f"python3 -m fanartsort.model_cli download {spec.id}"
        )
    return ImageEmbedder(
        store.model_dir(spec),
        spec,
        threads=args.threads,
    )


def _recommend_folders(args: argparse.Namespace, image: Path) -> list[Path]:
    if args.folder:
        return [Path(folder).expanduser() for folder in args.folder]
    root = Path(args.root).expanduser()
    return find_folders(root, exclude=image.parent)


def _snapshot_payload(snapshot) -> dict:
    return {
        "query": str(snapshot.query),
        "query_error": snapshot.query_error,
        "coverage": {
            "embedded": snapshot.coverage.embedded,
            "total": snapshot.coverage.total,
            "complete": snapshot.coverage.complete,
            "errors": list(snapshot.coverage.errors),
        },
        "matches": [
            {
                "folder": str(match.folder),
                "score": match.score,
                "best_image": (
                    str(match.best_image)
                    if match.best_image is not None
                    else None
                ),
                "best_score": match.best_score,
                "image_count": match.image_count,
            }
            for match in snapshot.matches
        ],
    }


def cmd_recommend(args: argparse.Namespace) -> int:
    from .embedding_cache import EmbeddingCache
    from .scanning import ScanEngine

    image = args.image.expanduser()
    if not image.is_file():
        print(f"error: not an image file: {image}", file=sys.stderr)
        return 2

    try:
        image = image.resolve()
        folders = _recommend_folders(args, image)
    except (KeyError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not folders:
        print("error: no destination folders to compare against", file=sys.stderr)
        return 2
    if args.top < 1:
        print("error: --top must be at least 1", file=sys.stderr)
        return 2
    if args.top_images < 1:
        print("error: --top-images must be at least 1", file=sys.stderr)
        return 2

    upcoming: list[Path] = []
    try:
        source_images = find_images(image.parent)
    except OSError:
        source_images = []
    if image in source_images:
        index = source_images.index(image)
        upcoming = source_images[index + 1 : index + 3]

    try:
        embedder = _load_embedder(args, ensure=True)
    except (KeyError, ModelStoreError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - keep the CLI traceback-free
        print(f"error: {exc}", file=sys.stderr)
        return 1

    state = {"last": -1}

    def progress(snapshot) -> None:
        coverage = snapshot.coverage
        if (
            coverage.total <= 0
            or coverage.complete
            or coverage.embedded == state["last"]
        ):
            return
        state["last"] = coverage.embedded
        print(
            f"\rScanning {coverage.embedded}/{coverage.total} images…",
            end="",
            file=sys.stderr,
            flush=True,
        )

    engine = ScanEngine(
        embedder,
        EmbeddingCache(),
        buffer_size=3,
        top_folders=args.top,
        top_images=args.top_images,
        on_update=progress,
    )

    try:
        engine.start(
            image,
            upcoming=upcoming,
            folders=folders,
            recursive=not args.no_recursive,
        )
        snapshot = engine.wait()
    except Exception as exc:  # noqa: BLE001 - keep the CLI traceback-free
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        embedder.close()

    if snapshot is None:
        print("error: scan produced no result", file=sys.stderr)
        return 1
    if state["last"] >= 0:
        print(file=sys.stderr)

    if args.json:
        payload = _snapshot_payload(snapshot)
        payload["model"] = embedder.spec.id
        print(json.dumps(payload, indent=2))

    if snapshot.query_error is not None:
        print(f"error: {snapshot.query_error}", file=sys.stderr)
        return 1

    if snapshot.coverage.errors:
        errors = snapshot.coverage.errors
        for error in errors[:20]:
            print(f"warning: {error}", file=sys.stderr)
        if len(errors) > 20:
            print(
                f"warning: {len(errors) - 20} more errors were not shown",
                file=sys.stderr,
            )
        if snapshot.coverage.embedded == 0:
            print(
                "error: no candidate images could be embedded",
                file=sys.stderr,
            )
            return 1

    if snapshot.coverage.embedded == 0:
        print("error: no destination images found", file=sys.stderr)
        return 1

    if args.json:
        return 0

    print(f"model: {embedder.spec.id}")
    print(f"query: {image}")
    print(
        f"scanned: {snapshot.coverage.embedded}/{snapshot.coverage.total} "
        f"images"
    )
    if snapshot.coverage.errors:
        print(f"errors: {len(snapshot.coverage.errors)}")
    if not snapshot.matches:
        print("No folder matches found.")
        return 0
    for position, match in enumerate(snapshot.matches, start=1):
        best = f" ({match.best_image.name})" if match.best_image else ""
        print(
            f"{position}. {match.folder.name}  "
            f"{match.score:.4f}{best}"
        )
    return 0


def cmd_embed(args: argparse.Namespace) -> int:
    try:
        embedder = _load_embedder(args)
        vector = embedder.embed(args.image)
    except (KeyError, ModelStoreError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(
            json.dumps(
                {
                    "model": embedder.spec.id,
                    "dim": int(vector.shape[0]),
                    "embedding": [float(value) for value in vector],
                }
            )
        )
    else:
        print(f"model: {embedder.spec.id}")
        print(f"dim: {vector.shape[0]}")
        print(f"norm: {float((vector @ vector) ** 0.5):.6f}")
    return 0


def cmd_similar(args: argparse.Namespace) -> int:
    try:
        embedder = _load_embedder(args)
        left, right = embedder.embed_many([args.left, args.right])
    except (KeyError, ModelStoreError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    from .inference import cosine_similarity

    similarity = cosine_similarity(left, right)
    if args.json:
        print(json.dumps({"model": embedder.spec.id, "cosine": similarity}))
    else:
        print(f"model: {embedder.spec.id}")
        print(f"cosine similarity: {similarity:.6f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m fanartsort.model_cli",
        description="Manage and try fanart-sort's image-recognition models.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="list models, sizes and install state")
    p_list.set_defaults(func=cmd_list)

    p_download = sub.add_parser("download", help="download models")
    p_download.add_argument(
        "models",
        nargs="+",
        help="model ids, or all / defaults / embedders",
    )
    p_download.add_argument(
        "--verify",
        action="store_true",
        help="hash every file after downloading",
    )
    p_download.set_defaults(func=cmd_download)

    p_verify = sub.add_parser("verify", help="check SHA-256 of installed files")
    p_verify.add_argument(
        "models", nargs="*", help="model ids (default: all installed)"
    )
    p_verify.set_defaults(func=cmd_verify)

    p_remove = sub.add_parser("remove", help="delete installed models")
    p_remove.add_argument("models", nargs="+", help="model ids")
    p_remove.add_argument("-y", "--yes", action="store_true")
    p_remove.set_defaults(func=cmd_remove)

    p_dir = sub.add_parser("dir", help="print the model cache directory")
    p_dir.set_defaults(func=cmd_dir)

    p_setup = sub.add_parser(
        "setup",
        aliases=["install-ml", "install-deps"],
        help="create the private image-recognition environment",
    )
    p_setup.add_argument(
        "--force",
        action="store_true",
        help="recreate the environment even if it is ready",
    )
    p_setup.add_argument(
        "--dry-run",
        action="store_true",
        help="show what would be installed without changing anything",
    )
    p_setup.set_defaults(func=cmd_setup)

    p_doctor = sub.add_parser(
        "doctor",
        aliases=["deps", "check"],
        help="show image-recognition dependency status",
    )
    p_doctor.add_argument("--json", action="store_true")
    p_doctor.set_defaults(func=cmd_doctor)

    p_recommend = sub.add_parser(
        "recommend", help="rank destination folders by image similarity"
    )
    p_recommend.add_argument("image", type=Path)
    target = p_recommend.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--root",
        type=Path,
        help="collection folder whose subfolders are destinations",
    )
    target.add_argument(
        "--folder",
        type=Path,
        action="append",
        help="destination folder to compare against (repeatable)",
    )
    p_recommend.add_argument(
        "--top", type=int, default=3, help="number of folders to report"
    )
    p_recommend.add_argument(
        "--top-images",
        type=int,
        default=10,
        help="number of closest images averaged per folder",
    )
    p_recommend.add_argument(
        "--no-recursive",
        action="store_true",
        help="only scan images directly inside each folder",
    )
    p_recommend.add_argument("--model", help="embedder model id")
    p_recommend.add_argument("--threads", type=int, help="ONNX CPU threads")
    p_recommend.add_argument("--json", action="store_true")
    p_recommend.set_defaults(func=cmd_recommend, needs_ml=True)

    p_embed = sub.add_parser("embed", help="embed one image")
    p_embed.add_argument("image", type=Path)
    p_embed.add_argument("--model", help="embedder model id")
    p_embed.add_argument("--threads", type=int)
    p_embed.add_argument("--json", action="store_true")
    p_embed.set_defaults(func=cmd_embed, needs_ml=True)

    p_similar = sub.add_parser("similar", help="cosine similarity of two images")
    p_similar.add_argument("left", type=Path)
    p_similar.add_argument("right", type=Path)
    p_similar.add_argument("--model", help="embedder model id")
    p_similar.add_argument("--threads", type=int)
    p_similar.add_argument("--json", action="store_true")
    p_similar.set_defaults(func=cmd_similar, needs_ml=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(raw)

    if getattr(args, "needs_ml", False):
        try:
            ml_env.ensure_ml(
                module="fanartsort.model_cli",
                argv=raw,
                auto=ml_env.auto_install_enabled(),
                progress=_install_stage_printer(),
            )
        except ml_env.InstallCancelled:
            print(
                "\nCancelled. Partial files were kept and can be reused.",
                file=sys.stderr,
            )
            return 130
        except KeyboardInterrupt:
            print(
                "\nCancelled. Partial files were kept and can be reused.",
                file=sys.stderr,
            )
            return 130
        except ml_env.MlEnvError as exc:
            print(f"error: {exc}", file=sys.stderr)
            if not isinstance(exc, ml_env.MissingMlDependency):
                print(ml_env.install_hint(), file=sys.stderr)
            return 1
        except Exception as exc:  # noqa: BLE001 - keep the CLI traceback-free
            ml_env.log(f"automatic ML setup failed: {exc}")
            print(f"error: {exc}", file=sys.stderr)
            print(ml_env.install_hint(), file=sys.stderr)
            return 1

    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

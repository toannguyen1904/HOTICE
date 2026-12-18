"""Repository paths and checkpoint lookup helpers.

All paths are derived from the location of this package, so no environment variable is
needed. Runs live under data/logs/<run name>/checkpoints/<step>/.
"""
from pathlib import Path

PATH_REPO = Path(__file__).resolve().parents[1]
PATH_STORAGE = PATH_REPO / "data"
PATH_ASSET = PATH_STORAGE / "assets"
PATH_LOG = PATH_STORAGE / "logs"


def get_path_log(tag):
    return PATH_LOG / tag


def get_latest_ckpt(tag, require=()):
    """Newest checkpoint directory of a run.

    `require` is an optional list of file names the directory must contain (e.g.
    ("policy.onnx",)). Checkpoints are written every save interval but the ONNX export
    only lands in whichever checkpoint was latest when brax2onnx ran, so the newest
    checkpoint of a run is not necessarily the newest one holding a policy export.
    Returns None when no checkpoint qualifies.
    """
    ckpt_dir = PATH_LOG / tag / "checkpoints"
    ckpts = [
        ckpt for ckpt in Path(ckpt_dir).glob("*")
        if ckpt.is_dir() and ckpt.name.isdigit()
    ]
    ckpts.sort(key=lambda x: int(x.name))
    if require:
        ckpts = [c for c in ckpts if all((c / f).exists() for f in require)]
    return ckpts[-1] if ckpts else None

def resolve_ckpt(tag, ckpt=None, require=()):
    """Checkpoint directory of a run, either an explicitly named one or the newest.

    `ckpt` selects one checkpoint instead of the newest and accepts:
      * a step number, with or without the zero padding ("005000396800", "5000396800");
      * a path to the checkpoint directory itself (absolute or relative to the cwd).
    Leaving it None falls back to `get_latest_ckpt(tag, require)`.

    `require` names files the directory must contain (e.g. ("policy.onnx",)). A named
    checkpoint missing them is an error rather than a silent step back to an older
    checkpoint — playing a different checkpoint than the one asked for is never what the
    caller wants. Returns None only when no checkpoint qualifies in the newest-ckpt case.
    """
    if ckpt is None:
        return get_latest_ckpt(tag, require)

    ckpt_root = PATH_LOG / tag / "checkpoints"
    path = Path(ckpt)
    if not path.is_dir():
        # Not a path: treat it as a step number, matching numerically so the caller can
        # drop the zero padding.
        name = str(ckpt).strip()
        if not name.isdigit():
            raise FileNotFoundError(
                f"--ckpt '{ckpt}' is neither an existing directory nor a step number."
            )
        matches = [c for c in ckpt_root.glob("*") if c.is_dir() and c.name.isdigit()
                   and int(c.name) == int(name)]
        if not matches:
            available = sorted(c.name for c in ckpt_root.glob("*")
                               if c.is_dir() and c.name.isdigit())
            raise FileNotFoundError(
                f"No checkpoint '{ckpt}' under {ckpt_root}. Available: {', '.join(available) or 'none'}"
            )
        path = matches[0]

    missing = [f for f in require if not (path / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Checkpoint {path} is missing {', '.join(missing)}. Export it with "
            f"`python -m hotice.eval.brax2onnx --task <task> --exp_name {tag}` "
            f"(that only writes the newest checkpoint)."
        )
    return path

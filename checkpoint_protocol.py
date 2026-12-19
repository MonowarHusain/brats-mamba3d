"""Conditioning provenance for M01 training and historical evaluation."""
import warnings


CONDITIONING_PROTOCOL = "m01-v1"


def conditioning_metadata(no_mod_cond: bool) -> dict:
    return {"conditioning_protocol": CONDITIONING_PROTOCOL, "no_mod_cond": no_mod_cond}


def _versioned_mode(ckpt: dict) -> bool:
    protocol = ckpt.get("conditioning_protocol")
    if protocol != CONDITIONING_PROTOCOL:
        raise ValueError(
            f"Expected conditioning_protocol={CONDITIONING_PROTOCOL!r}, got {protocol!r}. "
            "Unversioned checkpoints are for historical evaluation only."
        )
    mode = ckpt.get("no_mod_cond")
    if not isinstance(mode, bool):
        raise ValueError("Checkpoint requires a boolean no_mod_cond field")
    return mode


def validate_resume(ckpt: dict, no_mod_cond: bool) -> None:
    if _versioned_mode(ckpt) is not no_mod_cond:
        raise ValueError("Resume with the same --no_mod_cond setting as the checkpoint")


def evaluation_mode(ckpt: dict) -> bool:
    if "conditioning_protocol" in ckpt:
        return _versioned_mode(ckpt)

    mode = ckpt.get("no_mod_cond", False)
    if not isinstance(mode, bool):
        raise ValueError("Invalid legacy no_mod_cond field")
    warnings.warn(
        f"Legacy conditioning protocol (unversioned). Historical evaluation only "
        f"with no_mod_cond={mode}. Training semantics cannot be verified.",
        RuntimeWarning,
        stacklevel=2,
    )
    return mode

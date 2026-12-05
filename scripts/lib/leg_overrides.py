"""Per-model and per-hardware leg settings: a profile's `[leg.<id>]` table becomes adapter flags."""
from __future__ import annotations

from scripts.lib.env_probe import HostFacts

LEG_TABLE = "leg"
HARDWARE_KEY = "hardware"

# The settings a profile may move, per leg. Each is a flag the leg's entry already parses.
# Anything else is refused: a cap or a window moves the standard, and that is a labelled run,
# not a profile setting. A typo here fails the plan instead of silently running the default.
ALLOWED_SETTINGS = {
    "lcb": frozenset({"no_guard", "max_consecutive_failures", "stall_min", "max_hours",
                      "workers", "exec_timeout"}),
}


class LegOverrideError(ValueError):
    """The profile asks a leg for a setting it does not have, or gives it a bad value."""


def matching_hardware(tables: dict, host: HostFacts) -> list[dict]:
    """The hardware tables whose key appears in a GPU name, least specific first."""
    names = [gpu.name.lower() for gpu in host.gpus]
    keys = sorted((key for key in tables if any(key.lower() in name for name in names)),
                  key=len)
    return [tables[key] for key in keys]


def _check(leg_id: str, settings: dict) -> None:
    allowed = ALLOWED_SETTINGS.get(leg_id)
    if allowed is None:
        raise LegOverrideError(f"{leg_id}: no profile settings exist for this leg; "
                               f"remove [{LEG_TABLE}.{leg_id}]")
    for name, value in settings.items():
        if name not in allowed:
            raise LegOverrideError(f"{leg_id}: unknown setting {name!r}; "
                                   f"known: {sorted(allowed)}")
        if not isinstance(value, (bool, int, float)):
            raise LegOverrideError(f"{leg_id}: {name} must be a number or true/false, "
                                   f"got {value!r}")


def _flag(name: str) -> str:
    return "--" + name.replace("_", "-")


def leg_overrides(profile: dict, leg_id: str, host: HostFacts) -> tuple[str, ...]:
    """Adapter flags for one leg from the profile: model settings, then matching hardware."""
    table = (profile.get(LEG_TABLE) or {}).get(leg_id)
    if table is None:
        return ()
    hardware = table.get(HARDWARE_KEY) or {}
    model_settings = {name: value for name, value in table.items() if name != HARDWARE_KEY}
    for settings in (model_settings, *hardware.values()):
        _check(leg_id, settings)
    merged = dict(model_settings)
    for settings in matching_hardware(hardware, host):
        merged.update(settings)
    flags: list[str] = []
    for name, value in merged.items():
        if value is True:
            flags.append(_flag(name))
        elif value is not False:
            flags += [_flag(name), str(value)]
    return tuple(flags)

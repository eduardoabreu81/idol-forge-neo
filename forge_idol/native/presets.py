"""An "idol" UI preset, added at runtime, in whichever preset system the installed Forge Neo has:
  - the preset registry (Forge Neo's presets rewrite): presets are JSON files, and an extension adds an architecture
    with register_arch from on_ui_settings, since Forge clears them before every UI build. The preset then shows in the
    Presets Editor, where the user can change it;
  - before it: PresetArch gains a member and the preset's options are registered through Forge Neo's own
    presets.register, so they match every other preset (as in the MiniMax H3 extension)."""

from enum import Enum

from modules_forge import presets

from ..contracts import CFG, SAMPLER, SCHEDULER, SHIFT, STEPS

PRESET = "idol"
NAME = "Idol"  # the preset's name in the registry: the UI Preset dropdown shows it


def _add_enum_member(enum_cls: type[Enum], name: str) -> Enum:
    if name in enum_cls.__members__:
        return enum_cls[name]

    value = max(m.value for m in enum_cls) + 1
    member = object.__new__(enum_cls)
    member._name_ = name
    member._value_ = value
    member.__objclass__ = enum_cls
    member._sort_order_ = len(enum_cls._member_names_)

    # EnumType.__setattr__ refuses new members, so go through type
    type.__setattr__(enum_cls, name, member)
    enum_cls._member_map_[name] = member
    enum_cls._member_names_.append(name)
    enum_cls._value2member_map_[value] = member
    if hasattr(enum_cls, "_hashable_values_"):
        enum_cls._hashable_values_.append(value)
    return member


def _is_preset_option(key: str) -> bool:
    return key.startswith(f"{PRESET}_") or key.endswith(f"_{PRESET}")


def uses_registry() -> bool:
    """Whether this Forge Neo has the preset registry (register_arch) rather than the per-architecture tables."""
    return hasattr(presets, "register_arch")


# Forge's Sampling fields (registry) and option suffixes (before it) behind the keys of preset_values
_FIELDS = {"sampler": "sampler", "scheduler": "scheduler", "steps": "step", "cfg": "cfg", "shift": "shift"}
_SUFFIXES = {"sampler": "sampler", "scheduler": "scheduler", "steps": "step", "cfg": "cfg", "shift": "dcfg"}
# the option prefix of each part of a preset before the registry, after the architecture (Hires. fix has no sampler or
# scheduler options there)
_PREFIXES = {"t2i": "t2i", "hr": "t2i_hr", "i2i": "i2i"}


def _selected() -> str:
    """The UI preset in use, as Forge keeps it in shared.opts.forge_preset: its name with the registry ("Idol", or a
    user's own from the Presets Editor), its architecture before it ("idol")."""
    from modules import shared

    return getattr(shared.opts, "forge_preset", None) or ""


def _registry_preset(name: str):
    """The registry's Preset of that name, None when Forge has none by it. main_entry rebinds ALL_PRESETS at every UI
    build, so it is read at call time."""
    from modules_forge import main_entry

    return getattr(main_entry, "ALL_PRESETS", {}).get(name)


def preset_arch(name: str | None = None) -> str:
    """The architecture of a UI preset, the selected one by default ("" when there is none).
      - registry: the preset's arch field, "" when Forge has no preset by that name;
      - before it: the name itself, which was the architecture."""
    if name is None:
        name = _selected()
    if not uses_registry():
        return name or ""
    found = _registry_preset(name)
    return found.arch if found is not None else ""


def preset_values(kind: str = "t2i", name: str | None = None) -> dict:
    """What a UI preset sets in txt2img ("t2i"), Hires. fix ("hr") or img2img ("i2i"), the selected preset by default:
    sampler, scheduler, steps, cfg and shift (the Shift slider). {} when the preset is unknown.
      - registry: the preset's Sampling of that kind (Presets Editor), with Forge's own meaning of 0: keep the value on
        screen;
      - before it: the {arch}_{kind}_* options of the preset's Settings page, only those this Forge Neo has (shift is
        {arch}_*_dcfg, a Flux preset's Distilled CFG instead)."""
    if kind not in _PREFIXES:
        raise ValueError(f"unknown preset part {kind!r}: expected one of {', '.join(_PREFIXES)}")
    if name is None:
        name = _selected()
    if not name:
        return {}
    if uses_registry():
        found = _registry_preset(name)
        sampling = getattr(found, kind, None) if found is not None else None
        if sampling is None:
            return {}
        return {key: getattr(sampling, field) for key, field in _FIELDS.items()}

    from modules import shared

    missing = object()
    values = {}
    for key, suffix in _SUFFIXES.items():
        value = getattr(shared.opts, f"{name}_{_PREFIXES[kind]}_{suffix}", missing)
        if value is not missing:
            values[key] = value
    return values


def own_preset() -> str:
    """The Idol preset to take values from: the selected one when it is an Idol preset (a user's own copy from the
    Presets Editor included), else the extension's own, NAME with the registry and PRESET before it."""
    selected = _selected()
    if preset_arch(selected) == PRESET:
        return selected
    return NAME if uses_registry() else PRESET


def preset() -> dict:
    """The preset for register_arch: the same values in txt2img, Hires. fix and img2img (Idol runs in img2img alone); a
    size of 0 keeps the one on screen, as in Forge's own presets. SHIFT is positive, so the Shift slider shows. Simple
    is one of Forge's own schedulers, so it needs no fallback."""
    first = {"sampler": SAMPLER, "scheduler": SCHEDULER, "step": STEPS, "cfg": CFG, "width": 0, "height": 0,
             "batch_size": 1, "shift": abs(SHIFT)}
    hires = {"sampler": "Use same sampler", "scheduler": "Use same scheduler", "step": STEPS, "cfg": CFG,
             "width": 0, "height": 0, "shift": abs(SHIFT)}
    return {"name": NAME, "arch": PRESET, "t2i": first, "hr": hires, "i2i": dict(first), "shift": SHIFT > 0}


def _register_arch() -> None:
    try:
        if PRESET not in presets.PresetArch.choices():  # already there: Forge's own, or registered this UI build
            presets.register_arch(PRESET, preset())
    except Exception as e:
        # the model still works without the preset: the panel sets Euler, Simple, 50 steps and CFG 4
        print(f"[Idol] could not add the {NAME} UI preset: {e}")


def hook() -> None:
    """With the preset registry, register the preset at every UI build. scripts/forge_idol.py calls this on every load
    of the extension's scripts, a UI reload included, since Forge clears the callbacks then."""
    if not uses_registry():
        return
    from modules import script_callbacks

    script_callbacks.on_ui_settings(_register_arch)


def register() -> None:
    """The per-architecture tables of a Forge Neo without the preset registry (with it, hook() does the work)."""
    if uses_registry():
        return
    arch = _add_enum_member(presets.PresetArch, PRESET)

    presets.SAMPLERS[arch] = SAMPLER
    presets.SCHEDULERS[arch] = SCHEDULER
    presets.STEPS[arch] = STEPS
    presets.CFG[arch] = CFG
    presets.SHIFT[arch] = SHIFT

    from modules import shared

    templates: dict = {}
    presets.register(templates)
    for key, info in templates.items():
        if _is_preset_option(key) and key not in shared.opts.data_labels:
            shared.opts.add_option(key, info)

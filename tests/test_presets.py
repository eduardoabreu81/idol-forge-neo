"""The idol UI preset in both preset systems of Forge Neo: the registry (register_arch, from on_ui_settings) and the
older per-architecture tables (PresetArch member + presets.register)."""

import contextlib
import enum
import importlib
import sys
import types
import unittest

from forge_stubs import module

SAMPLING = {"sampler", "scheduler", "step", "cfg", "width", "height", "batch_size", "dcfg", "shift"}


def _forget_presets():
    """presets.py binds Forge's presets module at import, so each test imports it again against its own stand-in."""
    sys.modules.pop("forge_idol.native.presets", None)
    package = sys.modules.get("forge_idol.native")
    if package is not None and hasattr(package, "presets"):
        delattr(package, "presets")


@contextlib.contextmanager
def installed(stubs):
    saved = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    _forget_presets()
    try:
        yield
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
        _forget_presets()


def registry(builtin=("sd", "flux")):
    registered = {}

    class PresetArch:
        @staticmethod
        def choices():
            return list(builtin) + list(registered)

    def register_arch(arch, preset):
        assert arch not in PresetArch.choices()
        registered[arch] = preset

    return module("modules_forge.presets", PresetArch=PresetArch, register_arch=register_arch), registered


def callbacks():
    added = []
    return module("modules.script_callbacks", on_ui_settings=added.append), added


class TestRegistry(unittest.TestCase):
    def stubs(self, presets_module):
        script_callbacks, added = callbacks()
        stubs = {"modules": module("modules"), "modules_forge": module("modules_forge"),
                 "modules_forge.presets": presets_module, "modules.script_callbacks": script_callbacks}
        return stubs, added

    def test_registers_at_ui_settings(self):
        presets_module, registered = registry()
        stubs, added = self.stubs(presets_module)
        with installed(stubs):
            presets = importlib.import_module("forge_idol.native.presets")
            self.assertTrue(presets.uses_registry())
            presets.register()  # the tables' path does nothing here
            self.assertEqual(registered, {})
            presets.hook()
            self.assertEqual(len(added), 1)
            added[0]()
            added[0]()  # a second UI build in the same run: already there, no error
        preset = registered["idol"]
        self.assertEqual((preset["name"], preset["arch"]), ("Idol", "idol"))
        self.assertEqual((preset["i2i"]["sampler"], preset["i2i"]["scheduler"], preset["i2i"]["step"],
                          preset["i2i"]["cfg"]), ("Euler", "Simple", 50, 4.0))
        self.assertEqual(preset["hr"]["sampler"], "Use same sampler")
        self.assertIs(preset["shift"], True)  # SHIFT 3 of the tables: the slider shown
        for part in ("t2i", "hr", "i2i"):
            self.assertLessEqual(set(preset[part]), SAMPLING)
            self.assertEqual((preset[part]["width"], preset[part]["height"]), (0, 0))
            self.assertEqual(preset[part]["shift"], 3.0)

    def test_leaves_a_built_in_idol_alone(self):
        presets_module, registered = registry(builtin=("sd", "idol"))
        stubs, added = self.stubs(presets_module)
        with installed(stubs):
            presets = importlib.import_module("forge_idol.native.presets")
            presets.hook()
            added[0]()
        self.assertEqual(registered, {})


class TestTables(unittest.TestCase):
    def test_adds_member_and_options(self):
        PresetArch = enum.Enum("PresetArch", {"sd": 1, "flux": 2})
        tables = {name: {} for name in ("SAMPLERS", "SCHEDULERS", "STEPS", "CFG", "SHIFT")}

        def register(templates):
            for arch in PresetArch:
                templates[f"{arch.name}_i2i_step"] = types.SimpleNamespace(default=tables["STEPS"].get(arch, 20))
                templates[f"forge_checkpoint_{arch.name}"] = types.SimpleNamespace(default=None)

        added = {}
        opts = types.SimpleNamespace(data_labels={}, add_option=added.__setitem__)
        stubs = {"modules": module("modules"), "modules_forge": module("modules_forge"),
                 "modules_forge.presets": module("modules_forge.presets", PresetArch=PresetArch, register=register,
                                                 **tables),
                 "modules.shared": module("modules.shared", opts=opts)}
        with installed(stubs):
            presets = importlib.import_module("forge_idol.native.presets")
            self.assertFalse(presets.uses_registry())
            presets.hook()  # nothing to hook without the registry
            presets.register()
        self.assertIn("idol", PresetArch.__members__)
        self.assertEqual(tables["SHIFT"][PresetArch["idol"]], 3.0)
        self.assertEqual(sorted(added), ["forge_checkpoint_idol", "idol_i2i_step"])
        self.assertEqual(added["idol_i2i_step"].default, 50)


if __name__ == "__main__":
    unittest.main()

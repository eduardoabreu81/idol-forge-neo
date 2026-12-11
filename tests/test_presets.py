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


def sampling(sampler="Euler", scheduler="Simple", step=50, cfg=4.0, shift=3.0):
    """A Sampling of the registry, as far as the helpers read it."""
    return types.SimpleNamespace(sampler=sampler, scheduler=scheduler, step=step, cfg=cfg, width=0, height=0,
                                 batch_size=1, dcfg=1.0, shift=shift)


def forge_preset(name, arch, **i2i):
    return types.SimpleNamespace(name=name, arch=arch, t2i=sampling(), hr=sampling("Use same sampler"),
                                 i2i=sampling(**i2i))


def request(turbo=False):
    return types.SimpleNamespace(turbo=turbo, mode="synthetic", num_gaussians=1024)


def processing(distilled_cfg_scale, is_api=False):
    """The StableDiffusionProcessing fields integration.process reads and writes."""
    engine = types.SimpleNamespace(is_idol=True, set_request=lambda request, loras: None)
    return types.SimpleNamespace(idol_request=request(), sd_model=engine, clear_prompt_cache=lambda: None,
                                 distilled_cfg_scale=distilled_cfg_scale, is_api=is_api, extra_generation_params={})


@contextlib.contextmanager
def ui_module(stubs):
    """forge_idol.ui against the stand-ins (gradio included: only the helpers below run), dropped again after."""
    def forget():
        sys.modules.pop("forge_idol.ui", None)
        package = sys.modules.get("forge_idol")
        if package is not None and hasattr(package, "ui"):
            delattr(package, "ui")

    with installed({**stubs, "gradio": module("gradio")}):
        forget()
        try:
            yield importlib.import_module("forge_idol.ui")
        finally:
            forget()


class TestRegistryHelpers(unittest.TestCase):
    """With the registry the selection is a preset name; its architecture and values come from main_entry."""

    def setUp(self):
        idol = forge_preset("Idol", "idol")
        presets = [idol, forge_preset("Idol Turbo", "idol", step=5, cfg=0.0, shift=0.0),
                   forge_preset("Flux", "flux", sampler="Euler", scheduler="Beta", step=20, cfg=1.0)]
        self.main_entry = module("modules_forge.main_entry", ALL_PRESETS={p.name: p for p in presets},
                                 DEFAULTS={"idol": idol})
        self.opts = types.SimpleNamespace(forge_preset="Idol")
        self.stubs = {"modules": module("modules"), "modules_forge": module("modules_forge"),
                      "modules_forge.presets": registry()[0], "modules_forge.main_entry": self.main_entry,
                      "modules.shared": module("modules.shared", opts=self.opts)}

    def test_arch_values_and_own_preset(self):
        with installed(self.stubs):
            presets = importlib.import_module("forge_idol.native.presets")
            self.assertEqual(presets.preset_arch(), "idol")
            self.assertEqual(presets.preset_arch("Idol Turbo"), "idol")  # a user's own copy
            self.assertEqual(presets.preset_arch("Flux"), "flux")
            self.assertEqual(presets.preset_arch("idol"), "")  # an architecture is not a name any more
            self.assertEqual(presets.preset_values("i2i"),
                             {"sampler": "Euler", "scheduler": "Simple", "steps": 50, "cfg": 4.0, "shift": 3.0})
            self.assertEqual(presets.preset_values("hr")["sampler"], "Use same sampler")
            self.assertEqual(presets.preset_values("i2i", "Idol Turbo")["steps"], 5)
            self.assertEqual(presets.preset_values("i2i", "Gone"), {})
            with self.assertRaises(ValueError):
                presets.preset_values("i2v")
            self.assertEqual(presets.own_preset(), "Idol")
            self.opts.forge_preset = "Idol Turbo"
            self.assertEqual(presets.own_preset(), "Idol Turbo")
            self.opts.forge_preset = "Flux"
            self.assertEqual(presets.own_preset(), "Idol")
            # Forge rebinds ALL_PRESETS at every UI build
            self.main_entry.ALL_PRESETS = {"Flux": forge_preset("Flux", "idol")}
            self.assertEqual(presets.preset_arch(), "idol")

    def test_process_keeps_the_shift_by_architecture(self):
        from forge_idol import integration

        with installed(self.stubs):
            p = processing(5.0)
            integration.process(p)
            self.assertEqual(p.distilled_cfg_scale, 5.0)  # an Idol preset: the Shift slider's value
            p = processing(integration.API_DEFAULT_DISTILLED_CFG, is_api=True)
            integration.process(p)
            self.assertEqual(p.distilled_cfg_scale, 3.0)  # the preset's img2img Shift
            self.opts.forge_preset = "Idol Turbo"
            p = processing(integration.API_DEFAULT_DISTILLED_CFG, is_api=True)
            integration.process(p)
            self.assertEqual(p.distilled_cfg_scale, 3.0)  # a Shift of 0 keeps the slider's; the API has none
            self.opts.forge_preset = "Flux"
            p = processing(2.5)
            integration.process(p)
            self.assertEqual(p.distilled_cfg_scale, 3.0)  # another model's Distilled CFG: Idol's own shift

    def test_panel_takes_the_idol_preset_values(self):
        with ui_module(self.stubs) as ui:
            self.assertEqual(ui.preset_settings(), ("Euler", "Simple", 4.0))
            self.opts.forge_preset = "Idol Turbo"
            self.assertEqual(ui.preset_settings(), ("Euler", "Simple", None))  # CFG 0: keep the current one
            self.opts.forge_preset = "Flux"
            self.assertEqual(ui.preset_settings(), ("Euler", "Simple", 4.0))  # the extension's own preset


class TestTablesHelpers(unittest.TestCase):
    """Before the registry the selection is the architecture, and the values are the preset's Settings options."""

    def setUp(self):
        options = {"idol_i2i_sampler": "Euler a", "idol_i2i_scheduler": "Beta", "idol_i2i_step": 30, "idol_i2i_cfg": 0.0,
                   "idol_i2i_dcfg": 4.5, "idol_t2i_hr_step": 50, "idol_t2i_hr_cfg": 4.0, "idol_t2i_hr_dcfg": 3.0}
        self.opts = types.SimpleNamespace(forge_preset="idol", **options)
        self.stubs = {"modules": module("modules"), "modules_forge": module("modules_forge"),
                      "modules_forge.presets": module("modules_forge.presets",
                                                      PresetArch=enum.Enum("PresetArch", {"sd": 1, "flux": 2})),
                      "modules.shared": module("modules.shared", opts=self.opts)}

    def test_arch_values_and_own_preset(self):
        with installed(self.stubs):
            presets = importlib.import_module("forge_idol.native.presets")
            self.assertFalse(presets.uses_registry())
            self.assertEqual((presets.preset_arch(), presets.preset_arch("flux")), ("idol", "flux"))
            self.assertEqual(presets.preset_values("i2i"),
                             {"sampler": "Euler a", "scheduler": "Beta", "steps": 30, "cfg": 0.0, "shift": 4.5})
            # Hires. fix has no sampler or scheduler options; another preset's options are not there at all
            self.assertEqual(presets.preset_values("hr"), {"steps": 50, "cfg": 4.0, "shift": 3.0})
            self.assertEqual(presets.preset_values("i2i", "flux"), {})
            self.opts.forge_preset = None
            self.assertEqual((presets.preset_arch(), presets.preset_values()), ("", {}))
            self.assertEqual(presets.own_preset(), "idol")

    def test_process_keeps_the_shift_by_architecture(self):
        from forge_idol import integration

        with installed(self.stubs):
            p = processing(integration.API_DEFAULT_DISTILLED_CFG, is_api=True)
            integration.process(p)
            self.assertEqual(p.distilled_cfg_scale, 4.5)  # idol_i2i_dcfg, as before
            self.opts.forge_preset = "flux"
            p = processing(2.5)
            integration.process(p)
            self.assertEqual(p.distilled_cfg_scale, 3.0)

    def test_panel_takes_the_idol_settings(self):
        with ui_module(self.stubs) as ui:
            self.assertEqual(ui.preset_settings(), ("Euler a", "Beta", None))
            self.opts.forge_preset = "flux"  # the idol options all the same, as before
            self.assertEqual(ui.preset_settings(), ("Euler a", "Beta", None))


if __name__ == "__main__":
    unittest.main()

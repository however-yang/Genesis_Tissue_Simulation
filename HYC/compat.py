"""Thin old-import forwarding; every implementation is loaded once from HYC."""
import importlib
import importlib.abc
import importlib.util
import sys

ALIASES = {
    'endoscopic_tissue.senario_control': 'HYC.senario_control',
    'HYCtissue': 'HYC.HYCtissue',
    'HYC_External_Driver': 'HYC.HYC_External_Driver',
    'HYC_Genesis_TEST': 'HYC.HYC_Genesis_TEST',
    'HYC_Kidney_TEST': 'HYC.HYC_Kidney_TEST',
}
ALIASES.update({
    f'HYC.legacy_entries.{name}': canonical
    for name, canonical in tuple(ALIASES.items()) if '.' not in name
})


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, fullname, canonical, source_spec):
        self.fullname = fullname
        self.canonical = canonical
        self.source_spec = source_spec

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        sys.modules[self.fullname] = importlib.import_module(self.canonical)

    def get_code(self, fullname):
        # runpy / python -m still execute the canonical file with its absolute HYC imports.
        return self.source_spec.loader.get_code(self.canonical)

    def get_source(self, fullname):
        return self.source_spec.loader.get_source(self.canonical)

    def get_filename(self, fullname):
        return self.source_spec.origin


class _AliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        for old, new in ALIASES.items():
            if fullname == old or fullname.startswith(old + '.'):
                canonical = new + fullname[len(old):]
                source_spec = importlib.util.find_spec(canonical)
                if source_spec is None:
                    return None
                loader = _AliasLoader(fullname, canonical, source_spec)
                spec = importlib.util.spec_from_loader(fullname, loader,
                    origin=source_spec.origin, is_package=source_spec.submodule_search_locations is not None)
                spec.has_location = source_spec.has_location
                if source_spec.submodule_search_locations is not None:
                    spec.submodule_search_locations = list(source_spec.submodule_search_locations)
                return spec
        return None


def install_aliases():
    """Register forwarding after HYC is imported; no global Python path changes."""
    if not any(isinstance(finder, _AliasFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _AliasFinder())


def alias_package(name):
    """Used only by the old package's tiny __init__.py; avoids duplicate classes/state."""
    install_aliases()
    sys.modules[name] = importlib.import_module(ALIASES[name])

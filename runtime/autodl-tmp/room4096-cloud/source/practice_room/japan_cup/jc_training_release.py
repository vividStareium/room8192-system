"""Explicit process-local binding for a finetune worker's shop and native reward.

Old finetune processes receive no proxy. No UI, global environment or active
controller is touched. This module is not a training or release authorization.
"""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
from . import jc_candidate_bridge as bridge
from . import jc_release_assets as assets_module
from . import timing

PATH_ENV = 'UMA_JC_TRAINING_RELEASE_MANIFEST'
SHA_ENV = 'UMA_JC_TRAINING_RELEASE_SHA256'
_worker_release = None

class BindingError(ValueError):
    pass

def _source_sha(module):
    return sha256(Path(module.__file__).read_bytes()).hexdigest()

@dataclass(frozen=True)
class _BoundRelease:
    receipt: dict
    assets: assets_module.VerifiedAssets
    manifest: dict
    catalog: bridge.skills.SkillCatalog
    stamps: tuple
    table_selection: tuple[str, str] | None = None

    def check_files(self, descriptor, pin):
        if str(Path(descriptor)) != self.receipt['descriptor_path'] or pin != self.assets.descriptor_sha256:
            raise BindingError('training release differs from launch freeze')
        try:
            unchanged = all(assets_module.file_stamp(assets_module._regular(path).stat()) == expected
                            for path, expected in self.stamps)
        except (assets_module.ReleaseError, OSError) as exc:
            raise BindingError('frozen training release file is unavailable') from exc
        if not unchanged:
            raise BindingError('frozen training release file changed')


def _selection(environ):
    has_path, has_sha = PATH_ENV in environ, SHA_ENV in environ
    if not has_path and not has_sha:
        return None
    if not has_path or not has_sha or not environ[PATH_ENV] or not environ[SHA_ENV]:
        raise BindingError('both training release environment values must be present and nonempty')
    return environ[PATH_ENV], environ[SHA_ENV]


@lru_cache(maxsize=2)
def _binding(descriptor, pin, tables=None):
    stamps = {}
    selected = bridge._asset_check(descriptor, pin, stamps=stamps)
    manifest = bridge._manifest(selected)
    if tables is not None:
        if assets_module._hash_file(Path(tables[0]), stamps=stamps) != tables[1]:
            raise BindingError('JP table artifact differs from its pin')
    info = bridge._invoke(selected, table_selection=tables)
    catalog = bridge._catalog(selected, manifest, info, table_selection=tables)
    receipt = dict(schema='jc-finetune-training-release/v1',
                environment_variable_names=dict(manifest=PATH_ENV, sha256=SHA_ENV),
                descriptor_path=str(Path(descriptor)),
                descriptor_sha256=selected.descriptor_sha256, native_profile=bridge.PROFILE,
                native_sha256=selected.exe_sha256, engine_revision=selected.engine_revision,
                data_dir=selected.data_dir, manifest_path=selected.manifest_path,
                candidate_manifest_sha256=selected.manifest_sha256, data_sha256=dict(selected.data_sha256),
                native_catalog_sha256=catalog.metadata['native_catalog_sha256'],
                catalog_partial_ids=sorted(catalog.partial),
                bridge_source_sha256=_source_sha(bridge), asset_gate_source_sha256=_source_sha(assets_module),
                adapter_source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                no_rival=True)
    if tables is not None:
        receipt['jp_scaling_tables'] = dict(catalog.metadata['jp_scaling_tables'])
    binding = _BoundRelease(receipt, selected, manifest, catalog, tuple(stamps.items()), tables)
    binding.check_files(descriptor, pin)
    return binding


def prepare(environ=None):
    """Return None for absent pair; reject incomplete pair or invalid release."""
    selection = _selection(os.environ if environ is None else environ)
    if selection is None:
        return None
    binding = _binding(*selection, bridge.jp_tables.selection(environ))
    binding.check_files(*selection)
    return dict(binding.receipt)


def worker_binding(expected, environ=None, *, supplied=None):
    selection = _selection(os.environ if environ is None else environ)
    try:
        tables = bridge.jp_tables.selection(environ)
    except (OSError, ValueError, RuntimeError) as exc:
        raise BindingError('invalid worker JP table selection') from exc
    binding = None if selection is None else supplied if supplied is not None else _binding(*selection, tables)
    if binding is not None and (binding.table_selection != tables
            or (binding.receipt.get('jp_scaling_tables') or {}).get('artifact_sha256') != (tables and tables[1])):
        raise BindingError('worker JP table selection differs from its binding')
    if (None if binding is None else binding.receipt) != expected:
        raise BindingError('worker training release differs from launch freeze')
    if binding is not None:
        binding.check_files(*selection)
    return binding


def validate_expected(expected, environ=None):
    binding = worker_binding(expected, environ)
    return None if binding is None else dict(binding.receipt)


def active_worker_release_context():
    """Verify the installed release before a Shop GRPO evaluation or cache hit."""
    binding = _worker_release
    if binding is None:
        if _selection(os.environ) is not None:
            raise BindingError('explicit training release must be installed before evaluating shop branches')
        return None
    return worker_binding(binding.receipt, supplied=binding)


def shop_panel_cache_key(game, binding, panel_blocks):
    product = timing._export(game)
    coverage, request = bridge._finished_request(game, product, binding.catalog)
    identity = (timing._json(binding.receipt), binding.table_selection)
    return (identity, panel_blocks, timing._json(request), timing._json(timing._preset()),
            timing._json(product), timing._json(coverage), int(game.skill_pt))


def _terminal(game, binding):
    selection = _selection(os.environ)
    if selection is None:
        raise BindingError('terminal training release is missing')
    descriptor, pin = selection
    if game.failed:
        binding.check_files(descriptor, pin)
    terminal, result = bridge.terminal(game, descriptor_path=descriptor, descriptor_sha256=pin,
                                       _bound_release=binding)
    if result is not None:
        found = result['skill_coverage']['catalog'].get('native_catalog_sha256')
        if found != binding.receipt['native_catalog_sha256']:
            raise BindingError('per-episode native catalog differs from frozen catalog')
    return terminal, result


def evaluate_shop_panel(game, binding):
    """Evaluate the pinned 36-heat panel with the worker's terminal receipt checks."""
    terminal, result = _terminal(game, binding)
    return terminal if result is None else result


def shop_catalog():
    """Read the installed worker catalog, or allow an unbound legacy caller."""
    selection = _selection(os.environ)
    if _worker_release is None:
        if selection is not None:
            raise BindingError('explicit training release must be installed before encoding shop options')
        return None
    receipt = _worker_release.receipt
    if (selection is None or str(Path(selection[0])) != receipt['descriptor_path']
            or selection[1] != receipt['descriptor_sha256']):
        raise BindingError('shop training release differs from the installed worker binding')
    return _worker_release.catalog

class _FinetuneV3:
    """Private proxy; only train.v3 in an explicitly selected spawned worker changes."""
    def __init__(self, previous, binding):
        self._previous = previous
        self._binding = binding
    def __getattr__(self, name):
        return getattr(self._previous, name)
    def terminal(self, game):
        return _terminal(game, self._binding)

def install_worker(train, expected, *, supplied=None):
    """Install the reward proxy and share its verified catalog with shop features."""
    global _worker_release
    binding = worker_binding(expected, supplied=supplied)
    if binding is None:
        return None
    if _worker_release is not None or isinstance(train.v3, _FinetuneV3):
        raise BindingError('duplicate training release installation')
    train.v3 = _FinetuneV3(train.v3, binding)
    _worker_release = binding
    return dict(binding.receipt)

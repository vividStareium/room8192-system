"""Explicit Windows-only, offline durable practice-room server.

The private parent must already exist, have a protected DACL and grant access
only to the current account, SYSTEM and Administrators. No ACL is changed here.
V2 is the first release baseline after the main merge; earlier candidates and
their archives were synthetic and unreleased, with no migration promised.
New profiles use storage V3 / configuration V3 and the unified all-enabled
preset with a separately initialized V6 policy. Legacy explicit profiles retain
V2 or V3 config1/config2, their original preset identities and V3/V4/V5 models.
V2 retains its archive contract without persistent training. V3 persists
Jobs, checkpoints, models and reports. Historical authentication permits reading;
training/resume additionally requires the exact original execution environment.
No automatic migration is performed. Existing archives are never rebuilt.
This entry point is not the daily launcher.
The resolved default selection and its complete runtime snapshot are bound to the
archive. Reopening never repairs, migrates, or automatically recreates data.
"""
import argparse
import ctypes
import hashlib
import inspect
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys

sys.dont_write_bytecode = True
from practice_room.application.bootstrap import bootstrap, _check_local_path, BootstrapError
from practice_room.application.ownership import OwnerBusyError
from practice_room.application.durable import DurableRoom
from practice_room.application.session import Room
from practice_room.application.storage import RoomSQLiteStore
from practice_room.policies.checkpoint import encode_checkpoint, decode_checkpoint
from practice_room.core.runtime import resolve_runtime
from practice_room.content import load_content
from practice_room.scoring.attribute_table import load_score_table
from practice_room.unified_config import (
    CHRISTMAS_FIXED_GATES_V3, CHRISTMAS_FIXED_GATE_TURNS_V3, CHRISTMAS_USER_CONFIRMED_V2,
    CHRISTMAS_USER_RULE, CHRISTMAS_USER_RULE_BEHAVIORS, CURRENT_EPISODE_BEHAVIOR,
    OPTIONAL_G1_TOP3_V4, TURN1_NO_MIXED_POOL, require_episode_behavior,
)
from serve import create_server

# Public, manually reviewed compatibility contract, not a digest of source files.
# Bump behavior for any incompatible observable runtime/API/operation change.
# Bump a format identifier and provide a migration before supporting old data
# whenever a persisted encoding, integrity rule or schema becomes incompatible.
# V2 is the first release baseline; V1 candidates were never released.
BEHAVIOR_FORMAT = 'practice-durable-contract-v2'
CONTENT_FORMAT = 'practice-durable-selection-v2'
BEHAVIOR_CONTRACT = {
    'public_capabilities': 'fixed-origin-room-and-durable-reset-operation/v1',
    'runtime': 'default-selected-practice-runtime/v2',
    'bootstrap_identity': 'manifest-v1-dpapi-identity-v1',
    'storage': 'sqlite-room-v2',
    'room_codec': 'practice-room-record/v1',
    'state_codec': 'practice-restore/v1-state-record-v1',
    'policy_codec': 'tiny-policy-weights/v1-tinypolicy-feature-v3-only',
    'journal_checkpoint': 'practice-room-checkpoint/v1',
    'journal': 'practice-journal/v2-snapshot-v2-v3',
}
RULES_PRESET = 'island-rules-practice-v1'
RULES_IDENTITY = {
    'schema': 'practice-content-identity/v1',
    'content_version': 'island-practice-rules-v1',
    'preset_id': RULES_PRESET,
    'variant_id': 'chrono-genesis-historian',
    'character_id': 'chrono-genesis',
    'selection': 'custom',
    'schedule_id': 'chrono-genesis-goals',
    'ruleset_id': 'island-practice-v1',
    'inheritance_id': 'current-lineage',
    'card_effect_behavior': 'legacy-card-base-effects/v1',
    'inheritance_effect_behavior': 'current-lineage-effects/v1',
    'selected_sha256': '909cc75a7e4912fa422215c62e9bc6873bfdf1f7c6816409e86c1a2ba6e99635',
}
RULES_BEHAVIOR_FORMAT = 'practice-durable-contract-v3-config2'
RULES_CONTENT_FORMAT = 'practice-durable-selection-v3-config2'
ROOT = Path(__file__).resolve().parent

# Fail closed on unrecognized principals, ACE types, inaccessible descriptors,
# unprotected parent or missing inheritable full access for the current user.
_ACL_CHECK = r'''
$ErrorActionPreference = 'Stop'
Import-Module ($env:SystemRoot + '\System32\WindowsPowerShell\v1.0\Modules\Microsoft.PowerShell.Security\Microsoft.PowerShell.Security.psd1')
$p = $env:PRACTICE_ACL_PATH
$root = $env:PRACTICE_ACL_ROOT -eq '1'
$a = Get-Acl -LiteralPath $p
$me = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$owner = (New-Object System.Security.Principal.NTAccount($a.Owner)).Translate([System.Security.Principal.SecurityIdentifier]).Value
if ($owner -notin @($me, 'S-1-5-18', 'S-1-5-32-544')) { throw 'owner' }
if ($root -and -not $a.AreAccessRulesProtected) { throw 'unprotected' }
$good = @($me, 'S-1-5-18', 'S-1-5-32-544', 'S-1-3-4')
$myFull = $false
foreach ($ace in $a.GetAccessRules($true,$true,[System.Security.Principal.SecurityIdentifier])) {
 if ($ace.IdentityReference.Value -notin $good -or $ace.AccessControlType -ne 'Allow') { throw 'untrusted ACE' }
 if ($ace.IdentityReference.Value -eq $me -and (($ace.FileSystemRights -band [System.Security.AccessControl.FileSystemRights]::FullControl) -eq [System.Security.AccessControl.FileSystemRights]::FullControl)) {
  if (-not $root -or (($ace.InheritanceFlags -band [System.Security.AccessControl.InheritanceFlags]::ContainerInherit) -and ($ace.InheritanceFlags -band [System.Security.AccessControl.InheritanceFlags]::ObjectInherit) -and $ace.PropagationFlags -eq 'None')) { $myFull = $true }
 }
}
if (-not $myFull) { throw 'missing user full access' }
if ($root) {
 $trusted = @($me, 'S-1-5-18', 'S-1-5-32-544', 'S-1-3-4', 'S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464')
 $ancestor = [System.IO.Directory]::GetParent($p)
 while ($null -ne $ancestor) {
  $aa = Get-Acl -LiteralPath $ancestor.FullName
  $ao = (New-Object System.Security.Principal.NTAccount($aa.Owner)).Translate([System.Security.Principal.SecurityIdentifier]).Value
  if ($ao -notin $trusted) { throw 'untrusted ancestor owner' }
  foreach ($entry in $aa.GetAccessRules($true,$true,[System.Security.Principal.SecurityIdentifier])) {
   if ($entry.AccessControlType -eq 'Allow' -and $entry.IdentityReference.Value -notin $trusted -and
       -not ($entry.PropagationFlags -band [System.Security.AccessControl.PropagationFlags]::InheritOnly)) {
    # DELETE, DELETE_CHILD, WRITE_DAC, WRITE_OWNER, GENERIC_ALL, GENERIC_WRITE
    if (([long]$entry.FileSystemRights -band 0x700d0040) -ne 0) { throw 'untrusted ancestor rights' }
   }
  }
  $ancestor = $ancestor.Parent
 }
}
'''


def _acl(path, root=False):
    env = os.environ.copy()
    env['PRACTICE_ACL_PATH'] = str(path)
    env['PRACTICE_ACL_ROOT'] = '1' if root else '0'
    result = subprocess.run(['powershell.exe', '-NoLogo', '-NoProfile', '-NonInteractive',
                             '-Command', _ACL_CHECK], env=env, capture_output=True)
    if result.returncode:
        raise RuntimeError('private directory ACL verification failed')


def verify_directory(path, parent, init):
    if sys.platform != 'win32':
        raise RuntimeError('Windows fixed local disk required')
    path, parent = Path(path), Path(parent)
    if not path.is_absolute() or not parent.is_absolute() or path.parent != parent:
        raise RuntimeError('data directory must be a direct child of the trusted parent')
    _check_local_path(path)
    _check_local_path(parent)
    if not parent.is_dir():
        raise RuntimeError('trusted parent must exist')
    drive = Path(parent.anchor)
    if not drive.drive or ctypes.windll.kernel32.GetDriveTypeW(str(drive)) != 3:
        raise RuntimeError('fixed local disk required')
    _acl(parent, root=True)
    if path.exists():
        if init or not path.is_dir():
            raise RuntimeError('initialization requires a new directory')
        _acl(path)
        for item in path.iterdir():
            info = item.lstat()
            if (stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                    or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
                raise RuntimeError('unsafe data directory entry')
            _acl(item)
    elif not init:
        raise RuntimeError('existing data directory required')
    return path


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False).encode('ascii')


def identifiers(storage_version=2, configuration_version=1, *, episode_behavior=None):
    if type(storage_version) is not int or storage_version not in (2, 3):
        raise ValueError('unsupported storage version')
    if (type(configuration_version) is not int or configuration_version not in (1, 2, 3)
            or (configuration_version >= 2 and storage_version != 3)):
        raise ValueError('unsupported storage/configuration combination')
    if episode_behavior is not None:
        from practice_room.unified_config import IDENTITY
        if configuration_version != 3:
            raise ValueError('episode behavior requires configuration 3')
        require_episode_behavior(episode_behavior, IDENTITY)
    if configuration_version == 3:
        from practice_room.unified_config import PRESET, IDENTITY
        from practice_room.policies import training_checkpoint as tc
        room = Room(configuration_version=3, episode_behavior=episode_behavior)
        room.model.validate_practice_content(room.game)
        if room.game.content_identity != IDENTITY:
            raise ValueError('unified room identity differs')
        raw = tc.encode_model(room.model, dict(IDENTITY))
        if tc.encode_model(tc.decode_model(raw, dict(IDENTITY)), dict(IDENTITY)) != raw:
            raise ValueError('unified policy codec differs')
        selected = resolve_runtime(None, PRESET, include_cards=True, episode_behavior=episode_behavior)
        content = dict(configuration_version=3, runtime=selected.episode_snapshot(),
                       legacy_data=load_content(ROOT / 'content-unified').make_legacy_data(),
                       attribute_score_table=load_score_table())
        contract = dict(BEHAVIOR_CONTRACT, configuration='practice-config.v3',
                        room_seal='configuration_version=3', storage='sqlite-room-v3-training-payloads',
                        runtime='unified-all-enabled/v1', policy_codec='unified-tiny-policy-weights/v1',
                        training='authenticated-jobs-models-reports/v1', medical_action=10)
        if episode_behavior is not None:
            # Bind full episode inputs as well as the unchanged V6 content.
            content['episode_runtime'] = room.game.runtime_config_snapshot()
            contract = dict(contract, episode_behavior=episode_behavior,
                            training='static-reports-only-no-start-or-resolve/v1')
            if episode_behavior in CHRISTMAS_USER_RULE_BEHAVIORS:
                content['christmas_user_rule'] = dict(CHRISTMAS_USER_RULE)
                if episode_behavior == OPTIONAL_G1_TOP3_V4:
                    from practice_room.races.optional_g1 import rule_contract
                    content['pre_action_fixed_extra_turns'] = list(CHRISTMAS_FIXED_GATE_TURNS_V3)
                    content['optional_g1_choice_rule'] = rule_contract()
                    return ('practice-durable-unified-contract-v5:' + hashlib.sha256(_canonical(contract)).hexdigest(),
                            'practice-durable-unified-selection-v5:' + hashlib.sha256(_canonical(content)).hexdigest())
                if episode_behavior == CHRISTMAS_FIXED_GATES_V3:
                    content['pre_action_fixed_extra_turns'] = list(CHRISTMAS_FIXED_GATE_TURNS_V3)
                    return ('practice-durable-unified-contract-v4:' + hashlib.sha256(_canonical(contract)).hexdigest(),
                            'practice-durable-unified-selection-v4:' + hashlib.sha256(_canonical(content)).hexdigest())
                return ('practice-durable-unified-contract-v3:' + hashlib.sha256(_canonical(contract)).hexdigest(),
                        'practice-durable-unified-selection-v3:' + hashlib.sha256(_canonical(content)).hexdigest())
            return ('practice-durable-unified-contract-v2:' + hashlib.sha256(_canonical(contract)).hexdigest(),
                    'practice-durable-unified-selection-v2:' + hashlib.sha256(_canonical(content)).hexdigest())
        return ('practice-durable-unified-contract-v1:' + hashlib.sha256(_canonical(contract)).hexdigest(),
                'practice-durable-unified-selection-v1:' + hashlib.sha256(_canonical(content)).hexdigest())
    # Snapshot contains the resolved selection, all retained runtime values,
    # pinned event definitions and goals. Bind default legacy data and the
    # pinned attribute score table used by the engine, and the compatibility switch.
    # Any future input read outside this snapshot must be bound here or included
    # in a new contract before it can affect an existing archive.
    selected = resolve_runtime(None, None, include_cards=True)
    # Verify the backend actually used by DurableRoom, before any archive is
    # opened or created. Stored room selections are independently checked on restore.
    room = Room(configuration_version=1)
    if room.game.content_identity != selected.snapshot()['identity']:
        raise ValueError('default room selection differs')
    if room.game.content_identity.get('preset_id') != 'current-practice':
        raise ValueError('unsupported default preset')
    if type(room.model.feature_version) is not int or room.model.feature_version != 3:
        raise ValueError('default policy feature version differs')
    encoded = encode_checkpoint(room.model, room.game.content_identity)
    payload = json.loads(encoded)
    if (type(payload) is not dict or type(payload.get('feature_version')) is not int
            or payload['feature_version'] != 3):
        raise ValueError('encoded policy feature version differs')
    restored = decode_checkpoint(encoded, room.game.content_identity)
    if type(restored.feature_version) is not int or restored.feature_version != 3:
        raise ValueError('restored policy feature version differs')
    if encode_checkpoint(restored, room.game.content_identity) != encoded:
        raise ValueError('default policy codec differs')
    for method in (RoomSQLiteStore.create, RoomSQLiteStore.open):
        if inspect.signature(method).parameters['schema_version'].default != 2:
            raise ValueError('default room storage version differs')
    content = {'runtime': selected.snapshot(),
               'legacy_injections': selected.legacy_injections,
               'default_legacy_data': load_content().make_legacy_data(),
               'attribute_score_table': load_score_table()}
    contract = BEHAVIOR_CONTRACT if storage_version == 2 else dict(
        BEHAVIOR_CONTRACT,
        public_capabilities='fixed-origin-room-durable-training/v1',
        storage='sqlite-room-v3-training-payloads',
        policy_codec='tiny-policy-weights/v1-default-v3-and-story-v4-only',
        training='authenticated-jobs-models-reports/v1')
    behavior_format = BEHAVIOR_FORMAT if storage_version == 2 else 'practice-durable-contract-v3'
    content_format = CONTENT_FORMAT if storage_version == 2 else 'practice-durable-selection-v3'
    if configuration_version == 2:
        rules = resolve_runtime(None, RULES_PRESET, include_cards=True)
        if rules.snapshot()['identity'] != RULES_IDENTITY or rules.legacy_injections:
            raise ValueError('rules selection differs from the admitted identity')
        from practice_room.policies.legacy import RulesTinyPolicy
        from practice_room.policies.checkpoint import encode_rules_checkpoint, decode_rules_checkpoint
        rules_model = RulesTinyPolicy(0)
        rules_bytes = encode_rules_checkpoint(rules_model, RULES_IDENTITY)
        rules_payload = json.loads(rules_bytes)
        if (type(rules_payload) is not dict
                or rules_payload.get('schema') != 'tiny-policy-weights/v1'
                or rules_payload.get('model') != 'practice_room.policies.legacy.RulesTinyPolicy'
                or type(rules_payload.get('feature_version')) is not int
                or rules_payload['feature_version'] != 5
                or rules_payload.get('content_identity') != RULES_IDENTITY):
            raise ValueError('rules policy codec differs')
        restored_rules = decode_rules_checkpoint(rules_bytes, RULES_IDENTITY)
        if encode_rules_checkpoint(restored_rules, RULES_IDENTITY) != rules_bytes:
            raise ValueError('rules policy codec roundtrip differs')
        # Bind actual selected data, goals, effects and versioned semantics, not
        # only a preset name. The old V2/V3 inputs above remain byte-compatible.
        story = resolve_runtime(None, 'chrono-stories-practice-v1', include_cards=True)
        content = dict(content, configuration_version=2,
                       additional_runtime=[story.snapshot(), rules.snapshot()],
                       rules_legacy_data=load_content(ROOT / 'content-island-rules').make_legacy_data(RULES_PRESET))
        contract = dict(contract, configuration='practice-config.v2',
                        room_seal='configuration_version=2',
                        runtime='default-story-island-rules-runtime/v1',
                        policy_codec='tiny-policy-weights/v1-default-v3-story-v4-rules-v5-only',
                        card_effect_behavior=RULES_IDENTITY['card_effect_behavior'],
                        inheritance_effect_behavior=RULES_IDENTITY['inheritance_effect_behavior'])
        behavior_format, content_format = RULES_BEHAVIOR_FORMAT, RULES_CONTENT_FORMAT
    return (behavior_format + ':' + hashlib.sha256(_canonical(contract)).hexdigest(),
            content_format + ':' + hashlib.sha256(_canonical(content)).hexdigest())


def configuration_for_manifest(manifest, storage_version):
    """Choose one exact contract after the caller verifies the private manifest.

    Do not probe-open stores or evaluate the new bundle for legacy archives.
    Bootstrap still authenticates identity, schema and the chosen factory seal.
    """
    return contract_for_manifest(manifest, storage_version)[0]


def contract_for_manifest(manifest, storage_version):
    """Resolve only a verified manifest's exact complete pair; never open a store."""
    if type(storage_version) is not int or storage_version not in (2, 3):
        raise ValueError('unsupported storage version')
    pair = (manifest['behavior_id'], manifest['content_id'])
    # Prefixes avoid evaluating unrelated content; acceptance is full equality.
    contracts = [(1, None, BEHAVIOR_FORMAT if storage_version == 2 else 'practice-durable-contract-v3')]
    if storage_version == 3:
        contracts += [(2, None, RULES_BEHAVIOR_FORMAT),
                      (3, None, 'practice-durable-unified-contract-v1'),
                      (3, TURN1_NO_MIXED_POOL, 'practice-durable-unified-contract-v2'),
                      (3, CHRISTMAS_USER_CONFIRMED_V2, 'practice-durable-unified-contract-v3'),
                      (3, CHRISTMAS_FIXED_GATES_V3, 'practice-durable-unified-contract-v4'),
                      (3, OPTIONAL_G1_TOP3_V4, 'practice-durable-unified-contract-v5')]
    for configuration, episode_behavior, prefix in contracts:
        if (type(pair[0]) is str and pair[0].startswith(prefix + ':')
                and pair == identifiers(storage_version, configuration, episode_behavior=episode_behavior)):
            return configuration, episode_behavior
    raise ValueError('unsupported or mismatched archive contract')


class _ConfigurationV1Factory:
    def __init__(self, storage_version):
        self._storage_version = storage_version

    def _storage_options(self, storage_version):
        if type(storage_version) is not int or storage_version != self._storage_version:
            raise ValueError('configuration v1 factory storage version differs')
        # Bootstrap does not send a storage argument for the historical V2 API.
        return {'storage_version': 3} if storage_version == 3 else {}

    def create(self, path, *, storage_version=2, **kwargs):
        return DurableRoom.create(path, configuration_version=1,
                                  **self._storage_options(storage_version), **kwargs)

    def open(self, path, *, storage_version=2, **kwargs):
        return DurableRoom.open(path, configuration_version=1,
                                **self._storage_options(storage_version), **kwargs)


class _ConfigurationV3Factory:
    def __init__(self, episode_behavior):
        self._episode_behavior = episode_behavior

    def _check(self, storage_version, kwargs):
        if type(storage_version) is not int or storage_version != 3:
            raise ValueError('configuration v3 requires storage v3')
        if ((kwargs.get('behavior_id'), kwargs.get('content_id')) !=
                identifiers(3, 3, episode_behavior=self._episode_behavior)):
            raise ValueError('factory archive contract differs')

    def create(self, path, *, storage_version, **kwargs):
        self._check(storage_version, kwargs)
        return DurableRoom.create(path, storage_version=storage_version, configuration_version=3,
                                  episode_behavior=self._episode_behavior, **kwargs)

    def open(self, path, *, storage_version, **kwargs):
        self._check(storage_version, kwargs)
        return DurableRoom.open(path, storage_version=storage_version, configuration_version=3,
                                episode_behavior=self._episode_behavior, **kwargs)


class _ConfigurationV2Factory:
    @staticmethod
    def create(path, *, storage_version, **kwargs):
        if type(storage_version) is not int or storage_version != 3:
            raise ValueError('configuration v2 requires storage v3')
        return DurableRoom.create(path, storage_version=3, configuration_version=2, **kwargs)

    @staticmethod
    def open(path, *, storage_version, **kwargs):
        if type(storage_version) is not int or storage_version != 3:
            raise ValueError('configuration v2 requires storage v3')
        return DurableRoom.open(path, storage_version=3, configuration_version=2, **kwargs)


def factory_for(storage_version, configuration_version, *, episode_behavior=None):
    if (type(storage_version) is not int or storage_version not in (2, 3)
            or type(configuration_version) is not int or configuration_version not in (1, 2, 3)
            or (configuration_version >= 2 and storage_version != 3)):
        raise ValueError('unsupported storage/configuration combination')
    if episode_behavior is not None:
        from practice_room.unified_config import IDENTITY
        if configuration_version != 3:
            raise ValueError('episode behavior requires configuration 3')
        require_episode_behavior(episode_behavior, IDENTITY)
    # Validate the concrete dependency API before bootstrap can create files.
    # Bind the actual versioned call shape; the configuration default is irrelevant.
    for method in ('create', 'open'):
        try:
            signature = inspect.signature(getattr(DurableRoom, method))
            for name in ('configuration_version', 'storage_version'):
                if signature.parameters[name].kind not in (inspect.Parameter.KEYWORD_ONLY,
                                                           inspect.Parameter.POSITIONAL_OR_KEYWORD):
                    raise ValueError('version must accept an explicit keyword')
            options = {'storage_version': 3} if storage_version == 3 else {}
            if storage_version == 2 and (type(signature.parameters['storage_version'].default) is not int
                                         or signature.parameters['storage_version'].default != 2):
                raise ValueError('storage v2 must work without a version keyword')
            signature.bind(None, room_id=None, key=None, token=None, behavior_id=None, content_id=None,
                           configuration_version=configuration_version, **options)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError('versioned durable factory API unavailable') from exc
    if configuration_version == 1:
        return _ConfigurationV1Factory(storage_version)
    return _ConfigurationV3Factory(episode_behavior) if configuration_version == 3 else _ConfigurationV2Factory


def _launch_contract(path, *, port, initialize, storage_version, configuration_version,
                     expected_pair=None):
    """Internal expectation is comparison-only, never a version selector."""
    if (type(storage_version) is not int or storage_version not in (2, 3)
            or type(configuration_version) is not int or configuration_version not in (1, 2, 3)
            or configuration_version >= 2 and storage_version != 3):
        raise ValueError('unsupported storage/configuration combination')
    if initialize:
        if (storage_version, configuration_version) != (3, 3):
            raise ValueError('new profiles require unified storage3/config3')
        episode_behavior = CURRENT_EPISODE_BEHAVIOR
        pair = identifiers(3, 3, episode_behavior=episode_behavior)
    else:
        # Repeat canonical manifest/markers/origin/storage validation independently.
        # Bootstrap repeats it under the original owner before opening the DB.
        from open_practice import _stored_manifest
        manifest, stored_version = _stored_manifest(path, port)
        configuration, episode_behavior = contract_for_manifest(manifest, stored_version)
        if stored_version != storage_version or configuration != configuration_version:
            raise ValueError('archive and requested numeric versions differ')
        pair = (manifest['behavior_id'], manifest['content_id'])
    if expected_pair is not None and tuple(expected_pair) != pair:
        raise ValueError('parent and child archive contracts differ')
    return pair, episode_behavior


class CliFailure(Exception):
    """A fixed, non-sensitive diagnostic suitable for the CLI."""



class _OwnedRoom:
    def __init__(self, handle):
        self._handle = handle
    def __getattr__(self, name):
        return getattr(self._handle.room, name)
    def close(self):
        self._handle.close()


def run(args):
    try:
        path = verify_directory(args.data_dir, args.trusted_parent, args.init)
    except Exception as exc:
        raise CliFailure('directory invalid, inaccessible, or not private; data was not rebuilt') from exc
    try:
        version = args.storage_version
        expected_behavior = getattr(args, '_expected_behavior_id', None)
        expected_content = getattr(args, '_expected_content_id', None)
        if (expected_behavior is None) != (expected_content is None):
            raise ValueError('incomplete parent contract expectation')
        pair, episode_behavior = _launch_contract(
            path, port=args.port, initialize=args.init, storage_version=version,
            configuration_version=args.configuration_version,
            expected_pair=None if expected_behavior is None else (expected_behavior, expected_content))
        behavior, content = pair
        factory = factory_for(version, args.configuration_version, episode_behavior=episode_behavior)
    except Exception as exc:
        raise CliFailure('selected content invalid or unavailable; data was not rebuilt') from exc
    try:
        handle = bootstrap(path, port=args.port, behavior_id=behavior, content_id=content,
                           factory=factory, allow_init=args.init, storage_version=version)
    except OwnerBusyError as exc:
        raise CliFailure('directory is already in use; data was not rebuilt') from exc
    except BootstrapError as exc:
        raise CliFailure('archive manifest or directory invalid, or version, selected content, or fixed port differs; data was not rebuilt') from exc
    except Exception as exc:
        raise CliFailure('archive corrupt, unsupported, or inaccessible; data was not rebuilt') from exc
    server = None
    try:
        # Validate the new directory and inherited descriptors before binding.
        try:
            verify_directory(path, args.trusted_parent, False)
        except Exception as exc:
            raise CliFailure('directory invalid, inaccessible, or not private; data was not rebuilt') from exc
        try:
            server = create_server(args.port, _OwnedRoom(handle), fixed_origin=True,
                                   close_room=True, public_id=handle.public_id[:32], durable=True)
        except OSError as exc:
            raise CliFailure('fixed port unavailable; data was not rebuilt') from exc
        print(f'READY {handle.origin} {handle.public_id[:32]}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    finally:
        if server is None:
            handle.close()
        else:
            server.server_close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--trusted-parent', required=True)
    parser.add_argument('--port', required=True, type=int)
    parser.add_argument('--init', action='store_true')
    parser.add_argument('--storage-version', type=int, choices=(2, 3), default=3)
    parser.add_argument('--configuration-version', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--_expected-behavior-id', help=argparse.SUPPRESS)
    parser.add_argument('--_expected-content-id', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.init and (args.storage_version, args.configuration_version) != (3, 3):
        parser.error('new profiles require unified storage3/config3; legacy open only')
    if not 1 <= args.port <= 65535:
        parser.error('port must be fixed in 1..65535')
    try:
        if sys.platform == 'win32':
            signal.signal(signal.SIGBREAK, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        run(args)
    except CliFailure as exc:
        print('durable server failed: ' + str(exc), file=sys.stderr, flush=True)
        return 1
    except Exception:
        # Never print arbitrary exception text, local paths, or credentials.
        print('durable server failed: unexpected error; data was not rebuilt', file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

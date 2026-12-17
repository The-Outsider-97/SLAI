"""Local trusted-operator CLI. Remote or untrusted users use an authenticated service instead.

Whoever can run this against a service directory holds the service identity.
Passwords and passphrases are only ever read from a hidden terminal prompt.
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import warnings
from pathlib import Path

from .communication_security import decode_key, write_private_bytes
from .communication_storage import CommunicationJournal
from .communication_types import CommunicationIntegrityError, UpgradeRequired

_FILTERS = ('agent', 'session', 'kind', 'task', 'correlation', 'classification', 'record-id', 'sender',
            'recipient', 'since', 'until', 'order')


def _scope(parser):
    parser.add_argument('--agents', nargs='+', required=True)
    parser.add_argument('--sessions', nargs='+', required=True)
    parser.add_argument('--kinds', nargs='+', required=True)
    parser.add_argument('--classifications', nargs='+', required=True)
    parser.add_argument('--tasks', nargs='+', help="optional; omit for every task")


def _scope_value(args) -> dict:
    scope = {k: getattr(args, k) for k in ('agents', 'sessions', 'kinds', 'classifications')}
    if args.tasks is not None:
        scope['tasks'] = args.tasks
    return scope


def _hidden_input(prompt: str) -> str:
    with warnings.catch_warnings():
        warnings.simplefilter('error', getpass.GetPassWarning)
        try:
            return getpass.getpass(prompt)
        except (getpass.GetPassWarning, EOFError):
            raise PermissionError('A terminal with hidden input is required') from None


def _passphrase(user):
    value = _hidden_input(f'New passphrase for {user}: ')
    if value != _hidden_input('Confirm passphrase: '):
        raise ValueError('Passphrases do not match')
    return value


def _print(value) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def _filters(args) -> dict:
    values = {flag.replace('-', '_'): getattr(args, flag.replace('-', '_')) for flag in _FILTERS}
    return {key: value for key, value in values.items() if value is not None}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--service-dir', type=Path, required=True)
    parser.add_argument('--trusted-root', default=os.getenv('SLAI_COMM_TRUSTED_ROOT'))
    parser.add_argument('--credentials', type=Path, default=os.getenv('SLAI_COMM_CREDENTIALS'),
                        help='machine credential file, if kept outside the service directory')
    parser.add_argument('--anchor-dir', type=Path, default=os.getenv('SLAI_COMM_ANCHOR_DIR'),
                        help='independent location for ledger anchors')
    sub = parser.add_subparsers(dest='command', required=True)

    def command(name, *, user=False, apply=False, **kwargs):
        item = sub.add_parser(name, **kwargs)
        if user:
            item.add_argument('--user', required=True)
        if apply:
            item.add_argument('--apply', action='store_true', help='without this flag nothing changes')
        return item

    command('init')
    add = command('add-user', user=True); _scope(add)
    add.add_argument('--permissions', nargs='*', default=['read'])
    add.add_argument('--expires-at')
    add.add_argument('--principal-id', help='bind logins to a verified SLAI human identity')
    _scope(command('set-scope', user=True))
    command('set-permissions', user=True).add_argument('--permissions', nargs='*', required=True)
    command('set-expiry', user=True).add_argument('--expires-at', required=True, help="ISO 8601, or 'never'")
    command('rotate-password', user=True).add_argument('--reactivate', action='store_true')
    command('change-password', user=True)
    command('revoke-user', user=True)
    command('end-sessions', user=True)

    command('rotate-keys')
    for name in ('revoke-epoch', 'rewrap-epoch', 'destroy-epoch'):
        command(name).add_argument('--epoch', required=True)
    command('rotate-root', help='replace the root signing and state keys; prints the new pin')

    command('retention').add_argument('--rule', action='append', default=None, metavar='CLASSIFICATION:KIND:DAYS')
    hold = command('hold')
    hold.add_argument('--type', required=True, choices=['agent', 'session', 'task', 'record', 'all'])
    hold.add_argument('--value', required=True)
    hold.add_argument('--reason', required=True, help='a reference such as a case number')
    command('release-hold').add_argument('--id', required=True)
    command('purge', apply=True)
    erase = command('erase', apply=True)
    erase.add_argument('--record-id', action='append', required=True, dest='record_ids')
    erase.add_argument('--reason', required=True, help='a request reference, not personal details')
    command('find-subject', help='record IDs mentioning a term that you type at a hidden prompt')

    command('status')
    audit = command('audit'); audit.add_argument('--limit', type=int, default=100); audit.add_argument('--after')
    verify = command('verify'); verify.add_argument('--anchor-file', type=Path); verify.add_argument('--shallow', action='store_true')
    command('anchor', help='write an anchor and print the checkpoint to keep elsewhere')
    command('recover', apply=True)
    command('rebuild-index')
    command('upgrade', apply=True).add_argument('--backup-to', type=Path)

    command('backup').add_argument('--destination', type=Path, required=True)
    command('backup-checkpoint')
    command('verify-backup').add_argument('--expected', required=True)
    command('export-tombstones').add_argument('--destination', type=Path, required=True)
    command('reconcile-tombstones', apply=True).add_argument('--source', type=Path, required=True)

    for name in ('view', 'export'):
        item = command(name, user=True)
        for flag in _FILTERS:
            item.add_argument('--' + flag)
        item.add_argument('--limit', type=int, default=100 if name == 'view' else 1000)
        if name == 'view':
            item.add_argument('--after')
        else:
            item.add_argument('--output', type=Path, required=True)

    imported = command('import-record', apply=True)
    imported.add_argument('--source', required=True, type=Path)
    imported.add_argument('--source-signer', required=True)
    imported.add_argument('--approved-sha256', required=True)

    migrate = command('migrate', apply=True, help='import older JSON/SQLite records; dry run by default')
    migrate.add_argument('--kind', required=True,
                         choices=['project-coordination', 'quality-journal', 'safety-audit', 'dialogue-context'])
    migrate.add_argument('--source', required=True, type=Path)
    migrate.add_argument('--backup-dir', type=Path)
    migrate.add_argument('--after-rollback', type=Path)
    command('migrate-verify').add_argument('--manifest', required=True, type=Path)
    command('migrate-rollback', apply=True).add_argument('--manifest', required=True, type=Path)
    restore = command('migrate-restore')
    restore.add_argument('--manifest', required=True, type=Path)
    restore.add_argument('--destination', required=True, type=Path)
    return parser


def _run(args) -> int:
    name = args.command
    if name == 'init':
        print('Pin this public root fingerprint independently:',
              CommunicationJournal.initialize(args.service_dir, credentials_path=args.credentials))
        return 0
    if not args.trusted_root:
        raise ValueError('Root fingerprint required')
    journal = CommunicationJournal(args.service_dir, args.trusted_root, credentials_path=args.credentials,
                                   anchor_dir=args.anchor_dir)
    read_policy = None
    if name in ('view', 'export'):
        # Reading is a disclosure: when Governance policy is on for this host it applies to the CLI as well.
        from .communication_host import HostSettings, operator_policies, settings_from_config
        settings = settings_from_config()
        if settings.mode != 'off':
            settings = HostSettings(**{**settings.__dict__, 'service_dir': str(args.service_dir),
                                       'trusted_root': args.trusted_root,
                                       'credentials': str(args.credentials) if args.credentials else None,
                                       'anchor_dir': str(args.anchor_dir) if args.anchor_dir else None})
            host = operator_policies(settings)
            if host is not None:
                journal, read_policy = host.journal, host.read_policy('communication_cli')
    if name == 'add-user':
        journal.add_user(args.user, _passphrase(args.user), _scope_value(args), permissions=args.permissions,
                         expires_at=args.expires_at, principal_id=args.principal_id)
    elif name == 'set-scope':
        journal.set_scope(args.user, _scope_value(args))
    elif name == 'set-permissions':
        journal.set_permissions(args.user, args.permissions)
    elif name == 'set-expiry':
        journal.set_expiry(args.user, None if args.expires_at == 'never' else args.expires_at)
    elif name == 'rotate-password':
        journal.rotate_password(args.user, _passphrase(args.user), reactivate=args.reactivate)
    elif name == 'change-password':
        journal.change_password(args.user, _hidden_input('Current passphrase: '), _passphrase(args.user))
    elif name == 'revoke-user':
        journal.revoke_user(args.user)
    elif name == 'end-sessions':
        journal.end_user_sessions(args.user)
    elif name == 'rotate-keys':
        print('Current epoch:', journal.rotate_keys())
    elif name == 'revoke-epoch':
        journal.revoke_epoch(args.epoch)
    elif name == 'rewrap-epoch':
        print('Records re-encrypted:', journal.rewrap_epoch(args.epoch))
    elif name == 'destroy-epoch':
        journal.destroy_epoch(args.epoch)
    elif name == 'rotate-root':
        print('New root fingerprint; pin it independently:', journal.rotate_root())
    elif name == 'retention':
        if args.rule is None:
            _print(journal.status()['retention'])
        else:
            rules = []
            for text in args.rule:
                if text == 'none':
                    continue
                classification, kind, days = text.split(':')
                rules.append(dict(classification=classification, kind=kind, max_age_days=int(days)))
            journal.set_retention(rules)
    elif name == 'hold':
        print('Hold:', journal.place_hold(args.type, args.value, args.reason))
    elif name == 'release-hold':
        journal.release_hold(args.id)
    elif name == 'purge':
        _print(journal.purge(apply=args.apply))
    elif name == 'erase':
        _print(journal.erase(args.record_ids, args.reason, apply=args.apply))
    elif name == 'find-subject':
        _print(journal.find_subject_records(_hidden_input('Term to find: ')))
    elif name == 'status':
        _print(journal.status())
    elif name == 'audit':
        _print(journal.read_audit(limit=args.limit, after=args.after))
    elif name == 'verify':
        anchor = json.loads(args.anchor_file.read_text(encoding='utf-8')) if args.anchor_file else None
        report = journal.verify(deep=not args.shallow, anchor=anchor)
        _print(report)
        return 0 if report['ok'] else 2
    elif name == 'anchor':
        _print(journal.anchor())
    elif name == 'recover':
        _print(journal.recover(apply=args.apply))
    elif name == 'rebuild-index':
        print('Indexed records:', journal.rebuild_index())
    elif name == 'upgrade':
        _print(journal.upgrade(apply=args.apply, backup_to=args.backup_to))
    elif name == 'backup':
        _print(journal.backup(args.destination))
    elif name == 'backup-checkpoint':
        print(journal.backup_checkpoint())
    elif name == 'verify-backup':
        journal.backup_checkpoint(args.expected)
        print('Backup matches the supplied checkpoint.')
    elif name == 'export-tombstones':
        print('Tombstones written:', journal.export_tombstones(args.destination))
    elif name == 'reconcile-tombstones':
        _print(journal.reconcile_tombstones(args.source, apply=args.apply))
    elif name == 'view':
        _print(journal.view(args.user, _hidden_input('Passphrase: '), limit=args.limit, after=args.after,
                            authorize_read=read_policy, **_filters(args)))
    elif name == 'export':
        if args.output.exists():
            raise FileExistsError('Output exists')
        token = journal.login(args.user, _hidden_input('Passphrase: '))['token']
        try:
            result = journal.export(token, _passphrase('the export file'), limit=args.limit,
                                    authorize_read=read_policy, **_filters(args))
        finally:
            journal.logout(token)
        write_private_bytes(args.output, result['package'])
        _print({'records': result['count'], 'sha256': result['sha256'], 'file': str(args.output)})
    elif name == 'import-record':
        _print(journal.import_signed_record(
            args.source, source_key=decode_key(_hidden_input('Source X25519 private key (base64): ')),
            source_signer=args.source_signer, approved_sha256=args.approved_sha256, apply=args.apply))
    else:
        from . import communication_migration as migration
        if name == 'migrate':
            passphrase = _passphrase('the migration backup') if args.apply else None
            _print(migration.migrate(journal, args.kind, args.source, backup_dir=args.backup_dir,
                                     passphrase=passphrase, apply=args.apply, after_rollback=args.after_rollback))
        elif name == 'migrate-verify':
            report = migration.verify_migration(journal, args.manifest)
            _print(report)
            return 0 if report['ok'] else 2
        elif name == 'migrate-rollback':
            _print(migration.rollback_migration(journal, args.manifest, apply=args.apply))
        elif name == 'migrate-restore':
            migration.restore_original(args.manifest, _hidden_input('Backup passphrase: '), args.destination,
                                       trusted_root=args.trusted_root)
            print('Restored.')
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _run(args)
    except UpgradeRequired:
        print('This service uses an older format. Stop it, then run: upgrade (preview), '
              'upgrade --apply --backup-to <new directory>.')
        return 1
    except CommunicationIntegrityError as exc:
        print(f'Integrity failure: {exc}. Do not modify the service; preserve it and run verify.')
        return 2
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f'Communication operation failed ({type(exc).__name__}). Check credentials, permissions and inputs; '
              'inspect status/audit before retrying administrative changes.')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

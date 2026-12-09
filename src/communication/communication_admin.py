"""Named administrators: least privilege, no self-modification and two-person approval.

An AdministratorSession is a login session of a communication account. Every
call re-validates the session and its permission under the service lock, so a
revocation applies immediately. A Governance hook can only add refusals.
OS operators keep the direct journal methods as the audited recovery path.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Callable
from uuid import uuid4

from .communication_security import username
from .communication_storage import CommunicationJournal
from .communication_types import message_id

APPROVAL_TTL_SECONDS = 24 * 3600
MAX_PENDING_APPROVALS = 100


@dataclass(frozen=True)
class AdminAction:
    permission: str
    two_person: bool
    method: str
    target: str | None = None    # parameter naming the affected account, epoch or hold
    parameters: tuple[str, ...] = ()    # the only arguments an administrator may supply


ACTIONS: dict[str, AdminAction] = {
    'add_user': AdminAction('accounts.manage', True, 'add_user', 'user',
                       parameters=('user', 'password', 'scope', 'permissions', 'expires_at', 'principal_id')),
    'rotate_password': AdminAction('accounts.manage', True, 'rotate_password', 'user',
                       parameters=('user', 'password', 'reactivate')),
    'revoke_user': AdminAction('accounts.manage', False, 'revoke_user', 'user', parameters=('user',)),
    'set_scope': AdminAction('accounts.manage', True, 'set_scope', 'user', parameters=('user', 'scope')),
    'set_permissions': AdminAction('accounts.manage', True, 'set_permissions', 'user',
                       parameters=('user', 'permissions')),
    'set_expiry': AdminAction('accounts.manage', True, 'set_expiry', 'user', parameters=('user', 'expires_at')),
    'end_sessions': AdminAction('accounts.manage', False, 'end_user_sessions', 'user', parameters=('user',)),
    'rotate_keys': AdminAction('keys.manage', False, 'rotate_keys'),
    'revoke_epoch': AdminAction('keys.manage', True, 'revoke_epoch', 'epoch', parameters=('epoch',)),
    'rewrap_epoch': AdminAction('keys.manage', False, 'rewrap_epoch', 'epoch', parameters=('epoch',)),
    'destroy_epoch': AdminAction('keys.manage', True, 'destroy_epoch', 'epoch', parameters=('epoch',)),
    'set_retention': AdminAction('retention.manage', True, 'set_retention', parameters=('rules',)),
    'place_hold': AdminAction('retention.manage', False, 'place_hold', 'value',
                       parameters=('hold_type', 'value', 'reason')),
    'release_hold': AdminAction('retention.manage', True, 'release_hold', 'hold_id', parameters=('hold_id',)),
    'purge': AdminAction('retention.manage', True, 'purge'),
    'erase': AdminAction('retention.manage', True, 'erase', parameters=('record_ids', 'reason')),
}
_ACCOUNT_ACTIONS = frozenset(name for name, action in ACTIONS.items() if action.target == 'user')
_SECRET_PARAMETERS = frozenset({'password'})
_ADMIN_PERMISSIONS = frozenset({action.permission for action in ACTIONS.values()} | {'integrity.verify'})


def _public(parameters: dict) -> dict:
    return {key: value for key, value in parameters.items() if key not in _SECRET_PARAMETERS}


def _digest(action: str, parameters: dict) -> str:
    body = json.dumps([action, _public(parameters)], sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(body.encode('utf-8')).hexdigest()


class AdministratorSession:
    def __init__(self, journal: CommunicationJournal, token: str, *,
                 governance: Callable[[str, str, str], bool] | None = None):
        self._journal = journal
        self._token = token
        self._governance = governance
        self.user = journal.session_info(token)['user']

    def _check(self, state: dict, permission: str | None, action: str, target: str) -> dict:
        """Current session, permission and policy. Call under the service lock."""
        user, account = self._journal.store.resolve_session(state, self._token)
        if user != self.user or account['must_change']:
            raise PermissionError('Administrator session is not usable')
        if permission is not None and permission not in account['permissions']:
            raise PermissionError('Administrator lacks the required permission')
        if permission is None and not _ADMIN_PERMISSIONS & set(account['permissions']):
            raise PermissionError('Not an administrator')
        if action in _ACCOUNT_ACTIONS and target == user:
            raise PermissionError('Administrators cannot change their own account')
        if self._governance is not None:
            try:
                allowed = self._governance(user, action, target)
            except Exception as exc:
                raise PermissionError('Governance could not evaluate the administrative action') from exc
            if allowed is not True:
                raise PermissionError('Governance refused the administrative action')
        return account

    def _prepare(self, action: str, parameters: dict) -> tuple[AdminAction, str]:
        spec = ACTIONS.get(action)
        if spec is None:
            raise ValueError('Unknown administrative action')
        if set(parameters) - set(spec.parameters):
            # for example purge(now=...) would move the retention clock
            raise ValueError('Unsupported parameter for this action')
        target = str(parameters.get(spec.target, '')) if spec.target else action
        if spec.target == 'user':
            username(target)
        return spec, target

    def request(self, action: str, parameters: dict) -> str:
        """Ask for a second administrator's approval of exactly these parameters (never a password)."""
        spec, target = self._prepare(action, parameters)
        if not spec.two_person:
            raise ValueError('This action needs no approval')
        approval = uuid4().hex

        def mutate(state: dict) -> None:
            now = time.time()
            approvals = {k: v for k, v in state['approvals'].items() if v['expires'] > now}
            if len(approvals) >= MAX_PENDING_APPROVALS:
                raise ValueError('Too many pending approvals')
            approvals[approval] = dict(action=action, target=target, digest=_digest(action, parameters),
                                       parameters=_public(parameters), requested_by=self.user,
                                       expires=now + APPROVAL_TTL_SECONDS, approved_by=None)
            state['approvals'] = approvals

        self._journal._change('request_approval', approval, mutate, actor=self.user,
                              precheck=lambda state: self._check(state, spec.permission, action, target),
                              details={'action': action, 'subject': target})
        return approval

    def approve(self, approval_id: str) -> None:
        message_id(approval_id)

        def check(state: dict) -> None:
            item = state['approvals'].get(approval_id)
            if not item or item['expires'] <= time.time() or item['approved_by']:
                raise PermissionError('Approval request is unknown, expired or already decided')
            if item['requested_by'] == self.user:
                raise PermissionError('A second administrator must approve')
            self._check(state, ACTIONS[item['action']].permission, item['action'], item['target'])

        def mutate(state: dict) -> None:
            state['approvals'][approval_id]['approved_by'] = self.user

        self._journal._change('approve', approval_id, mutate, actor=self.user, precheck=check)

    def cancel(self, approval_id: str) -> None:
        """Withdraw or reject a pending request."""
        message_id(approval_id)

        def check(state: dict) -> None:
            item = state['approvals'].get(approval_id)
            if not item:
                raise PermissionError('Approval request is unknown')
            self._check(state, ACTIONS[item['action']].permission, 'cancel_approval', item['target'])

        self._journal._change('cancel_approval', approval_id,
                              lambda state: state['approvals'].pop(approval_id), actor=self.user, precheck=check)

    def _consume(self, approval_id: str | None, action: str, spec: AdminAction, target: str,
                 parameters: dict) -> None:
        message_id(approval_id or '0' * 32)

        def check(state: dict) -> None:
            self._check(state, spec.permission, action, target)
            item = state['approvals'].get(approval_id)
            if (not item or item['expires'] <= time.time() or not item['approved_by']
                    or item['requested_by'] != self.user or item['digest'] != _digest(action, parameters)):
                raise PermissionError('This action needs a matching approval from a second administrator')
            approver = state['accounts'].get(item['approved_by'])
            if (not approver or approver['status'] != 'active' or spec.permission not in approver['permissions']):
                raise PermissionError('The approver no longer holds the required permission')

        self._journal._change('use_approval', approval_id or 'missing',
                              lambda state: state['approvals'].pop(approval_id), actor=self.user,
                              precheck=check, details={'action': action, 'subject': target})

    def perform(self, action: str, parameters: dict | None = None, *, approval_id: str | None = None,
                apply: bool = True) -> Any:
        """Execute one action. purge/erase with apply=False only preview and need no approval."""
        parameters = dict(parameters or {})
        spec, target = self._prepare(action, parameters)
        preview = action in ('purge', 'erase') and not apply
        if spec.two_person and not preview:
            self._consume(approval_id, action, spec, target, parameters)
        arguments = dict(parameters, actor=self.user,
                         precheck=lambda state: self._check(state, spec.permission, action, target))
        if action in ('purge', 'erase'):
            arguments['apply'] = apply
        return getattr(self._journal, spec.method)(**arguments)

    def overview(self) -> dict:
        """Accounts, epochs, retention and pending approvals, limited to what the role needs."""
        with self._journal.store.locked():
            state = self._journal._state()
            account = self._check(state, None, 'overview', 'service')
            full = self._journal._status(state)
            permissions = set(account['permissions'])
            result = {'revision': full['revision'], 'records': full['records'], 'ledger': full['ledger'],
                      'approvals': {k: v for k, v in full['approvals'].items() if v['expires'] > time.time()
                                    and ACTIONS[v['action']].permission in permissions}}
            if 'accounts.manage' in permissions:
                result['accounts'] = full['accounts']
            if 'keys.manage' in permissions:
                result.update(current_epoch=full['current_epoch'], epochs=full['epochs'],
                              root_history=full['root_history'])
            if 'retention.manage' in permissions:
                result['retention'] = full['retention']
            self._journal._audit(state, self.user, 'overview', 'allowed')
            return result

    def verify(self, *, deep: bool = True) -> dict:
        return self._journal.verify(
            deep=deep, actor=self.user,
            precheck=lambda state: self._check(state, 'integrity.verify', 'verify', 'service'))

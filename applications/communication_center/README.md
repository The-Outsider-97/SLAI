# SLAI Communication Center

An authenticated, local web interface to SLAI Communication (`src/communication/`). The browser talks to this process; this
process asks the protected journal. It stores no records, credentials or sessions of its own, and it never gives a browser
archive keys or file access.

## Run

```text
python -m applications.communication_center --build            # once, needs Node and TypeScript
python -m applications.communication_center --service-dir <dir> --trusted-root <fingerprint> \
       [--credentials <machine secrets file>] [--anchor-dir <separate protected folder>] [--governance-state <dir>]
```

`SLAI_COMM_SERVICE_DIR`, `SLAI_COMM_TRUSTED_ROOT`, `SLAI_COMM_CREDENTIALS`, `SLAI_COMM_ANCHOR_DIR` and
`SLAI_GOVERNANCE_STATE` supply the same values. Create the service and the first accounts with `python -m src.communication`.
Run the process as the identity that owns the service directory. People who use the interface need no access to that directory.

## What an account sees

| Permission | Interface |
|---|---|
| `read` | Timeline, agent graph, session reconstruction, search, message detail with integrity status |
| `export` | Export of the matching records as a signed SLDC package encrypted with a passphrase the person chooses |
| `audit.read` | Audit events, newest first |
| `accounts.manage` | Accounts: add, scope, permissions, expiry, passphrase reset, revoke, end sessions |
| `keys.manage` | Key epochs: rotate, re-encrypt, request revocation or destruction |
| `retention.manage` | Retention rules, legal holds, purge and erasure with preview |
| `integrity.verify` | Full verification of records, ledger and anchors |

Changes that widen access or destroy data need a second administrator (request, approve, execute). Administrators cannot change
their own account. The root key is rotated only on the host with the command line.

The agent graph and the session view are drawn from the records currently loaded and say how many that is. "Load whole session"
fetches up to 1000 records of one session.

## Security model

* Loopback only. The shared SLAI server requires the launch token, checks `Host` and `Origin`, requires a request marker on
  changes and sends a strict Content-Security-Policy.
* Sign-in creates a journal session (8 hours, 15 minutes idle). Its token is an `HttpOnly`, `SameSite=Strict` cookie. Cookies
  are shared by all ports of `127.0.0.1`, so each request must also carry a proof held only in this page's storage.
  Restarting the application ends every browser session.
* Every disclosure is audited by the journal before data is returned. Scope and permissions are read from current state on every
  request, so revocation applies at once.

## Limits

* One computer. There is no TLS because nothing is served off the loopback interface; do not put it behind a proxy.
* Software running as the same operating-system user as the browser or the service is outside what this protects against.
* Exporting is limited to the journal's result limit; narrow the filters for larger sets.

## Tests

```text
python -m unittest discover -s applications/communication_center/tests -t . -p test_app.py   # HTTP against a real journal
python -m unittest discover -s applications/communication_center/tests -t . -p test_ui.py    # Playwright, Chromium, built client
```

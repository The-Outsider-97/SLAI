"""Shared app functions, with optional services loaded on first use."""

from importlib import import_module

# This is the existing public export contract. Keep it in sync with each
# service __all__; importing an unrelated service must not load optional SDKs.
_EXPORTS_BY_MODULE = {
    'auth': (
        'AuthService',
        'AuthSession',
        'AuthToken',
        'RefreshToken',
        'UserRecord',
    ),
    'codec': (
        'RelayCodecError',
        'RelayFrameCodec',
        'RelayFrameHeader',
        'DecodedRelayFrame',
        'RelayReassembler',
    ),
    'dropdown': (
        'AnimationConfig',
        'DropdownMenu',
        'DropdownOption',
        'EASING_PRESETS',
        'INTERPOLATION_STRATEGIES',
    ),
    'email': (
        'EmailRetryPolicy',
        'EmailPriority',
        'EmailMessage',
        'Attachment',
        'EmailBackend',
        'ConsoleBackend',
        'SMTPBackend',
        'EmailService',
    ),
    'file_transfer': (
        'FileTransferError',
        'FileTransferService',
        'TransferDestinationError',
        'TransferIntegrityError',
        'TransferPolicy',
        'TransferReceipt',
        'TransferSizeError',
        'TransferValidationError',
    ),
    'functions_memory': (
        'CredentialPolicy',
        'PasswordHasher',
        'TTLCache',
        'PortableStore',
    ),
    'loader': (
        'LoaderState',
        'Loader',
        'LoaderContext',
    ),
    'loading': (
        'create_loading_controller',
        'start_loading',
        'update_loading',
        'complete_loading',
    ),
    'payment': (
        'AuthorizationResult',
        'IdempotencyConflictError',
        'IdempotencyEntry',
        'IdempotencyStore',
        'InMemoryIdempotencyStore',
        'InMemoryPaymentRepository',
        'Money',
        'PaymentError',
        'PaymentNotFoundError',
        'PaymentProvider',
        'PaymentProviderError',
        'PaymentRecord',
        'PaymentRepository',
        'PaymentRequest',
        'PaymentService',
        'PaymentStateError',
        'PaymentStatus',
        'PaymentValidationError',
        'ProviderOperationResult',
    ),
    'phone_verification': (
        'OTP_CODE_LENGTH',
        'SMSRetryPolicy',
        'SMSMessage',
        'SMSBackend',
        'ConsoleSMSBackend',
        'TwilioBackend',
        'VerificationRequest',
        'PhoneVerificationService',
        'normalize_phone_number',
        'validate_phone_country',
    ),
    'queries': (
        'QueryError',
        'QueryExecutionError',
        'QueryFilter',
        'QueryOperator',
        'QueryResult',
        'QuerySort',
        'QuerySpec',
        'QueryValidationError',
        'SQLiteQueryService',
        'SortDirection',
    ),
    'ratelimiter': (
        'RateLimiter',
        'RateLimitDecision',
        'InMemoryStore',
        'RedisStore',
    ),
    'search': (
        'BasicAnalyzer',
        'StemAnalyzer',
        'StopwordAnalyzer',
        'SearchResult',
        'SearchEngine',
    ),
    'sidebar': (
        'SidebarSection',
        'SidebarAnimation',
        'Sidebar',
    ),
    'storage': (
        '_require_non_empty_string',
        '_normalize_optional_string',
        '_normalize_metadata',
        '_ensure_binary_fileobj',
        '_normalize_storage_key',
        '_join_storage_key',
        '_sanitize_filename',
        'Storage',
        'LocalStorage',
        'S3Storage',
    ),
    'transport': (
        'TransportType',
        'ChannelStatus',
        'ChannelState',
        'TransportPacket',
        'TransportAdapter',
        'LoRaAdapter',
        'SerialAdapter',
        'MeshAdapter',
        'LTEAdapter',
        'SATCOMAdapter',
        'TransportService',
    ),
    'webhook': (
        'WebhookEvent',
        'WebhookHTTPResponse',
        'WebhookDeliveryResult',
        'WebhookRetryPolicy',
        'WebhookBackend',
        'UrllibWebhookBackend',
        'WebhookService',
        'sign_webhook_payload',
        'verify_webhook_signature',
    ),
}

_EXPORT_MODULE = {name: module for module, names in _EXPORTS_BY_MODULE.items() for name in names}
__all__ = list(_EXPORT_MODULE)


def __getattr__(name):
    module = _EXPORT_MODULE.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))

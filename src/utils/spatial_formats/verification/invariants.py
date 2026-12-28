"""Common and profile-specific semantic invariants; import cycles avoided."""
from ..common.errors import ValidationError, SchemaError, UnsupportedFeatureError
from ..common.helpers import json_safe, MAX_DOCUMENT_NODES
from ..common.units import require_unit
from functools import lru_cache
from pathlib import Path
import json

@lru_cache(maxsize=4)
def _validator(profile):
    """``profile`` selects the current schema or a frozen legacy version."""
    from jsonschema import Draft202012Validator
    directory = Path(__file__).resolve().parents[1] / "schemas"
    schemas = [json.loads((directory / name).read_text())
               for name in ("spatial_core.json", "sdrw.json", "sgeo.json", "sdrw_0_1.json", "sgeo_0_1.json",
                            "sdrw_0_2.json", "sgeo_0_2.json")]
    chosen = next(s for s in schemas if s["$id"].endswith("/" + profile + ".json"))
    try:
        from referencing import Registry, Resource
    except ImportError:                    # jsonschema below 4.18, the last one without a compiled dependency (phones)
        from jsonschema import RefResolver
        store = {schema["$id"]: schema for schema in schemas}
        return Draft202012Validator(chosen, resolver=RefResolver(chosen["$id"], chosen, store=store))
    registry = Registry().with_resources((schema["$id"], Resource.from_contents(schema))
                                         for schema in schemas)
    return Draft202012Validator(chosen, registry=registry)

def _schema_check(profile, document):
    error = next(_validator(profile).iter_errors(document), None)
    if error is not None:
        location = "/".join(map(str, error.absolute_path)) or "document"
        raise SchemaError(error.message, path=location, context={"keyword": error.validator})

def validate_legacy(manifest:dict,document:dict)->None:
    """Validate a hydrated legacy-version pair against that version's frozen schema."""
    from ..container.reader import _manifest
    format_id=_manifest(manifest)
    if not isinstance(document,dict):
        raise ValidationError("document must be a JSON object")
    document=json_safe(document, max_nodes=MAX_DOCUMENT_NODES)
    version = manifest["format_version"]
    if version not in ("0.1.0", "0.2.0"):
        raise UnsupportedFeatureError("unsupported legacy schema version")
    _schema_check(format_id.split(".")[-1] + ("_0_1" if version == "0.1.0" else "_0_2"), document)

def validate_document(manifest:dict,document:dict)->None:
    from ..container.reader import _manifest
    from ..container.versions import CURRENT_VERSION
    format_id=_manifest(manifest)
    if manifest["format_version"]!=CURRENT_VERSION:
        raise UnsupportedFeatureError("legacy format version %s must be migrated before validation"%manifest["format_version"])
    if not isinstance(document,dict):
        raise ValidationError("document must be a JSON object")
    document = json_safe(document, max_nodes=MAX_DOCUMENT_NODES)
    _schema_check(format_id.split(".")[-1],document)
    require_unit(manifest["units"])
    if document.get("document_id")!=manifest["document_id"] or document.get("revision")!=manifest["revision"]:
        raise ValidationError("manifest/document identity and revision must agree")
    if format_id=="slai.sgeo":
        from ..sgeo.scene import Scene
        Scene(**document,unit=manifest["units"],document_kind=manifest["document_kind"])
    else:
        from ..sdrw.drawing import Drawing
        Drawing(**document,unit=manifest["units"])

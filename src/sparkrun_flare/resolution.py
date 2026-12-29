"""Shared published-core/local-core/preparation selection for every frontend."""

import copy
import hashlib
import json
import logging
from pathlib import Path
import re

from .download import PublishedUnavailable, PublishedNetworkFailure, coordinates
from .artifacts import capture_context, with_recipe

logger = logging.getLogger(__name__)


class PublishedInspectionUnavailable(RuntimeError):
    """The verifier cannot report required metadata; do not start a capture."""


def source_mode(context):
    value = (context.options.strategy_options or {}).get("flare_source", "auto")
    if value not in {"auto", "published", "local", "prepare"}:
        raise ValueError("flare source must be auto, published, local or prepare")
    return value


def has_preparation(recipe):
    return "prepare" in (recipe.plugin_item("flare") or {}) and not str(recipe.model).startswith("/")


def publication(context):
    """Resolve the explicit publication, leaving legacy recipe data unchanged."""
    recipe = context.plan.recipe
    repository, revision = coordinates(recipe)
    if revision == "main" and not context.options.dry_run:
        from ._compat import scope_operation
        from sparkrun.plugins import resolve_hf_token
        from sparkrun.utils.fs import atomic_private_write

        scoped, _ = scope_operation(context.plan.cluster, sctx=context.sctx, prepare=False)
        root = Path(getattr(scoped.config, "cache_dir", None) or Path.home() / ".cache/sparkrun")
        path = root / "flare/publications" / (hashlib.sha256(repository.encode()).hexdigest() + ".json")
        if context.plan.offline and context.plan.offline.offline:
            try:
                cached = json.loads(path.read_text())
                if cached["repository"] != repository:
                    raise ValueError("cached publication has the wrong repository")
                revision = cached["revision"]
            except (OSError, KeyError, ValueError) as error:
                raise PublishedNetworkFailure("offline: no immutable published main revision is cached") from error
        else:
            from huggingface_hub import HfApi
            from huggingface_hub.errors import HfHubHTTPError

            try:
                revision = HfApi().model_info(repository, revision="main", token=resolve_hf_token()).sha
            except HfHubHTTPError as error:
                status = getattr(error.response, "status_code", None)
                if status == 404:
                    raise PublishedUnavailable("published repository or revision does not exist: " + repository) from error
                if status in (401, 403):
                    raise RuntimeError("publication authorization denied: HTTP " + str(status)) from error
                raise PublishedNetworkFailure("publication lookup failed: HTTP " + str(status)) from error
            except Exception as error:
                network = (ConnectionError, TimeoutError, OSError)
                try:
                    from httpx import TransportError

                    network += (TransportError,)
                except ImportError:
                    pass
                try:
                    from requests.exceptions import RequestException

                    network += (RequestException,)
                except ImportError:
                    pass
                if not isinstance(error, network):
                    raise
                raise PublishedNetworkFailure("publication lookup failed: " + type(error).__name__) from error
            if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise RuntimeError("published main did not resolve to an immutable HF commit")
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_private_write(path, json.dumps({"repository": repository, "revision": revision}))
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("cached publication revision is invalid")
    if repository == recipe.model and revision == recipe.model_revision and "repository" not in recipe.plugin_item("flare")["download"]:
        return context
    resolved = copy.deepcopy(recipe)
    resolved.model, resolved.model_revision = repository, revision
    download = resolved.plugin_item("flare")["download"]
    if "repository" in download:
        download.update(repository=repository, revision=revision)
    resolved.defaults.setdefault(
        "served_model_name", recipe.build_config_chain(context.options.overrides).get("served_model_name") or recipe.model
    )
    return with_recipe(context, resolved)


def require_capacity(recipe, plans, facts=None):
    if not has_preparation(recipe):
        return
    prepare = recipe.plugin_item("flare")["prepare"]
    config = prepare.get("checkpoint_config", {})
    text = config.get("text_config", config)
    context = text.get("max_position_embeddings")
    chunk = prepare.get("prefill_chunk_size")
    concurrency = prepare.get("max_concurrency")
    for rank, plan in enumerate(plans):
        if (context is not None or chunk is not None or concurrency is not None) and "contract" not in plan:
            raise PublishedInspectionUnavailable(
                "Flare verification image lacks the capacity metadata required for published-core selection; update container or select --from-source"
            )
        if facts and "architecture" not in plan:
            raise PublishedInspectionUnavailable(
                "Flare verification image lacks GPU architecture metadata required for published-core selection; update container or select --from-source"
            )
        if facts and plan.get("architecture"):
            gpu = list(facts.values())[rank].get("gpu", "")
            capability = str(gpu).rsplit(",", 1)[-1].strip()
            if re.fullmatch(r"[0-9]+\.[0-9]+", capability) and [int(v) for v in capability.split(".")] != plan["architecture"]:
                raise PublishedUnavailable("published core targets a different GPU compute capability")
        capacity = plan.get("contract") or {}
        if context is not None and capacity.get("max_sequence_tokens", 0) < context:
            raise PublishedUnavailable("published core does not satisfy the required prepared context")
        if concurrency is not None and (capacity.get("max_active") or 0) < concurrency:
            raise PublishedUnavailable("published core does not satisfy the required concurrency")
        if chunk is not None and capacity.get("prefill_chunk_size") != chunk:
            raise PublishedUnavailable("published core has a different baked prefill chunk")


def prepared_capacity(recipe):
    """Context, prefill chunk and concurrency a local preparation declares.

    Read from the recipe's own preparation block: ``checkpoint_config`` carries
    the context (the 10M lane sets ``text_config.max_position_embeddings``) and
    ``max_concurrency``/``prefill_chunk_size`` are the export contract.  These
    are the same three declarations :func:`require_capacity` enforces for
    published cores; the prepared/local side needs them checked against the
    core's own inspection after the export.
    """
    prepare = (recipe.plugin_item("flare") or {}).get("prepare") or {}
    config = prepare.get("checkpoint_config") or {}
    text = config.get("text_config", config) if isinstance(config, dict) else {}
    if not isinstance(text, dict):
        text = {}
    return {
        "context": text.get("max_position_embeddings"),
        "chunk": prepare.get("prefill_chunk_size"),
        "concurrency": prepare.get("max_concurrency"),
    }


def require_prepared_capacity(want, model, *, where="prepared core"):
    """Refuse a core whose baked contract does not cover the recipe's declaration.

    ``model`` is the inspection's deployment summary (``max_sequence_tokens``,
    ``max_active``, ``prefill_chunk_size``).  A recipes tree without the
    checkpoint context hook bakes the default 1M window while the recipe still
    declares 10,485,760; without this check that narrower core would be
    published and served silently.
    """
    if not want or all(value is None for value in want.values()):
        return
    if not isinstance(model, dict) or not model:
        raise ValueError(f"{where}: inspection reported no deployment contract (engine too old to report model capacity)")
    conflicts = []
    context = want.get("context")
    if context is not None and (model.get("max_sequence_tokens") or 0) < context:
        conflicts.append(f"max_sequence_tokens {model.get('max_sequence_tokens')} is below the declared context {context}")
    concurrency = want.get("concurrency")
    if concurrency is not None and (model.get("max_active") or 0) < concurrency:
        conflicts.append(f"max_active {model.get('max_active')} is below the declared concurrency {concurrency}")
    chunk = want.get("chunk")
    if chunk is not None and model.get("prefill_chunk_size") != chunk:
        conflicts.append(f"prefill_chunk_size {model.get('prefill_chunk_size')} differs from the declared chunk {chunk}")
    if conflicts:
        raise ValueError(f"{where} does not satisfy the recipe: " + "; ".join(conflicts))


def require_inspection_capacity(recipe, data, *, where="prepared core"):
    """Apply a recipe's declared capacity to one ``flare inspect --json`` document."""
    model = data.get("model") if isinstance(data, dict) else None
    if not isinstance(model, dict) and isinstance(data, dict):
        model = data.get("contract")
    require_prepared_capacity(prepared_capacity(recipe), model, where=where)


def acquire(context, facts, image, source, *, cached=None):
    from . import artifacts
    from .download import is_published, prepare_published
    from .recipe import prepare_managed

    mode = source_mode(context)
    can_prepare = has_preparation(context.plan.recipe)
    if is_published(context.plan.recipe) and mode in {"auto", "published"} and not source.get("_prefer_local"):
        try:
            selected = publication(context)
            state = prepare_published(selected, facts, image)
            if selected.plan.recipe is not context.plan.recipe:
                state["runtime_recipe"] = selected.plan.recipe
            return state
        except PublishedUnavailable as error:
            if mode == "published" or not can_prepare:
                raise
            logger.info("Published core unavailable: %s; selecting a local core or preparation", error)
        except (PublishedNetworkFailure, PublishedInspectionUnavailable):
            if mode == "published" or cached is None:
                raise
            logger.warning("Published core cannot be inspected; using the verified local artifact")
    elif mode == "published":
        raise PublishedUnavailable("recipe has no usable published core reference")
    if cached is not None and not (context.options.strategy_options or {}).get("flare_rebuild"):
        state = artifacts.verify_local(context, cached)
    else:
        if mode == "local":
            raise RuntimeError("no compatible local core is available")
        if not can_prepare:
            raise RuntimeError("no usable core and no preparation requirements")
        capture = capture_context(context)
        # Publisher consent never grants permission to execute preparation code.
        from ._compat import require_preparation_trust

        require_preparation_trust(capture)
        for rank in getattr(context.plan.placement, "by_rank", ()):
            if rank.local_gpu != 0:
                raise ValueError("flare.prepare requires placement on physical GPU 0")
        state = prepare_managed(capture, facts, image, source_settings=source)
        artifacts.remember(context, state, {key: value for key, value in source.items() if not key.startswith("_")})
    if "download" in context.plan.recipe.plugin_item("flare"):
        state["runtime_recipe"] = capture_context(context).plan.recipe
    return state

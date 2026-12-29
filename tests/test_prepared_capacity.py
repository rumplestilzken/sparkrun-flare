"""A prepared or cached core must carry the capacity its recipe declared.

The 10M lane sets ``checkpoint_config.text_config.max_position_embeddings`` to
10,485,760; a recipes tree without the context hook would bake the default 1M
core while the recipe still claims 10M.  These tests pin that the declaration
is checked against the core's own inspection at prepare and at local verify.
"""

import json
from pathlib import Path
import sys

import pytest

from sparkrun_flare import artifacts, resolution
from sparkrun_flare.preparation import execute_preparation, plan_preparation
from test_preparation import LocalHosts, fake_tools, prepare_recipe
from test_recipe import self_recipe as self_recipe, context

CONTEXT = 10_485_760


def managed(recipe_factory, **prepare):
    return recipe_factory(
        model="checkpoint/model",
        model_revision="b" * 40,
        flare={"prepare": {"checkpoint_config": {"text_config": {"max_position_embeddings": CONTEXT}}, **prepare}},
    )


def inspection_script(path, *, tokens, chunk, active):
    path.write_text(
        f"""#!{sys.executable}
import json, sys
from pathlib import Path
args = sys.argv[1:]
world = json.loads(Path(args[1]).read_text())["world"]
rank = int(args[args.index("--rank") + 1]) if "--rank" in args else 0
print(json.dumps({{
    "core": {{"ranks": world, "cluster": {{"world": world, "export_id": "same-export"}} if world > 1 else None}},
    "ranks": [{{"rank": rank}}],
    "model": {{"max_sequence_tokens": {tokens}, "prefill_chunk_size": {chunk}, "max_active": {active}}},
}}))
"""
    )
    path.chmod(0o755)


def test_prepared_capacity_reads_the_checkpoint_declaration(self_recipe):
    recipe = managed(self_recipe, prefill_chunk_size=2048, max_concurrency=1)
    assert resolution.prepared_capacity(recipe) == {"context": CONTEXT, "chunk": 2048, "concurrency": 1}


def test_plan_preparation_records_the_declared_capacity(self_recipe):
    recipe = managed(self_recipe, prefill_chunk_size=2048, max_concurrency=1)
    capture = self_recipe(
        model="/packages/new",
        flare={"prepare": {"model": "/packages/new", "max_concurrency": 1, "prefill_chunk_size": 2048}},
    )
    plan = plan_preparation(capture, ["head"], capacity=resolution.prepared_capacity(recipe))
    assert plan.capacity == {"context": CONTEXT, "chunk": 2048, "concurrency": 1}
    assert plan.describe()["capacity"] == plan.capacity


@pytest.mark.parametrize(
    "model, match",
    [
        ({}, "no deployment contract"),
        ({"max_sequence_tokens": 1048576, "prefill_chunk_size": 2048, "max_active": 1}, "below the declared context"),
        ({"max_sequence_tokens": CONTEXT, "prefill_chunk_size": 4096, "max_active": 1}, "declared chunk"),
        ({"max_sequence_tokens": CONTEXT, "prefill_chunk_size": 2048, "max_active": 0}, "declared concurrency"),
    ],
)
def test_require_prepared_capacity_rejects_a_narrower_core(model, match):
    want = {"context": CONTEXT, "chunk": 2048, "concurrency": 1}
    with pytest.raises(ValueError, match=match):
        resolution.require_prepared_capacity(want, model, where="head: prepared core")


def test_require_prepared_capacity_accepts_a_matching_core():
    want = {"context": CONTEXT, "chunk": 2048, "concurrency": 1}
    resolution.require_prepared_capacity(want, {"max_sequence_tokens": CONTEXT, "prefill_chunk_size": 2048, "max_active": 1})
    resolution.require_prepared_capacity({"context": None, "chunk": None, "concurrency": None}, {})


@pytest.mark.parametrize("tokens, match", [(1048576, "below the declared context"), (CONTEXT, None)])
def test_preparation_checks_the_exported_contract(tmp_path, prepare_recipe, fake_tools, tokens, match):
    plan = plan_preparation(
        prepare_recipe(**fake_tools),
        ["head"],
        capacity={"context": CONTEXT, "chunk": 2048, "concurrency": 1},
    )
    inspection_script(__import__("pathlib").Path(fake_tools["flare_executable"]), tokens=tokens, chunk=2048, active=1)
    session = LocalHosts(tmp_path)
    if match:
        with pytest.raises(ValueError, match=match):
            execute_preparation(plan, session, report=lambda _: None)
        assert session._closed
        assert not any(action == "publish" for _, action in session.events)
    else:
        execute_preparation(plan, session, report=lambda _: None)
        assert any(action == "publish" for _, action in session.events)


@pytest.mark.parametrize("tokens, match", [(1048576, "below the declared context"), (CONTEXT, None)])
def test_local_verification_checks_the_cached_contract(self_recipe, monkeypatch, tokens, match):
    from unittest.mock import Mock

    import sparkrun.plugins
    from sparkrun.transports.session import HostCommandResult
    from sparkrun_flare import _compat

    recipe = managed(self_recipe, prefill_chunk_size=2048, max_concurrency=1)
    operation = context(recipe)
    operation.plan.host_list = ("head", "peer1", "peer2", "peer3")
    facts = {host: {"root": "/cache/" + host, "uid": 1000, "gid": 1000} for host in operation.plan.host_list}
    state = {"facts": facts, "key": "b" * 32, "image": "fixture:serve", "preparation_image": "fixture:prepare", "source": "prepare"}
    session = Mock()
    monkeypatch.setattr(_compat, "scope_operation", lambda *a, **k: (None, {}))
    monkeypatch.setattr(artifacts, "open_cluster_host_session", lambda *a, **k: session)
    monkeypatch.setattr(_compat, "stage_auxiliary_image", Mock())
    monkeypatch.setattr(artifacts, "lookup", lambda *a, **k: state)
    monkeypatch.setattr(sparkrun.plugins, "resolve_distributed_image", lambda *a, **k: "sha256:fixture")

    def inspect(host, argv, *, timeout):
        rank = operation.plan.host_list.index(host)
        data = {
            "core": {"cluster": {"world": 4}},
            "ranks": [{"rank": rank}],
            "model": {"max_sequence_tokens": tokens, "prefill_chunk_size": 2048, "max_active": 1},
        }
        return HostCommandResult(host, 0, stdout=json.dumps(data).encode())

    session.execute.side_effect = inspect
    if match:
        with pytest.raises(ValueError, match=match):
            artifacts.verify_local(operation, state)
    else:
        assert artifacts.verify_local(operation, state) is state
        session.close.assert_called_once()

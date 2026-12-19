import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location(
    "attribution_hooks", Path(__file__).with_name("sitecustomize.py")
)
hooks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hooks)


def test_sync_wrapper_preserves_return_and_errors():
    class Example:
        def call(self, value):
            if value < 0:
                raise ValueError("expected")
            return value + 1

    hooks.wrap(Example, "call", "test")
    assert Example().call(2) == 3
    try:
        Example().call(-1)
    except ValueError as exc:
        assert str(exc) == "expected"
    else:
        assert False
    assert len([x for x in hooks.BUFFER if x["kind"] == "test"]) == 2


def test_keyword_only_payload_builder_is_supported():
    module = SimpleNamespace(
        __name__="vllm_omni.model_executor.stage_input_processors.qwen3_omni"
    )
    module.thinker_prefill_payload = lambda **kw: kw["pooling_output"]
    module._merge_pd_prompt_captures = lambda value, request: value
    hooks.patch(module)
    value = {"rows": 3}
    assert (
        module.thinker_prefill_payload(
            transfer_manager=object(),
            pooling_output=value,
            request=SimpleNamespace(request_id="abc"),
        )
        is value
    )
    assert any(
        x["kind"] == "conditioning_built" and x["request"] == "abc"
        for x in hooks.BUFFER
    )


def test_async_wrapper_preserves_result():
    class Example:
        async def call(self):
            return 42

    hooks.wrap(Example, "call", "async_test")
    assert asyncio.run(Example().call()) == 42

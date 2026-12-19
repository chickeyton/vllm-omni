"""CPU contract for correctness-only MRv2 codec capture."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import sitecustomize
import torch


class FakeTalker:
    def __init__(self):
        self.vllm_config = SimpleNamespace(model_config=SimpleNamespace(stage_id=1))
        self._request_audio_states = {}

    def preprocess(self, input_ids, input_embeds, **info):
        return input_ids, input_embeds, info

    def make_omni_output_mrv2(self, model_outputs, **kwargs):
        return SimpleNamespace(
            multimodal_outputs={
                "codes": {"audio": torch.tensor([[0], [17], [29]])},
                "meta": {"codec_frame_valid": torch.tensor([False, True, True])},
            }
        )


fake_module = SimpleNamespace(
    MiniCPMO45OmniTTSForConditionalGeneration=FakeTalker,
    _request_key=lambda info, index: info["req_id"],
    get_tts_handoff=lambda info: (torch.tensor([3, 5]), torch.ones((2, 4), dtype=torch.bfloat16)),
    unpack_handoff_tensor=lambda value: value,
)
sitecustomize.install_tts(fake_module)
model = FakeTalker()
model.preprocess(torch.zeros(3, dtype=torch.long), None, req_id="a", _omni_is_prefill=True, _omni_prompt_len=3)
model.make_omni_output_mrv2(
    None, input_batch=SimpleNamespace(logits_indices=torch.tensor([1, 2]), req_ids=["a", "b"], num_reqs=2)
)
path = Path(os.environ["TALKER_DIAGNOSTIC_DIR"]) / f"talker_{os.getpid()}.jsonl"
rows = [json.loads(line) for line in path.read_text().splitlines()]
assert [(row["request_id"], row["code"]) for row in rows if row["kind"] == "codec"] == [("a", 17), ("b", 29)]
assert rows[0]["tts_ids"] == [3, 5] and rows[0]["hidden"]["shape"] == [2, 4]
print("capture-hook-condition-hash-and-valid-codec-rows-pass")

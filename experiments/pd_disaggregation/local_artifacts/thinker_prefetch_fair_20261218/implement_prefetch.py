"""Expose existing CPU prefetch independently of encoder placement in isolated branches."""
from pathlib import Path

ROOTS = [Path('D:/repo/github/chickeyton/vllm_omni_prefetch_ablation'),
         Path('D:/repo/github/chickeyton/vllm_omni_combined_prefetch')]
REL = Path('vllm_omni/model_executor/models/minicpmo_4_5')


def once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


for root in ROOTS:
    path = root/REL/'duplex/stage0.py'
    text = path.read_text(encoding='utf-8')
    text = once(text, '        colocated_npu_duplex: bool = False,\n',
                '        colocated_npu_duplex: bool = False,\n        early_cpu_preprocessing: bool = False,\n')
    old = '        if colocated_npu_duplex or getattr(self.thinker, "uses_encoder_worker", False) is True:\n'
    if old in text:
        text = once(text, old,
                    '        if (\n            colocated_npu_duplex\n            or early_cpu_preprocessing\n            or getattr(self.thinker, "uses_encoder_worker", False) is True\n        ):\n')
    else:
        text = once(text, '            total_workers = _vision_cpu_budget()\n',
                    '        if colocated_npu_duplex or early_cpu_preprocessing:\n            total_workers = _vision_cpu_budget()\n')
    path.write_text(text, encoding='utf-8', newline='\n')
    path = root/REL/'minicpmo_4_5_omni.py'
    text = path.read_text(encoding='utf-8')
    text = once(text, '        is_duplex = getattr(vllm_config.model_config, "session_mode", "turn") == "duplex"\n',
        '        is_duplex = getattr(vllm_config.model_config, "session_mode", "turn") == "duplex"\n'
        '        early_cpu_preprocessing = additional_config.get("minicpmo_duplex_early_cpu_preprocessing", False)\n'
        '        if not isinstance(early_cpu_preprocessing, bool):\n'
        '            raise ValueError("minicpmo_duplex_early_cpu_preprocessing must be a boolean")\n'
        '        self._duplex_early_cpu_preprocessing = is_duplex and early_cpu_preprocessing\n')
    old = '            if self._colocated_npu_duplex or getattr(self.thinker, "uses_encoder_worker", False) is True:\n'
    if old in text:
        text = once(text, old,
                    '            if (\n                self._colocated_npu_duplex\n'
                    '                or self._duplex_early_cpu_preprocessing\n'
                    '                or getattr(self.thinker, "uses_encoder_worker", False) is True\n            ):\n')
    else:
        text = once(text, '            if self._colocated_npu_duplex:\n                self.early_input_prefetch = helper.prefetch_vision_cpu\n',
                    '            if self._colocated_npu_duplex or self._duplex_early_cpu_preprocessing:\n'
                    '                self.early_input_prefetch = helper.prefetch_vision_cpu\n')
    text = once(text, '            colocated_npu_duplex=getattr(self, "_colocated_npu_duplex", False),\n',
                '            colocated_npu_duplex=getattr(self, "_colocated_npu_duplex", False),\n'
                '            early_cpu_preprocessing=getattr(self, "_duplex_early_cpu_preprocessing", False),\n')
    path.write_text(text, encoding='utf-8', newline='\n')
    print('Enabled independent CPU prefetch opt-in:', root)

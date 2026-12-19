"""CPU-only acceptance checks for the native benchmark collector."""
import ast
import asyncio
import unittest
from pathlib import Path

source=Path(__file__).with_name('bench_native08.py')
tree=ast.parse(source.read_text(encoding='utf-8-sig'))
namespace={'asyncio':asyncio}
for name in ('drained_snapshot','Barrier'):
    node=next(item for item in tree.body if isinstance(item,(ast.FunctionDef,ast.ClassDef)) and item.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),namespace)


class DrainContract(unittest.TestCase):
    def test_empty_and_duplicate_chunks_cannot_prove_input_completion(self):
        ready=namespace['drained_snapshot']
        self.assertFalse(ready({'turns':[]},1))
        self.assertFalse(ready({'turns':[{'chunks':[{'seq':0,'complete':True},{'seq':0,'complete':True}]}]},2))

    def test_inflight_truncated_or_dropped_work_cannot_complete(self):
        ready=namespace['drained_snapshot']
        for chunk in ({'seq':0,'complete':False},{'seq':0,'complete':True,'truncated':True}):
            self.assertFalse(ready({'turns':[{'chunks':[chunk]}]},1))
        for key in ('dropped_spans','dropped_turns'):
            self.assertFalse(ready({'turns':[{'chunks':[{'seq':0,'complete':True}]}],key:1},1))

    def test_open_listening_turn_can_settle_after_real_unit_execution(self):
        chunk={'seq':0,'complete':False,'stage_work':[{'stage_id':0,'spans':[[1,2]]}]}
        self.assertTrue(namespace['drained_snapshot']({'turns':[{'chunks':[chunk,{'seq':1,'complete':False}]}]},1))
        self.assertFalse(namespace['drained_snapshot']({'turns':[{'chunks':[chunk,{'seq':1,'complete':False}]}]},2))

    def test_all_real_units_completed_is_accepted(self):
        self.assertTrue(namespace['drained_snapshot']({'turns':[{'chunks':[{'seq':0,'complete':True},{'seq':1,'complete':True}]}]},2))


class AudioBarrierContract(unittest.IsolatedAsyncioTestCase):
    async def test_one_first_audio_is_not_the_whole_burst(self):
        barrier=namespace['Barrier'](2)
        barrier.note_audio()
        self.assertFalse(barrier.audio_ready.is_set())
        barrier.note_audio()
        await barrier.wait_audio()

    async def test_failed_participant_unblocks_burst_with_error(self):
        barrier=namespace['Barrier'](2)
        barrier.abort()
        with self.assertRaises(RuntimeError):
            await barrier.wait_audio()


if __name__=='__main__':
    unittest.main()

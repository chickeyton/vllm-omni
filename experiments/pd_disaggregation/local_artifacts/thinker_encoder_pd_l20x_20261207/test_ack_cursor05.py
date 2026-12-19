"""Exercise the actual benchmark ACK override without importing GPU libraries."""

import ast
import asyncio
import time
from pathlib import Path

path = Path(__file__).with_name('bench_native05.py')
tree = ast.parse(path.read_text(encoding='utf-8'))
node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MeasuredClient')
methods = [n for n in node.body if getattr(n, 'name', '') in ['send_playback_ack', 'send']]


class Base:
    async def send(self, event):
        pass  # A buffered WebSocket send is allowed to complete without yielding.

    async def send_playback_ack(self, response_id, played_ms):
        await asyncio.sleep(0)
        if self.fail:
            raise ConnectionError('transport failed')
        self.sent.append((response_id, played_ms))


scope = {'BASE_CLIENT': Base, 'asyncio': asyncio, 'time': time}
actual = ast.ClassDef(name='MeasuredClient', bases=node.bases, keywords=[], body=methods, decorator_list=[])
exec(compile(ast.fix_missing_locations(ast.Module(body=[actual], type_ignores=[])), str(path), 'exec'), scope)


async def check():
    client = scope['MeasuredClient']()
    client._sent_playback_cursor = {}
    client._playback_ack_lock = asyncio.Lock()
    client.trial, client.sent, client.fail = {}, [], False
    await asyncio.gather(*(client.send_playback_ack('one', 0) for _ in range(20)))
    await client.send_playback_ack('one', 10)
    await client.send_playback_ack('one', 10)
    await client.send_playback_ack('one', 5)
    await client.send_playback_ack('two', 0)
    assert client.sent == [('one', 0), ('one', 10), ('two', 0)]
    assert client.trial['playback_ack_sends'] == 3
    client.fail = True
    try:
        await client.send_playback_ack('one', 20)
    except ConnectionError:
        pass
    else:
        raise AssertionError('Transport failures must remain observable')
    assert client._sent_playback_cursor['one'] == 10
    async def reader():
        client.trial['reader_ran'] = True
    receiver = asyncio.create_task(reader())
    await client.send({'type': 'input_audio_buffer.append'})
    assert client.trial['reader_ran']
    await receiver
    print('Passed ACK cursor progress, duplicate/concurrent suppression and failure propagation.')


asyncio.run(check())

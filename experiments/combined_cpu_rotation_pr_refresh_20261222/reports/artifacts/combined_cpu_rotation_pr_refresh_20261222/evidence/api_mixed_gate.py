"""Excluded correctness gate for ordinary HTTP beside native duplex sessions."""
import json
import threading
import time
import urllib.request


def run_mixed_gate(out, env, ids, benchmark, port, model):
    records = []
    errors = []
    stop = threading.Event()

    def chat():
        start = time.time()
        body = {'model': model, 'messages': [{'role': 'user', 'content': 'Reply with one short word.'}],
                'max_tokens': 16, 'temperature': 0, 'modalities': ['text'], 'stream': False}
        request = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',
            data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.load(response)
        assert result.get('choices'), result
        records.append({'start': start, 'end': time.time(), 'response': result})

    def concurrent_chat():
        while not stop.wait(3):
            try:
                chat()
            except BaseException as exc:
                errors.append(repr(exc))
                return

    chat()
    worker = threading.Thread(target=concurrent_chat, daemon=True)
    mixed_start = time.time()
    worker.start()
    try:
        benchmark(out / 'gate_c4', env, ids, 4, 0, gate=True)
    finally:
        mixed_end = time.time()
        stop.set()
        worker.join(timeout=35)
        record = {'endpoint': '/v1/chat/completions', 'native_endpoint': '/v1/realtime?duplex=1',
                  'excluded_from_performance': True, 'chat_only': records[:1],
                  'chat_during_native': records[1:], 'mixed_start': mixed_start, 'mixed_end': mixed_end,
                  'errors': errors, 'http_thread_joined': not worker.is_alive()}
        (out / 'http_mixed_gate.json').write_text(json.dumps(record, indent=2))
    assert not worker.is_alive() and not errors and len(records) >= 2, record

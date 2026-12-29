"""Opt-in synthetic chat probes for an isolated IPv4 loopback server."""
import argparse
import http.client
import json
import math
import re


class Failure(ValueError):
    pass


def need(ok, label):
    if not ok:
        raise Failure(label)


def unique(pairs):
    obj = dict(pairs)
    need(len(obj) == len(pairs), 'duplicate JSON key')
    return obj


def number(text):
    value = float(text)
    need(math.isfinite(value), 'nonfinite JSON')
    return value


def decode(text):
    obj = json.loads(text, object_pairs_hook=unique, parse_constant=number, parse_float=number)
    need(isinstance(obj, dict) and 'error' not in obj, 'invalid JSON envelope')
    return obj


def identifier(value):
    need(isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_.:/-]{1,256}', value), 'invalid ID')
    return value


def usage(obj, limit):
    u = obj['usage']
    p, c, total = (u[k] for k in ('prompt_tokens', 'completion_tokens', 'total_tokens'))
    need(all(type(n) is int for n in (p, c, total)) and p > 0 and 0 < c <= limit
         and p + c == total, 'invalid usage')
    return c


def choice(obj, model, kind):
    need(obj['model'] == model and obj['object'] == kind, 'wrong model or object')
    choices = obj['choices']
    need(isinstance(choices, list) and len(choices) == 1, 'expected one choice')
    item = choices[0]
    need(type(item['index']) is int and item['index'] == 0, 'invalid choice index')
    return item


def events(text):
    lines = []
    for line in text.replace('\r\n', '\n').replace('\r', '\n').split('\n')[:-1]:
        if line.startswith('data:'):
            lines.append(line[5:].removeprefix(' '))
        elif not line and lines:
            yield '\n'.join(lines)
            lines.clear()
        else:
            need(not line or line.startswith(':'), 'unexpected SSE field')
    need(not lines and text.endswith(('\n', '\r')), 'partial SSE event')


TEXT_FIELDS = ('content', 'reasoning', 'reasoning_content')


def content(msg):
    for key in TEXT_FIELDS:
        need(msg.get(key) is None or isinstance(msg[key], str), 'invalid text')
    need(msg.get('function_call') is None, 'legacy function call')
    return bool((msg.get('content') or '').strip())


def streamed(text, model, seen, limit):
    uid = finish = None
    visible = counted = done = has_text = False
    for data in events(text):
        need(not done, 'event after DONE')
        if data == '[DONE]':
            need(counted, 'missing final usage')
            done = True
            continue
        obj = decode(data)
        need(obj['model'] == model and obj['object'] == 'chat.completion.chunk', 'wrong stream')
        if uid is None:
            uid = identifier(obj['id'])
            need(uid not in seen, 'reused completion ID')
            seen.add(uid)
            need(obj['choices'][0]['delta']['role'] == 'assistant', 'missing assistant role')
        need(obj['id'] == uid and not counted, 'changed ID or repeated usage')
        if finish:
            need(obj['choices'] == [], 'choice after finish')
            count = usage(obj, limit)
            need(finish != 'length' or count == limit, 'early length finish')
            counted = True
            continue
        item = choice(obj, model, 'chat.completion.chunk')
        delta = item['delta']
        need(delta.get('role', 'assistant') == 'assistant' and delta.get('tool_calls') in (None, []),
             'unexpected streamed role or call')
        visible |= content(delta)
        has_text |= any(delta.get(k) is not None for k in TEXT_FIELDS)
        finish = item['finish_reason']
        need(finish in (None, 'stop', 'length') and obj.get('usage') is None, 'invalid stream finish')
    need(done, 'missing DONE')
    need(has_text, 'no text channel')
    return visible and finish == 'stop'


NAME = 'lookup_color'
ARGS = {'item': 'cube'}
TOOLS = [dict(type='function', function=dict(name=NAME, parameters=dict(
    type='object', properties={'item': dict(type='string', enum=['cube'])},
    required=['item'], additionalProperties=False)))]


def completion(obj, model, seen, limit, auto):
    uid = identifier(obj['id'])
    need(uid not in seen, 'reused completion ID')
    seen.add(uid)
    item = choice(obj, model, 'chat.completion')
    count = usage(obj, limit)
    msg, reason = item['message'], item['finish_reason']
    need(msg['role'] == 'assistant', 'wrong role')
    visible = content(msg)
    calls = msg.get('tool_calls')
    if reason == 'tool_calls':
        need(auto and isinstance(calls, list) and calls, 'unexpected or missing calls')
        ids = set()
        for call in calls:
            cid = identifier(call['id'])
            need(cid not in ids and call['type'] == 'function', 'invalid tool call')
            ids.add(cid)
            fn = call['function']
            need(fn['name'] == NAME and isinstance(fn['arguments'], str)
                 and decode(fn['arguments']) == ARGS, 'wrong function or arguments')
        return True
    need(calls in (None, []) and reason in ('stop', 'length'), 'inconsistent finish')
    need(any(msg.get(k) is not None for k in TEXT_FIELDS), 'no text channel')
    need(reason != 'length' or count == limit, 'early length finish')
    if limit == 1:
        return reason == 'length'
    return not auto and visible and reason == 'stop'


def request(port, body=None):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=60)
    try:
        if body is None:
            conn.request('GET', '/v1/models')
        else:
            conn.request('POST', '/v1/chat/completions', body=json.dumps(body),
                         headers={'Content-Type': 'application/json'})
        response = conn.getresponse()
        need(response.status == 200, 'unexpected HTTP status')
        mime = 'text/event-stream' if body and body['stream'] else 'application/json'
        need(response.getheader('Content-Type', '').split(';')[0].strip().lower() == mime,
             'unexpected media type')
        raw = response.read(1048577)
        need(response.getheader('Content-Length') in (None, str(len(raw))), 'wrong body length')
        need(len(raw) <= 1048576, 'response too large')
        return raw.decode('utf-8')
    finally:
        conn.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True, type=int)
    parser.add_argument('--model', required=True)
    args = parser.parse_args(argv)
    stage = 'models'
    try:
        need(1 <= args.port <= 65535, 'invalid port')
        model = identifier(args.model)
        listing = decode(request(args.port))
        need(listing['object'] == 'list' and isinstance(listing['data'], list), 'invalid model list')
        ids = set()
        for entry in listing['data']:
            uid = identifier(entry['id'])
            need(entry['object'] == 'model' and uid not in ids, 'invalid model entry')
            ids.add(uid)
        need(model in ids, 'model not listed')
        seen, unclear = set(), []
        plain = [dict(role='user', content='Write the numbers one through ten in words.')]
        ask = [dict(role='user', content='Use lookup_color for the cube. Then report its color.')]
        scripted = ask + [dict(role='assistant', content=None, tool_calls=[dict(
            id='call_fixture', type='function', function=dict(name=NAME, arguments=json.dumps(ARGS)))]),
            dict(role='tool', tool_call_id='call_fixture', content='{"color":"violet"}')]
        for stage, messages in [('plain', plain), ('limit', plain), ('stream', plain),
                                ('auto', ask), ('followup', scripted)]:
            limit = 1 if stage == 'limit' else 512
            body = dict(model=model, messages=messages, max_tokens=limit, temperature=0,
                        stream=stage == 'stream')
            if body['stream']:
                body['stream_options'] = {'include_usage': True}
            if stage in ('auto', 'followup'):
                body.update(tools=TOOLS, tool_choice='auto' if stage == 'auto' else 'none')
            text = request(args.port, body)
            ok = (streamed(text, model, seen, limit) if body['stream'] else
                  completion(decode(text), model, seen, limit, stage == 'auto'))
            if not ok:
                unclear.append(stage)
        print('inconclusive: ' + ', '.join(unclear) if unclear else 'pass')
        return 2 if unclear else 0
    except Failure as exc:
        print(f'fail: {stage}: {exc}')
    except (OSError, http.client.HTTPException, ValueError, LookupError, TypeError,
            AttributeError, RecursionError):
        print(f'fail: {stage}: transport or malformed response')
    return 1


if __name__ == '__main__':
    raise SystemExit(main())

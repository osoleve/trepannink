"""Offline fixtures: replace HTTPConnection before any probe."""
import contextlib
import io
import json
import unittest
from unittest.mock import patch

from bench import chat_check as check


class Response(io.BytesIO):
    status = 200

    def __init__(self, value):
        stream = isinstance(value, str)
        self.mime = 'text/event-stream' if stream else 'application/json'
        super().__init__((value if stream else json.dumps(value)).encode())

    def getheader(self, name, default=None):
        return self.mime if name == 'Content-Type' else default


def answer(uid, finish='stop', **fields):
    return dict(id=uid, model='demo', object='chat.completion',
                choices=[dict(index=0, finish_reason=finish,
                              message=dict(role='assistant', **fields))],
                usage=dict(prompt_tokens=3, completion_tokens=1, total_tokens=4))


def stream(events):
    return ': ping\r\n\r\n' + ''.join('data: ' + json.dumps(x) + '\r\n\r\n' for x in events) + 'data: [DONE]\n\n'


class Acceptance(unittest.TestCase):
    def setUp(self):
        self.models = dict(object='list', data=[dict(id='demo', object='model')])
        self.plain = answer('a', content='SECRET')
        self.short = answer('b', 'length', content='x')
        chunk = dict(id='c', model='demo', object='chat.completion.chunk')
        self.events = [dict(chunk, choices=[dict(index=0, delta=d, finish_reason=f)])
                       for d, f in [(dict(role='assistant'), None), (dict(content='SECRET'), None),
                                    ({}, 'stop')]] + [dict(chunk, choices=[], usage=self.plain['usage'])]
        self.call = dict(id='call_1', type='function',
                         function=dict(name='lookup_color', arguments='{"item":"cube"}'))
        self.auto = answer('d', 'tool_calls', tool_calls=[self.call])
        self.follow = answer('e', content='violet')

    def probe(self, status=1, sse=None):
        replies = [self.models, self.plain, self.short, sse or stream(self.events), self.auto, self.follow]
        with patch.object(check.http.client, 'HTTPConnection') as connect, \
             contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            conn = connect.return_value
            conn.getresponse.side_effect = list(map(Response, replies))
            result = check.main(['--port', '1234', '--model', 'demo'])
        self.assertEqual(result, status, out.getvalue() + err.getvalue())
        for attempt in connect.call_args_list:
            self.assertEqual(attempt.args, ('127.0.0.1', 1234))
        self.assertNotIn('SECRET', out.getvalue() + err.getvalue())
        return conn.request.call_args_list

    def test_success(self):
        calls = self.probe(0)
        self.assertEqual(calls[0].args[:2], ('GET', '/v1/models'))
        bodies = [json.loads(c.kwargs['body']) for c in calls[1:]]
        self.assertEqual(bodies[1]['max_tokens'], 1)
        self.assertTrue(bodies[2]['stream_options']['include_usage'])
        self.assertEqual(bodies[3]['tool_choice'], 'auto')
        assistant, tool = bodies[4]['messages'][-2:]
        self.assertEqual(tool['tool_call_id'], assistant['tool_calls'][0]['id'])
        self.assertNotEqual(tool['tool_call_id'], 'call_1')

    def test_inconclusive_still_checks_script(self):
        self.auto = answer('d', content='no call')
        self.assertEqual(len(self.probe(2)), 6)
        self.follow['choices'][0]['finish_reason'] = 'tool_calls'
        self.probe()

    def test_finish_and_identity(self):
        for reason in ['tool_calls', None, 'unknown']:
            self.plain['choices'][0]['finish_reason'] = reason
            self.probe()
        self.plain['choices'][0]['finish_reason'] = 'stop'
        self.short['id'] = 'a'
        self.probe()
        self.short['id'] = 'b'
        self.short['model'] = 'another'
        self.probe()

    def test_finish_evidence(self):
        self.short = answer('b', content='x')
        self.probe(2)  # A natural stop is possible even at one token.
        self.short = answer('b', 'length', reasoning='SECRET')
        self.plain = answer('a', 'length', content='x')
        self.probe()  # Claims to exhaust 512 tokens after only one.
        self.plain = answer('a', content=None)
        self.probe()
        self.plain = answer('a', reasoning_content='SECRET', content=None)
        self.probe(2)
        self.plain = answer('a', content='text', tool_calls=[self.call])
        self.probe()

    def test_models_and_redirect(self):
        self.models['data'] *= 2
        self.probe()
        with patch.object(check.http.client, 'HTTPConnection') as connect:
            response = Response(self.models)
            response.status = 302
            connect.return_value.getresponse.return_value = response
            with self.assertRaises(check.Failure):
                check.request(1234)
            connect.assert_called_once_with('127.0.0.1', 1234, timeout=60)

    def test_bad_json(self):
        for raw in ['{"id":"a","id":"b"}', '{"a":1e900}', '{"a":Infinity}']:
            with self.assertRaises(check.Failure):
                check.decode(raw)

    def test_stream_order(self):
        events = self.events
        for bad in [events[:-1], events[:2]+events[-1:], events+events[-1:],
                    events[:3]+events[1:], events[:-1]+[dict(events[-1], id='changed')]]:
            self.probe(sse=stream(bad))
        self.probe(sse=stream(events).split('[DONE]')[0])
        self.probe(sse=stream(events)+'data: [DONE]\n\n')
        events[-1]['usage'] = dict(prompt_tokens=True, completion_tokens=1, total_tokens=2)
        self.probe()

    def test_arguments_and_ids(self):
        for bad in ['', ' ', 'bad\n', 1, None]:
            self.call['id'] = bad
            self.probe()
        self.call['id'] = 'valid'
        for bad in [None, {}, '[]', '{', '{"item":"cube","item":"cube"}',
                    '{"item":NaN}', '{"item":"cube","extra":1}']:
            self.call['function']['arguments'] = bad
            self.probe()
        self.call['function']['arguments'] = '{"item":"cube"}'
        self.auto['choices'][0]['message']['tool_calls'].append(self.call)
        self.probe()

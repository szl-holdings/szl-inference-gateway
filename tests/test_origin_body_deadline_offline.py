"""Isolated handler regression: fake authorization only, no model/provider/payment calls."""
import ast
import http.client
import json
import os
import pathlib
import socket
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

ROOT=pathlib.Path(__file__).resolve().parents[1]
SRC=pathlib.Path(os.environ.get("SZL_TEST_ORIGIN_SOURCE",ROOT/"recipe/origin_proxy.py"))

def load_handler():
    # Extract only the actual handler and its constants, not any provider clients.
    tree=ast.parse(SRC.read_text())
    keys={"MESSAGE_LIMIT","BODY_READ_BUDGET_SECONDS","BODY_READ_CHUNK"}
    nodes=[n for n in tree.body if
           isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in keys for t in n.targets)
           or isinstance(n,ast.FunctionDef) and n.name=="_json"
           or isinstance(n,ast.ClassDef) and n.name=="OriginHandler"]
    seen=[]
    def authorize(*a,**kw):
        seen.append(kw["body"])
        return {"inference_forward_authorized":False,"reason":"SYNTHETIC_AUTH_DENIED"}
    env={"BaseHTTPRequestHandler":BaseHTTPRequestHandler,"json":json,"time":time,
         "authorize_payment_context":authorize,"load_origin_gate_secret":lambda:None,"os":os}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SRC),"exec"),env)
    env["BODY_READ_BUDGET_SECONDS"]=0.18
    cls=env["OriginHandler"]
    class TestHandler(cls):
        def _backend(self,*a,**k):
            raise AssertionError("backend/model must not be reached")
        def log_message(self,*a):
            pass
    return TestHandler,seen

class BodyAdmission(unittest.TestCase):
    def setUp(self):
        handler,self.seen=load_handler()
        self.s=ThreadingHTTPServer(("127.0.0.1",0),handler)
        self.s.daemon_threads=True
        self.s.jwks_bytes=b"";self.s.jwks_sha256="";self.s.replay_cache=None
        self.thread=threading.Thread(target=self.s.serve_forever,kwargs={"poll_interval":0.02},daemon=True)
        self.thread.start()
    def tearDown(self):
        self.s.shutdown();self.s.server_close();self.thread.join(timeout=1)
    def request(self,headers,body=b"",path="/v1/chat/completions",half_close=False):
        c=http.client.HTTPConnection("127.0.0.1",self.s.server_port,timeout=0.9)
        try:
            c.putrequest("POST",path)
            for k,v in headers:c.putheader(k,v)
            c.endheaders()
            if body:c.send(body)
            if half_close:c.sock.shutdown(socket.SHUT_WR)
            r=c.getresponse()
            return r.status,json.loads(r.read()),r.getheader("Connection")
        finally:c.close()
    def test_explicit_zero_and_exact_bytes_preserved(self):
        for body in (b"",b'{"synthetic":true}'):
            with self.subTest(body=body):
                status,reply,_=self.request([("Content-Length",str(len(body)))],body)
                self.assertEqual(status,403)
                self.assertEqual(reply["admission"]["reason"],"SYNTHETIC_AUTH_DENIED")
        self.assertEqual(self.seen,[b"",b'{"synthetic":true}'])
    def test_no_length_is_not_an_explicit_empty_body(self):
        status,reply,close=self.request([])
        self.assertEqual(status,400);self.assertEqual(close,"close");self.assertEqual(self.seen,[])
    def test_ambiguous_and_invalid_length_never_authorize(self):
        sets=[[("Content-Length","+2")],[("Content-Length","1_0")],
              [("Content-Length","1"),("Content-Length","1")],
              [("Content-Length","1, 1")],[("Transfer-Encoding","chunked")],
              [("Content-Length","-1")]]
        for headers in sets:
            with self.subTest(headers=headers):
                status,reply,close=self.request(headers,half_close=True)
                self.assertEqual(status,400);self.assertEqual(close,"close")
        self.assertEqual(self.seen,[])
    def test_oversize_is_rejected_before_read(self):
        status,reply,close=self.request([("Content-Length","1048577")])
        self.assertEqual(status,413);self.assertEqual(close,"close");self.assertEqual(self.seen,[])
    def test_truncated_request_closes(self):
        status,reply,close=self.request([("Content-Length","4")],b"x",half_close=True)
        self.assertEqual(status,400);self.assertEqual(reply["admission"]["reason"],"REQUEST_BODY_TRUNCATED")
        self.assertEqual(close,"close");self.assertEqual(self.seen,[])
    def test_stalled_body_has_absolute_deadline(self):
        start=time.monotonic()
        status,reply,close=self.request([("Content-Length","4")],b"x")
        self.assertEqual(status,408);self.assertEqual(reply["admission"]["reason"],"REQUEST_BODY_DEADLINE")
        self.assertLess(time.monotonic()-start,0.8)
        self.assertEqual(close,"close");self.assertEqual(self.seen,[])
    def test_unknown_route_closes_unread_body(self):
        status,reply,close=self.request([("Content-Length","4")],path="/not-a-route")
        self.assertEqual(status,404);self.assertEqual(close,"close");self.assertEqual(self.seen,[])
    def test_progress_does_not_reset_total_clock(self):
        # Pure deterministic synthetic body reads. Each successful read is
        # shorter than the original budget, but their sum exceeds it.
        cls,_=load_handler()
        times=iter([0,0.01,0.10,0.11,0.20])
        from unittest.mock import patch
        class Connection:
            def __init__(self):self.timeouts=[]
            def gettimeout(self):return None
            def settimeout(self,value):self.timeouts.append(value)
        class Reader:
            def read1(self,n):return b"x"
        class Headers:
            def get_all(self,name):return ["3"] if name=="Content-Length" else None
        obj=object.__new__(cls);obj.connection=Connection();obj.rfile=Reader();obj.headers=Headers()
        outcome=[];obj._reject_unread_body=lambda reason,status:outcome.append((reason,status))
        with patch("time.monotonic",side_effect=lambda:next(times)):
            self.assertIsNone(obj._read_post_body())
        self.assertEqual(outcome,[("REQUEST_BODY_DEADLINE",408)])
        self.assertIsNone(obj.connection.timeouts[-1])

if __name__=="__main__":unittest.main()

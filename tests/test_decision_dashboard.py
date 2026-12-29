"""决策侧页的本机通信、工位通知和离线回放，无需启动 MuJoCo。"""
import json
from http.client import HTTPConnection
from urllib.parse import urlsplit

import pytest

from brain.dashboard import DecisionBoard, write_html


def packet():
    return dict(mission="请搬运红箱", station="ST-01", racks={"R-01": [1.2, 0.]},
                stations={"ST-01": [-1.6, -3.8], "ST-02": [4.15, .2]},
                busy=[], done=False, success=False,
                events=[dict(t=0, code="ORDER", title="接单", detail="红箱")],
                samples=[dict(t=0., state="TRANSPORT", pose=[0., 0., 0.], load=True, station="ST-01",
                              rack="R-01", color="red", size_mm=[340, 240, 180], force=[20., 21.],
                              path=[[1., 1.]], tracks=[[.5, -.5, .2]], progress=.4, busy=[], reserved=False)])


@pytest.fixture
def board(monkeypatch):
    monkeypatch.setenv("KUAVO_NO_BROWSER", "1")
    monkeypatch.setattr("brain.dashboard.webbrowser.open", lambda *_: pytest.fail("禁止自动启动浏览器"))
    b = DecisionBoard()
    assert b.start() == b.url == b.start()
    try:
        yield b
    finally:
        b.close()
        b.close()


def request(board, action, body=None, **headers):
    url = urlsplit(board.url)
    conn = HTTPConnection(url.hostname, url.port, timeout=3)
    try:
        fields = {"Origin": "http://" + url.netloc, "Content-Type": "application/json", **headers}
        path = action if action.startswith("/") else url.path + action
        payload = None if body is None else json.dumps(body).encode()
        conn.request("GET" if body is None else "POST", path, body=payload, headers=fields)
        res = conn.getresponse()
        return res.status, res.read()
    finally:
        conn.close()


def test_offline_page_inlines_assets_and_escapes_data(tmp_path):
    p = tmp_path / "run" / "decision.html"
    data = packet()
    data["mission"] = "红箱 </script><script>alert(1)</script>"
    write_html(p, data)
    html = p.read_text(encoding="utf8")
    assert data["mission"] not in html
    assert json.loads(html.split('id="record" type="application/json">')[1].split("</script>")[0]) == data
    assert all(s not in html for s in ("/*record*/", "/*css*/", "/*js*/", "<script src=", '<link rel="stylesheet"'))
    assert "工位选择" in html and "决策记录" in html
    assert "定位夹持" in html and "定位改派" in html


def test_publish_snapshot_and_reopen(board):
    url = urlsplit(board.url)
    assert url.hostname == "127.0.0.1" and len(url.path) > 25
    assert request(board, "")[0] == 200
    assert request(board, "/data")[0] == 404
    assert request(board, "data") == (200, b"null")
    p = packet()
    board.publish(p)
    p["samples"][0]["progress"] = .8
    assert json.loads(request(board, "data")[1]) == packet()
    board.publish(p)
    assert json.loads(request(board, "data")[1]) == p
    assert request(board, "update", dict(station="ST-02", available=False))[0] == 202
    old = board.url
    board.close()
    assert board.start() != old
    assert board.take_updates() == []
    assert request(board, "data") == (200, b"null")


def test_updates_are_local_bounded_and_consumed_once(board):
    busy = dict(station="ST-01", available=False)
    free = dict(station="ST-02", available=True)
    assert request(board, "update", busy)[0] == 409
    p = packet()
    board.publish(p)
    assert request(board, "update", busy, Origin="http://example.invalid")[0] == 403
    assert request(board, "update", busy, Host="example.invalid")[0] == 403
    for bad in ([], dict(busy, available=1), dict(busy, station="ST-03"), dict(busy, command="move")):
        assert request(board, "update", bad)[0] == 400
    assert board.take_updates() == []
    assert request(board, "update", busy)[0] == 202
    assert request(board, "update", busy)[0] == 409
    assert request(board, "update", free)[0] == 202
    assert board.take_updates() == [("ST-01", False), ("ST-02", True)]
    assert board.take_updates() == []
    p["samples"][0]["reserved"] = True
    board.publish(p)
    assert request(board, "update", busy)[0] == 409
    board.publish(dict(packet(), done=True))
    assert json.loads(request(board, "data")[1])["done"]
    assert request(board, "update", busy)[0] == 409
    board.publish(packet())
    assert request(board, "update", free)[0] == 202
    assert board.take_updates() == [("ST-02", True)]

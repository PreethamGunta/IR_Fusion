import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.p0
import yaml

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "scripts"))
import pq_runner  # noqa: E402


def _args(tmp, queue, **over):
    class A:
        pass
    a = A()
    a.queue = [str(queue)]
    a.status = str(tmp / "STATUS.md")
    a.exp_dir = str(tmp / "exp")
    a.hook = []
    a.poll_s = 1
    a.quota_min_gb = 0
    a.once = False
    for k, v in over.items():
        setattr(a, k, v)
    return a


def _q(tmp, items):
    p = tmp / "q.yaml"
    p.write_text(yaml.safe_dump({"items": items}))
    return p


def _item(iid, prio, done, cmd="true", requires=None):
    return {"id": iid, "prio": prio, "kind": "cpu", "est_node_h": 0.01,
            "requires": requires or [], "done": str(done), "cmd": cmd}


def test_priority_higher_first(tmp_path):
    q = _q(tmp_path, [_item("lo", 1, tmp_path / "lo.done"),
                      _item("hi", 9, tmp_path / "hi.done")])
    r = pq_runner.Runner(_args(tmp_path, q))
    assert r.pick(r.load())["id"] == "hi"


def test_pause_exits(tmp_path):
    q = _q(tmp_path, [_item("x", 1, tmp_path / "x.done")])
    (tmp_path / "exp" / "logs" / "chain").mkdir(parents=True, exist_ok=True)
    (tmp_path / "exp" / "logs" / "chain" / "PAUSE").write_text("x")
    r = pq_runner.Runner(_args(tmp_path, q))
    assert r.run() == 0


def test_reload_picks_new_item(tmp_path):
    q = _q(tmp_path, [])
    r = pq_runner.Runner(_args(tmp_path, q))
    assert r.pick(r.load()) is None
    _q(tmp_path, [_item("new", 5, tmp_path / "new.done")])
    assert r.pick(r.load())["id"] == "new"


def test_done_marker_marks_done(tmp_path):
    d = tmp_path / "x.done"; d.write_text("x")
    q = _q(tmp_path, [_item("x", 1, d)])
    r = pq_runner.Runner(_args(tmp_path, q))
    assert r.status_of(r.load()[0]) == "done"


def test_tie_break_yaml_order(tmp_path):
    q = _q(tmp_path, [_item("zeta", 5, tmp_path / "z.done"),
                      _item("alpha", 5, tmp_path / "a.done")])
    r = pq_runner.Runner(_args(tmp_path, q))
    assert r.pick(r.load())["id"] == "zeta"  # YAML order, not alphabetical


def test_optional_item_is_pickable(tmp_path):
    it = _item("sv_x", 993, tmp_path / "sv.done"); it["optional"] = True
    q = _q(tmp_path, [it])
    r = pq_runner.Runner(_args(tmp_path, q))
    assert r.status_of(r.load()[0]) == "ready"
    assert r.pick(r.load())["id"] == "sv_x"


def test_any_require(tmp_path):
    it = _item("any1", 5, tmp_path / "done", requires=["any:%s|%s" % (tmp_path / "nope", tmp_path / "also_nope")])
    q = _q(tmp_path, [it])
    r = pq_runner.Runner(_args(tmp_path, q))
    assert r.status_of(r.load()[0]) == "blocked"
    (tmp_path / "also_nope").write_text("x")
    assert r.status_of(r.load()[0]) == "ready"

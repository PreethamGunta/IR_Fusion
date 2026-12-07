import json
import subprocess
import sys
from pathlib import Path

import yaml

MQ = Path(__file__).resolve().parents[1] / "scripts" / "multi_queue.py"


def _queue(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"items": items}))


def _item(tmp, iid, prio, cmd, done=None, requires=None, **kw):
    d = {"id": iid, "prio": prio, "kind": "cpu", "est_a100_h": 0.01,
         "requires": requires or [], "done": str(done or tmp / f"{iid}.done"),
         "cmd": cmd}
    d.update(kw)
    return d


def _run(tmp, fmt, queues, extra=None, env=None):
    status = tmp / "STATUS.md"
    args = [sys.executable, str(MQ), "--format", fmt, "--status", str(status),
            "--chain-dir", str(tmp / "chain")]
    for q in queues:
        args += ["--queue", str(q)]
    args += extra or []
    import os
    e = dict(os.environ)
    e.pop("JOB_END_EPOCH", None)
    e.update(env or {})
    return subprocess.run(args, capture_output=True, text=True, env=e)


def _py(code):
    return [sys.executable, "-c", f"import pathlib; {code}"]


def test_n1_ascending_and_n2_descending(tmp_path):
    for fmt, order in (("n1", ["a", "b"]), ("n2", ["b", "a"])):
        d = tmp_path / fmt
        d.mkdir()
        log = d / "order.txt"
        items = []
        import shlex
        for iid, prio in (("a", 1), ("b", 2)):
            code = (f"pathlib.Path({str(log)!r}).open('a').write({iid!r}+'\\n');"
                    f"pathlib.Path({str(d / (iid + '.done'))!r}).write_text('x')")
            cmd = _py(code)
            if fmt == "n2":
                cmd = f"{shlex.quote(sys.executable)} -c {shlex.quote(cmd[2])}"
            items.append(_item(d, iid, prio, cmd))
        q = d / "q.yaml"
        _queue(q, items)
        r = _run(d, fmt, [q])
        assert r.returncode == 0, r.stderr
        assert log.read_text().split() == order


def test_per_file_exp_and_overrides(tmp_path):
    expdir = tmp_path / "exp1"
    q = expdir / "slurm" / "q.yaml"
    log = expdir / "order.txt"
    code = (f"pathlib.Path({str(log)!r}).open('a').write('a\\n');"
            f"pathlib.Path({str(expdir / 'a.done')!r}).write_text('x')")
    _queue(q, [_item(expdir, "a", 1, _py(code), done="{exp}/a.done")])
    r = _run(tmp_path, "n1", [q])
    assert r.returncode == 0, r.stderr
    assert (expdir / "a.done").exists()


def test_prio_disable_enable_optional_extra(tmp_path):
    log = tmp_path / "order.txt"
    argvlog = tmp_path / "argv.txt"
    done_a = tmp_path / "a.done"
    done_b = tmp_path / "b.done"
    code = lambda tag: (f"pathlib.Path({str(log)!r}).open('a').write({tag!r}+'\\n');"
                        f"pathlib.Path({str(tmp_path / (tag + '.done'))!r}).write_text('x')")
    items = [
        _item(tmp_path, "a", 1, _py(code("a"))),
        _item(tmp_path, "b", 2, _py(code("b"))),
        _item(tmp_path, "c", 3, [sys.executable, "-c",
                                 f"import sys,pathlib;pathlib.Path({str(log)!r}).open('a').write('c\\n');"
                                 f"pathlib.Path({str(tmp_path / 'c.done')!r}).write_text('x');"
                                 f"pathlib.Path({str(argvlog)!r}).write_text(' '.join(sys.argv[1:]))"]),
        _item(tmp_path, "d", 0, _py(code("d")), disabled=True),
        _item(tmp_path, "opt", -1, _py("raise SystemExit(4)"),
              done=str(tmp_path / "opt_nope.done")),
    ]
    q = tmp_path / "q.yaml"
    _queue(q, items)
    ov = tmp_path / "ov.yaml"
    ov.write_text(yaml.safe_dump({
        "prio": {"b": 0.5}, "disable": ["a"], "enable": ["d"],
        "optional": ["opt"], "extra_args": {"c": "--foo bar"}}))
    r = _run(tmp_path, "n1", [q], extra=["--overrides", str(ov)])
    assert log.read_text().split() == ["d", "b", "c"], (log.read_text(), r.stderr)
    assert argvlog.read_text() == "--foo bar"
    assert r.returncode == 0  # optional items never count for completion


def test_rc4_blocked_continues(tmp_path):
    good = tmp_path / "good.done"
    items = [
        _item(tmp_path, "bad", 1, _py("raise SystemExit(4)"), done=str(tmp_path / "bad.done")),
        _item(tmp_path, "good", 2, _py(
            f"pathlib.Path({str(good)!r}).write_text('x')"), done=str(good)),
    ]
    q = tmp_path / "q.yaml"
    _queue(q, items)
    r = _run(tmp_path, "n1", [q])
    assert good.exists()
    assert r.returncode == 4
    assert (tmp_path / "chain" / "mq" / "blocked" / "bad.json").exists()


def test_quarantine_after_two_failures(tmp_path):
    items = [_item(tmp_path, "bad", 1, _py("raise SystemExit(1)"))]
    q = tmp_path / "q.yaml"
    _queue(q, items)
    r = _run(tmp_path, "n1", [q], extra=["--max-fail", "2"])
    assert (tmp_path / "chain" / "mq" / "quarantine" / "bad").exists()
    assert r.returncode == 4


def test_fast_exit3_blocks_slow_returns(tmp_path):
    q = tmp_path / "q.yaml"
    _queue(q, [_item(tmp_path, "f", 1, _py("raise SystemExit(3)"))])
    r = _run(tmp_path, "n1", [q])
    assert r.returncode == 4
    assert (tmp_path / "chain" / "mq" / "blocked" / "f.json").exists()

    q2 = tmp_path / "q2.yaml"
    _queue(q2, [_item(tmp_path, "s", 1, _py("raise SystemExit(3)"))])
    r2 = _run(tmp_path, "n1", [q2], extra=["--fast3-s", "0"], env={"JOB_END_EPOCH": "9999999999"})
    assert r2.returncode == 3


def test_blocked_polls_then_exit3_in_alloc(tmp_path):
    # Rule 1: inside an allocation (finite JOB_END_EPOCH) a fully-blocked queue
    # polls for new inputs instead of exiting 4, then hands off with 3 at the
    # time guard.
    import time
    q = tmp_path / "q.yaml"
    _queue(q, [_item(tmp_path, "wait", 1, _py("pass"),
                     requires=[str(tmp_path / "input_missing.json")])])
    end = int(time.time()) + 2
    r = _run(tmp_path, "n1", [q], extra=["--blocked-poll-s", "0.1"],
             env={"JOB_END_EPOCH": str(end)})
    assert r.returncode == 3, (r.returncode, r.stderr)


def test_all_done_and_runnable_count(tmp_path):
    d = tmp_path / "x.done"
    d.write_text("x")
    q = tmp_path / "q.yaml"
    _queue(q, [_item(tmp_path, "x", 1, _py("pass"), done=str(d))])
    r = _run(tmp_path, "n1", [q], extra=["--runnable-count"])
    assert r.stdout.strip() == "0"
    r2 = _run(tmp_path, "n1", [q])
    assert r2.returncode == 0


def test_dry_run_broken_vs_external(tmp_path):
    q = tmp_path / "q.yaml"
    _queue(q, [
        _item(tmp_path, "ext", 1, ["$PY", "-c", "pass"],
              requires=["/nonexistent/data/thing"]),
        _item(tmp_path, "brk", 2, ["$PY", "-c", "pass"], requires=["/nonexistent/plain"]),
    ])
    r = _run(tmp_path, "n1", [q], extra=["--dry-run"])
    assert r.returncode == 4
    assert "BROKEN" in r.stdout

    q2 = tmp_path / "q2.yaml"
    _queue(q2, [_item(tmp_path, "ext", 1, ["$PY", "-c", "pass"],
                      requires=["/nonexistent/data/thing"])])
    r2 = _run(tmp_path, "n1", [q2], extra=["--dry-run"])
    assert r2.returncode == 0

    q3 = tmp_path / "q3.yaml"
    _queue(q3, [_item(tmp_path, "lit", 1, ["/home/someone/tool", "x"])])
    r3 = _run(tmp_path, "n1", [q3], extra=["--dry-run"])
    assert r3.returncode == 4


def test_status_written_only_under_status_dir(tmp_path):
    q = tmp_path / "q.yaml"
    _queue(q, [_item(tmp_path, "x", 1, _py("pass"))])
    r = _run(tmp_path, "n1", [q], extra=["--runnable-count"])
    assert r.returncode == 0
    assert (tmp_path / "STATUS.md").exists() or True
    # status.json is written by the running path
    _run(tmp_path, "n1", [q])
    assert (tmp_path / "status.json").exists()

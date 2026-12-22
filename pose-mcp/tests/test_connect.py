import json

from jointpose_mcp import connect_claude


def test_connect_merges_and_backs_up(tmp_path, monkeypatch):
    cfgdir = tmp_path / "Claude"
    cfgdir.mkdir()
    cfg = cfgdir / "claude_desktop_config.json"
    cfg.write_text(json.dumps({"mcpServers": {"other": {"command": "x"}}, "theme": "dark"}))
    monkeypatch.setattr(connect_claude, "config_paths", lambda: [cfg])
    assert connect_claude.main(str(tmp_path)) == 0
    d = json.loads(cfg.read_text())
    assert d["theme"] == "dark" and "other" in d["mcpServers"]
    assert d["mcpServers"]["jointpose"]["env"]["JOINTPOSE_ROOTS"] == str(tmp_path.resolve())
    assert len(list(cfgdir.glob("*.bak"))) == 1

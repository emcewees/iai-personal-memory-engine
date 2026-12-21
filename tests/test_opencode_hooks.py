"""OpenCode host wiring: the unchanged core recall scripts plus the ambient
plugin, placed under the OpenCode config dir. There is no config file to
patch; a plugin file we did not write is never touched.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from importlib import resources as _res

import pytest

from iai_mcp.cli import _build_parser
from iai_mcp.cli._capture import (
    cmd_capture_hooks_install,
    cmd_capture_hooks_status,
    cmd_capture_hooks_uninstall,
)
from iai_mcp.cli._opencode_hooks import (
    _HOOK_SCRIPTS,
    _PLUGIN_NAME,
    _PLUGIN_TEMPLATE,
    _RECALL_RENDER_HELPER,
    install_opencode_hooks,
    status_opencode_hooks,
    uninstall_opencode_hooks,
)


@pytest.fixture()
def oc_home(tmp_path, monkeypatch):
    home = tmp_path / "opencode-home"
    monkeypatch.setenv("IAI_MCP_OPENCODE_HOME", str(home))
    return home


class TestInstaller:
    def test_install_places_scripts_helper_and_plugin(self, oc_home):
        assert install_opencode_hooks() == 0
        for name in _HOOK_SCRIPTS:
            dst = oc_home / "iai-hooks" / name
            assert dst.exists(), name
            assert dst.stat().st_mode & 0o100, f"{name} must be executable"
        assert (oc_home / "iai-hooks" / _RECALL_RENDER_HELPER).exists()
        plugin = oc_home / "plugins" / _PLUGIN_NAME
        template = _res.files("iai_mcp") / "_deploy" / "hooks" / _PLUGIN_TEMPLATE
        assert plugin.read_bytes() == template.read_bytes()

    def test_plugin_finds_its_hooks_dir_as_a_sibling(self, oc_home):
        install_opencode_hooks()
        text = (oc_home / "plugins" / _PLUGIN_NAME).read_text()
        assert '"iai-hooks"' in text
        assert "dirname(dirname(fileURLToPath(import.meta.url)))" in text

    def test_install_is_idempotent_and_refreshes_a_stale_plugin(self, oc_home):
        install_opencode_hooks()
        plugin = oc_home / "plugins" / _PLUGIN_NAME
        good = plugin.read_bytes()
        plugin.write_text(plugin.read_text() + "\n// stale edit\n")
        assert install_opencode_hooks() == 0
        assert plugin.read_bytes() == good

    def test_install_refuses_to_overwrite_a_foreign_plugin(self, oc_home):
        (oc_home / "plugins").mkdir(parents=True)
        foreign = oc_home / "plugins" / _PLUGIN_NAME
        foreign.write_text("export default { id: 'mine' }\n")
        assert install_opencode_hooks() == 1
        assert foreign.read_text() == "export default { id: 'mine' }\n"
        assert not (oc_home / "iai-hooks").exists()

    def test_uninstall_removes_only_ours(self, oc_home):
        (oc_home / "plugins").mkdir(parents=True)
        other = oc_home / "plugins" / "other.js"
        other.write_text("export default {}\n")
        install_opencode_hooks()
        assert uninstall_opencode_hooks() == 0
        assert not (oc_home / "plugins" / _PLUGIN_NAME).exists()
        assert not (oc_home / "iai-hooks").exists()
        assert other.exists()

    def test_uninstall_keeps_a_foreign_plugin(self, oc_home):
        (oc_home / "plugins").mkdir(parents=True)
        foreign = oc_home / "plugins" / _PLUGIN_NAME
        foreign.write_text("export default { id: 'mine' }\n")
        assert uninstall_opencode_hooks() == 1
        assert foreign.exists()

    def test_uninstall_keeps_user_files_in_the_hooks_dir(self, oc_home):
        install_opencode_hooks()
        mine = oc_home / "iai-hooks" / "mine.sh"
        mine.write_text("#!/bin/sh\n")
        assert uninstall_opencode_hooks() == 0
        assert mine.exists()

    def test_status_reflects_install_state(self, oc_home, capsys):
        assert status_opencode_hooks() == 1
        install_opencode_hooks()
        assert status_opencode_hooks() == 0
        plugin = oc_home / "plugins" / _PLUGIN_NAME
        plugin.write_text(plugin.read_text() + "\n// drift\n")
        assert status_opencode_hooks() == 1
        assert "STALE" in capsys.readouterr().out
        uninstall_opencode_hooks()
        assert status_opencode_hooks() == 1

    def test_xdg_config_home_is_honoured(self, tmp_path, monkeypatch):
        monkeypatch.delenv("IAI_MCP_OPENCODE_HOME", raising=False)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
        assert install_opencode_hooks() == 0
        assert (tmp_path / "xdg" / "opencode" / "plugins" / _PLUGIN_NAME).exists()


class TestPlugin:
    @pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
    def test_plugin_parses(self, oc_home):
        install_opencode_hooks()
        plugin = oc_home / "plugins" / _PLUGIN_NAME
        proc = subprocess.run(
            ["node", "--check", str(plugin)], capture_output=True, text=True,
        )
        assert proc.returncode == 0, proc.stderr

    def test_plugin_forwards_cwd_to_the_per_turn_hook(self):
        text = (
            _res.files("iai_mcp") / "_deploy" / "hooks" / _PLUGIN_TEMPLATE
        ).read_text(encoding="utf-8")
        assert "...(cwd ? { cwd } : {})" in text, (
            "the per-turn hook scopes recall by the cwd the plugin forwards"
        )
        assert "cwd: cwd || \"\"" in text, "spool header must carry the cwd"


_FAKE_CTX = r"""
import plugin from "./plugin.mjs";
const calls = [];
const hooks = {};
const ctx = {
  location: { directory: process.cwd() },
  session: {
    get: async () => ({}),
    hook: async (name, fn) => { hooks[name] = fn; },
    instructions: { entry: {
      put: async (i) => calls.push(["put", i.key, i.value]),
      remove: async (i) => calls.push(["remove", i.key]),
    } },
  },
  event: { subscribe: async function* () {} },
};
await plugin.setup(ctx);
const out = [];
for (const prompt of ["first question here", "second question here"]) {
  await hooks.prompt({ sessionID: "ses_t", messageID: "m", prompt: { text: prompt } });
  const ev = { sessionID: "ses_t", kind: "agent", system: [] };
  await hooks.context(ev);
  await hooks.context({ sessionID: "ses_t", kind: "agent", system: [] });
  out.push(ev.system.map((b) => b.text));
}
console.log(JSON.stringify({ calls, out }));
"""


class TestPluginCacheStability:
    @pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
    def test_per_turn_pack_stays_out_of_the_system_prompt(self, oc_home, tmp_path):
        hooks = tmp_path / "hooks"
        hooks.mkdir()
        (hooks / "iai-mcp-session-recall.sh").write_text("#!/bin/sh\necho STABLE\n")
        (hooks / "iai-mcp-per-turn-recall.sh").write_text(
            "#!/bin/sh\necho TURN-$(python3 -c 'import sys,json;print(json.load(sys.stdin)[\"prompt\"][:5])')\n"
        )
        work = tmp_path / "work"
        work.mkdir()
        (work / "plugin.mjs").write_text(
            (_res.files("iai_mcp") / "_deploy" / "hooks" / _PLUGIN_TEMPLATE).read_text(encoding="utf-8")
        )
        (work / "run.mjs").write_text(_FAKE_CTX)
        env = {
            **os.environ,
            "IAI_MCP_OPENCODE_HOOKS_DIR": str(hooks),
            "IAI_MCP_OPENCODE_SPOOL_DIR": str(tmp_path / "spool"),
            "IAI_MCP_STORE": str(tmp_path / "store"),
        }
        proc = subprocess.run(
            ["node", "run.mjs"], cwd=work, env=env, capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 0, proc.stderr
        got = json.loads(proc.stdout.strip().splitlines()[-1])
        # The system prompt is identical on every call: only the stable session pack.
        assert got["out"] == [["STABLE"], ["STABLE"]]
        # The changing pack goes to the keyed entry, once per distinct text.
        puts = [c for c in got["calls"] if c[0] == "put"]
        assert [c[1] for c in puts] == ["iai-turn-recall", "iai-turn-recall"]
        assert "TURN-first" in puts[0][2] and "TURN-secon" in puts[1][2]


class TestCli:
    def test_target_choice_is_accepted(self):
        args = _build_parser().parse_args(
            ["capture-hooks", "install", "--target", "opencode"]
        )
        assert args.target == "opencode"

    def test_dispatch_through_capture_hooks(self, oc_home, capsys):
        ns = argparse.Namespace(target="opencode")
        assert cmd_capture_hooks_install(ns) == 0
        assert (oc_home / "plugins" / _PLUGIN_NAME).exists()
        assert cmd_capture_hooks_status(ns) == 0
        assert cmd_capture_hooks_uninstall(ns) == 0
        assert not (oc_home / "plugins" / _PLUGIN_NAME).exists()

    def test_all_skips_an_absent_opencode_home(self, oc_home, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv("HOME", str(tmp_path / "fake-home"))
        for var in (
            "IAI_MCP_CODEX_HOME", "IAI_MCP_CURSOR_HOME", "IAI_MCP_HERMES_HOME",
            "IAI_MCP_ANTIGRAVITY_CONFIG_DIR", "IAI_MCP_OPENCLAW_HOME",
        ):
            monkeypatch.setenv(var, str(tmp_path / "absent" / var))
        (tmp_path / "fake-home").mkdir()
        cmd_capture_hooks_install(argparse.Namespace(target="all"))
        assert "opencode:" in capsys.readouterr().out
        assert not oc_home.exists(), "'all' must not fabricate the OpenCode dir"

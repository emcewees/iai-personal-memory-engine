"""OpenCode plugin wiring (sst/opencode 2, `{ id, setup }` plugin shape).

OpenCode has no shell-hook config: it loads every `*.js` file in
`<config>/plugins/` and hands it a session/event context. So the install is
file placement only, with no config file to patch. The safety rule is the
file-level one: a plugin file that does not carry our marker is never
overwritten or removed.

The plugin runs the unchanged core scripts: `iai-mcp-session-recall.sh` for
the stable system block and `iai-mcp-per-turn-recall.sh` (plus its
`_recall_render.py`) for the per-turn block. Capture needs no transcript
file: the plugin stages each user/assistant turn as a complete spool file
for the daemon's deferred drain, the same contract the Hermes adapter uses.
"""
from __future__ import annotations

import os
import shutil
import stat
from importlib import resources as _res
from pathlib import Path

_MARKER = "iai-mcp-opencode"

_PLUGIN_TEMPLATE = "iai-mcp-opencode-ambient.js"
_PLUGIN_NAME = "iai-ambient.js"

_HOOK_SCRIPTS = (
    "iai-mcp-session-recall.sh",
    "iai-mcp-per-turn-recall.sh",
)

# Deployed next to the scripts in lockstep, never executed on its own: the
# per-turn hook imports it by name from its own directory.
_RECALL_RENDER_HELPER = "_recall_render.py"


def _opencode_home() -> Path:
    env = os.environ.get("IAI_MCP_OPENCODE_HOME")
    if env:
        return Path(env).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg).expanduser() / "opencode"
    return Path.home() / ".config" / "opencode"


def _opencode_paths() -> "tuple[Path, Path]":
    """(hooks dir, plugin file). The plugin resolves the hooks dir as
    `../iai-hooks` relative to itself, so the two must stay siblings."""
    home = _opencode_home()
    return home / "iai-hooks", home / "plugins" / _PLUGIN_NAME


def _is_ours(path: Path) -> bool:
    try:
        return _MARKER in path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False


def install_opencode_hooks() -> int:
    hooks_dir, plugin = _opencode_paths()

    templates = _res.files("iai_mcp") / "_deploy" / "hooks"
    wanted = (*_HOOK_SCRIPTS, _RECALL_RENDER_HELPER, _PLUGIN_TEMPLATE)
    missing = [n for n in wanted if not (templates / n).exists()]
    if missing:
        print(f"ERROR: hook templates missing in package data: {missing}")
        return 1

    if plugin.exists() and not _is_ours(plugin):
        print(
            f"NOT installed: {plugin} exists and was not written by this "
            "installer. Move it aside (or merge by hand), then re-run."
        )
        return 1

    hooks_dir.mkdir(parents=True, exist_ok=True)
    for name in (*_HOOK_SCRIPTS, _RECALL_RENDER_HELPER):
        dst = hooks_dir / name
        dst.write_bytes((templates / name).read_bytes())
        if name != _RECALL_RENDER_HELPER:
            dst.chmod(dst.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)
        print(f"installed: {dst}")

    plugin.parent.mkdir(parents=True, exist_ok=True)
    plugin.write_bytes((templates / _PLUGIN_TEMPLATE).read_bytes())
    print(f"installed: {plugin}")

    print(
        "\nNote: restart OpenCode to load the plugin. Set "
        "IAI_MCP_OPENCODE_AMBIENT=0 to disable it, or "
        "IAI_MCP_OPENCODE_RECALL=0 / IAI_MCP_OPENCODE_CAPTURE=0 to disable "
        "one half."
    )
    return 0


def uninstall_opencode_hooks() -> int:
    hooks_dir, plugin = _opencode_paths()

    for name in (*_HOOK_SCRIPTS, _RECALL_RENDER_HELPER):
        dst = hooks_dir / name
        if dst.exists():
            dst.unlink()
            print(f"removed: {dst}")
        else:
            print(f"(not present) {dst}")
    shutil.rmtree(hooks_dir / "__pycache__", ignore_errors=True)
    try:
        hooks_dir.rmdir()
    except OSError:
        pass

    if not plugin.exists():
        print(f"(not present) {plugin}")
        return 0
    if not _is_ours(plugin):
        print(
            f"NOT removed: {plugin} was not written by this installer — "
            "remove it by hand if it is yours to remove."
        )
        return 1
    plugin.unlink()
    print(f"removed: {plugin}")
    return 0


def status_opencode_hooks() -> int:
    hooks_dir, plugin = _opencode_paths()
    templates = _res.files("iai_mcp") / "_deploy" / "hooks"

    def _state(template_name: str, installed: Path) -> str:
        # PRESENT alone hides a stale install: an old plugin or hook body
        # silently lacks the features the daemon expects until reinstall.
        template = templates / template_name
        if not installed.exists():
            return "MISSING"
        if not template.exists():
            return "PRESENT"
        return "PRESENT" if installed.read_bytes() == template.read_bytes() else "STALE"

    all_current = True
    for name in (*_HOOK_SCRIPTS, _RECALL_RENDER_HELPER):
        state = _state(name, hooks_dir / name)
        all_current = all_current and state == "PRESENT"
        print(f"{name}: installed {state} ({hooks_dir / name})")

    plugin_state = _state(_PLUGIN_TEMPLATE, plugin)
    if plugin_state != "MISSING" and not _is_ours(plugin):
        plugin_state = "FOREIGN"
    all_current = all_current and plugin_state == "PRESENT"
    print(f"OpenCode plugin {_PLUGIN_NAME}: {plugin_state} ({plugin})")

    if all_current:
        print("\nstatus: ACTIVE — OpenCode plugin and hook scripts installed")
        return 0
    print("\nstatus: INACTIVE — run: iai-mcp capture-hooks install --target opencode")
    return 1

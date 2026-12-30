"""Claude Code hook: GPU work on the shared RTX 3090 goes through the GPU lock (CLAUDE.md, "GPU lock").

Registered in .claude/settings.json for two events:

  SubagentStart   puts the rule into every subagent's context. Explore and Plan don't load CLAUDE.md.
  PreToolUse      refuses a Bash or PowerShell command that starts a GPU program without the lock.

A guard against not knowing or forgetting, not a sandbox: it reads the command and any script the
command names, so a program started some other way still gets through. The lock is Windows-only, and so
is this. Check it with: python .claude/hooks/test_gpu_lock_guard.py
"""
import json
import os
import re
import sys

RULE = (
    "This machine has one RTX 3090 shared by many sessions. Anything that touches CUDA (ninfer-serve, "
    "ninfer_bench, ninfer-perplexity, GPU tests, nsys, ncu) must hold the GPU lock, taken and released in the "
    "same PowerShell call, from the repository root: "
    ". tools/gpu-lock.ps1; Invoke-WithGpuLock { <GPU work> }   "
    "For tests use: pwsh tools/run-tests.ps1 -GpuOnly -Regex '<area>' (or -CpuOnly, which needs no lock)."
)
HOW_TO_PASS = (
    " If this command never uses the GPU, hide the card from it by setting CUDA_VISIBLE_DEVICES=-1 in the same "
    "command. Don't work around this check: another session may be measuring."
)

# Programs that use the card, by file name without .exe.
GPU_PROGRAM = re.compile(r"(ninfer|ninfer-serve\S*|ninfer-perplexity|ninfer_\w*(bench|tests?)|nsys|ncu)", re.I)
SCRIPT = re.compile(r"\.(ps1|py|sh|bat|cmd)$", re.I)
LAUNCHER = re.compile(r"(^|[\\/])run\.(bat|sh)$", re.I)   # starts the server through a variable
# A Python script that starts one: it names the program file and starts processes.
PYTHON_STARTS = re.compile(r"(ninfer-serve|ninfer-perplexity|ninfer_bench|ninfer_tests)[\w-]*\.exe", re.I)
# The command, or the script it runs, takes the lock itself.
LOCKED = re.compile(r"Invoke-WithGpuLock|Enter-GpuLock|gpu-lock\.ps1|ninfer-gpu\.lock|run-tests\.ps1|run_locked\.ps1", re.I)
HIDDEN = re.compile(r"CUDA_VISIBLE_DEVICES\s*=\s*['\"]?-1")
HARMLESS_FLAG = re.compile(r"(^|\s)(--help|--version|--list|--print-settings|-h)(\s|$)|\b(ba)?sh\s+-n\s")
WRAPPERS = {"timeout", "time", "nohup", "env", "exec", "command", "start", "start-process", "cmd", "call", "bash", "sh",
            "pwsh", "powershell", "python", "python3", "py", "do", "then", "else", "if", "while", "until", "!"}


def segments(command):
    """The command's simple commands: split on separators that are not inside quotes."""
    # A here-document or here-string is text, not commands.
    command = re.sub(r"<<-?\s*(['\"]?)(\w+)\1([^\n]*)\n.*?\n\s*\2(?=\s|$)", r"\3", command, flags=re.S)
    command = re.sub(r"@(['\"])\r?\n.*?\n\1@", "''", command, flags=re.S)
    command = re.sub(r"^\s*#.*$", "", command, flags=re.M)   # an apostrophe in a comment opens no quote
    part, quote, out = "", None, []
    for ch in command:
        if quote:
            quote = None if ch == quote else quote
            part += ch
        elif ch in "'\"":
            quote = ch
            part += ch
        elif ch in ";|&\n(){}":
            out.append(part)
            part = ""
        else:
            part += ch
    return [s.strip() for s in out + [part] if s.strip() and not s.strip().startswith("#")]


def program_and_rest(segment):
    """The program a simple command runs, past assignments and wrappers, with its arguments."""
    segment = re.sub(r"^\$[\w:]+\s*=\s*", "", segment)   # PowerShell: $x = <command>
    if re.match(r"(['\"])(?!.*?\.exe\1)", segment, re.I):
        return "", []                                     # a string, not a quoted program
    tokens = [t.strip("'\"") for t in re.findall(r"(?:[^\s'\"]|'[^']*'|\"[^\"]*\")+", segment)]
    wrappers = []
    while tokens:
        name = re.split(r"[\\/]", tokens[0])[-1].lower()
        name = name[:-4] if name.endswith(".exe") else name
        if name in WRAPPERS:
            wrappers.append(name)
        elif not (wrappers and (tokens[0].startswith("-") or re.fullmatch(r"/c|\d+[smh]?", tokens[0]))) \
                and not re.match(r"\w+=", tokens[0]):
            return name, tokens
        tokens = tokens[1:]
    return "", []


def runs_gpu_tests(tokens):
    text = " ".join(tokens)
    return not re.search(r"(^|\s)(-N|--show-only\S*)(\s|$)|-L\s*\^?cpu|build-host", text)


# A script's own ctest is left alone: scripts/build.ps1 runs it only when asked to.
def script_uses_gpu(path, cwd):
    if re.match(r"test[-_]", re.split(r"[\\/]", path)[-1]):
        return False   # the tools' own unit tests, which run without a card
    if LAUNCHER.search(path):
        return True
    path = re.sub(r"^/([a-zA-Z])/", r"\1:/", path)
    try:
        with open(os.path.join(cwd, path), encoding="utf-8", errors="replace") as f:
            text = f.read(1 << 20)
    except OSError:
        return False
    if LOCKED.search(text):
        return False
    if path.lower().endswith(".py"):
        return bool(PYTHON_STARTS.search(text)) and "subprocess" in text
    return needs_lock(text, cwd, scripts=False) is not None


def needs_lock(command, cwd=".", scripts=True):
    """What in the command would use the GPU without the lock, or None."""
    if LOCKED.search(command) or HIDDEN.search(command):
        return None
    for segment in segments(command):
        name, tokens = program_and_rest(segment)
        if not name or HARMLESS_FLAG.search(segment) or "build-host" in tokens[0]:
            continue
        if scripts and name == "ctest" and runs_gpu_tests(tokens):
            return "ctest"
        if GPU_PROGRAM.fullmatch(name):
            return name
        if scripts and SCRIPT.search(tokens[0]) and script_uses_gpu(tokens[0], cwd):
            return tokens[0]
    return None


def main():
    if os.name != "nt":
        return
    event = json.load(sys.stdin)
    name = event.get("hook_event_name")
    if name == "SubagentStart":
        out = {"hookEventName": name, "additionalContext": RULE}
    elif name == "PreToolUse":
        what = needs_lock(event.get("tool_input", {}).get("command", ""), event.get("cwd") or ".")
        if not what:
            return
        out = {"hookEventName": name, "permissionDecision": "deny",
               "permissionDecisionReason": f"Blocked: `{what}` would use the GPU without the GPU lock. " + RULE + HOW_TO_PASS}
    else:
        return
    print(json.dumps({"hookSpecificOutput": out}))


if __name__ == "__main__":
    main()

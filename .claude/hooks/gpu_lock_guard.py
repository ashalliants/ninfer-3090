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

# Programs that use the card, by file name without its extension.
GPU_PROGRAM = re.compile(r"(ninfer|ninfer-serve[\w.-]*|ninfer-perplexity|ninfer_\w*(bench(es)?|tests?)|nsys|ncu)", re.I)
SCRIPT = re.compile(r"\.(ps1|py|sh|bat|cmd)$", re.I)
LAUNCHER = re.compile(r"(^|[\\/])run\.(bat|sh)$", re.I)   # starts the server through a variable
# A Python script that starts one: it names the program file and starts processes.
PYTHON_STARTS = re.compile(r"(ninfer-serve|ninfer-perplexity|ninfer_bench(es)?|ninfer_tests)[\w-]*\.exe", re.I)
# What takes the lock in a Python script, comments aside. Where in it the lock is held is not worked out.
PYTHON_LOCKS = re.compile(r"Invoke-WithGpuLock\b|Enter-GpuLock\b|\bopen\b.*ninfer-gpu\.lock|ninfer-gpu\.lock.*\bopen\b", re.I | re.S)
FUNCTION = re.compile(r"(?:^|(?<=[\n;]))\s*(?:function\s+([\w:-]+)\s*(?:\([^)]*\))?|(\w+)\s*\(\))\s*\{", re.I)
SCRIPT_COMMENT = re.compile(r"<#.*?#>|\"\"\".*?\"\"\"|\'\'\'.*?\'\'\'|(?:^|(?<=\s))#[^\n]*|^\s*(?:rem\b|::)[^\n]*", re.I | re.S | re.M)
# In a command, only the helper counts, and only for what it covers.
LOCK_BLOCK = re.compile(r"(?:^|[;&|\n{(])\s*Invoke-WithGpuLock\b[^{;\n]*\{", re.I)
TAKES_LOCK = re.compile(r"^(\$[\w:]+\s*=\s*)?Enter-GpuLock\b", re.I)
RELEASES_LOCK = re.compile(r"^Exit-GpuLock\b", re.I)
# CUDA_VISIBLE_DEVICES set for one command (bash), or for the rest of the shell.
CARD_FOR_ONE = re.compile(r"^(?:(?:env|time)\s+)*(?:\w+=\S*\s+)*CUDA_VISIBLE_DEVICES=(\S*)\s+\S")
CARD_FOR_REST = re.compile(r"^(?:export\s+(?:\w+=(?:[\"][^\"]*[\"]|\S*)\s+)*|\$env:)CUDA_VISIBLE_DEVICES\s*=\s*(\S*)", re.I)
HARMLESS_FLAG = re.compile(r"(^|\s)(--help|--version|--list|--print-settings|-h)(\s|$)|\b(ba)?sh\s+-n\s")
WRAPPERS = {"timeout", "time", "nohup", "env", "exec", "command", "start", "start-process", "cmd", "call", "bash", "sh",
            "pwsh", "powershell", "python", "python3", "py", "do", "then", "else", "if", "while", "until", "!"}


def block_end(command, start):
    """Just past the brace that closes the one before start, skipping quoted text; None if it never closes."""
    depth, quote = 1, None
    for i in range(start, len(command)):
        ch = command[i]
        if quote:
            quote = None if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch in "{}":
            depth += 1 if ch == "{" else -1
            if not depth:
                return i + 1
    return None


def without_locked_blocks(command):
    """The command with the body of every Invoke-WithGpuLock { ... } removed. One that never closes stays."""
    at = 0
    while match := LOCK_BLOCK.search(command, at):
        end = block_end(command, match.end())
        if end is None:
            at = match.end()
        else:
            command = command[:match.start()] + "\n" + command[end:]
            at = match.start()
    return command


def inner_command(segment):
    """The command inside `pwsh -Command "..."`, `bash -c '...'` or `cmd /c "..."`."""
    match = re.match(r"[^'\"]*?\b(?:pwsh|powershell|bash|sh|cmd)(?:\.exe)?\s(?:[^'\"]*\s)?(?:-c|-lc|-command|/c)\s+(['\"])(.*)\1", segment, re.I | re.S)
    return match.group(2) if match else ""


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
    if re.match(r"\$[\w:]+\s*=\s*['\"]", segment):
        return "", []                                     # PowerShell: $x = "a string"
    segment = re.sub(r"^\$[\w:]+\s*=\s*", "", segment)   # PowerShell: $x = <command>
    if re.match(r"(['\"])(?!.*?\.exe\1)", segment, re.I):
        return "", []                                     # a string, not a quoted program
    tokens = [t.strip("'\"") for t in re.findall(r"(?:[^\s'\"]|'[^']*'|\"[^\"]*\")+", segment)]
    wrappers = []
    while tokens:
        name = re.split(r"[\\/]", tokens[0])[-1].lower()
        name = re.sub(r"\.(exe|bat|cmd)$", "", name)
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


def script_uses_gpu(path, cwd):
    if re.match(r"test[-_]", re.split(r"[\\/]", path)[-1]):
        return False   # the tools' own unit tests, which run without a card
    if LAUNCHER.search(path):
        return True
    if re.search(r"(^|[\\/])run-tests\.ps1$", path, re.I):
        return False   # takes the lock for each GPU test
    path = re.sub(r"^/([a-zA-Z])/", r"\1:/", path)
    try:
        with open(os.path.join(cwd, path), encoding="utf-8", errors="replace") as f:
            text = f.read(1 << 20)
    except OSError:
        return False
    code = SCRIPT_COMMENT.sub("", text)
    if path.lower().endswith(".py"):
        # The usage text counts for what it starts (the program may be an argument), but not for the lock.
        return bool(PYTHON_STARTS.search(text)) and "subprocess" in code and not PYTHON_LOCKS.search(code)
    text = code
    # A function that starts a GPU program is one itself: what matters is where it is called.
    starters, at = set(), 0
    while match := FUNCTION.search(text, at):
        end = block_end(text, match.end())
        if end is None:
            break
        if needs_lock(text[match.end():end - 1], cwd, scripts=False, starters=starters):
            starters.add((match.group(1) or match.group(2)).lower())
        text = text[:match.start()] + "\n" + text[end:]
        at = match.start()
    return needs_lock(text, cwd, scripts=False, starters=starters) is not None


def needs_lock(command, cwd=".", scripts=True, starters=()):
    """What in the command would use the GPU without the lock, or None."""
    locked = hidden = False
    for segment in segments(without_locked_blocks(command)):
        if TAKES_LOCK.search(segment):
            locked = True
        elif RELEASES_LOCK.search(segment):
            locked = False
        if setting := CARD_FOR_REST.search(segment):
            hidden = setting.group(1).strip("'\"") == "-1"
        one = CARD_FOR_ONE.search(segment)
        if locked or (one.group(1).strip("'\"") == "-1" if one else hidden):
            continue
        if inner := inner_command(segment):
            if what := needs_lock(inner, cwd, scripts, starters):
                return what
            continue
        name, tokens = program_and_rest(segment)
        if not name or HARMLESS_FLAG.search(segment) or "build-host" in tokens[0]:
            continue
        if name == "ctest" and runs_gpu_tests(tokens):
            return "ctest"
        if GPU_PROGRAM.fullmatch(name) or name in starters:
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

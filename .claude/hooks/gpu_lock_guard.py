"""Claude Code hook: GPU work on the shared RTX 3090 goes through the GPU lock (CLAUDE.md, "GPU lock").

Registered in .claude/settings.json for two events:

  SubagentStart   puts the rule into every subagent's context. Explore and Plan don't load CLAUDE.md.
  PreToolUse      refuses a Bash or PowerShell command that starts a GPU program without the lock.

A guard against not knowing or forgetting, not a sandbox: it reads the command and any script the
command names, so a program started some other way still gets through. A command that mentions a GPU
program and that it cannot parse is refused. The lock is Windows-only, and so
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
GPU_PROGRAM = re.compile(r"(ninfer|ninfer-serve[\w.-]*|ninfer-perplexity|ninfer-(multi-gpu|tp)-probe|ninfer_\w*(bench(es)?|tests?)|nsys|ncu)", re.I)
SCRIPT = re.compile(r"\.(ps1|py|sh|bat|cmd)$", re.I)
# Safe in any checkout of this repository: the first takes the lock for each GPU test, the others run stand-ins.
OWN_SCRIPTS = ("tools/run-tests.ps1", "tests/tools/test-run-bat.ps1", "tests/release/test-package-release-imports.ps1")
LAUNCHER = re.compile(r"(^|[\\/])run\.(bat|sh)$", re.I)   # starts the server through a variable
# A Python script that starts one: it can start processes, and it or its arguments name the program.
PYTHON_STARTS = re.compile(r"\b(ninfer-serve|ninfer-perplexity|ninfer_bench(es)?|ninfer_tests)\b", re.I)
PYTHON_SPAWNS = re.compile(r"\bsubprocess\b|\bos\.(system|popen|spawn\w*|exec\w*|startfile)\b")
# What takes the lock in a Python script, comments aside. Where in it the lock is held is not worked out.
PYTHON_LOCKS = re.compile(r"Invoke-WithGpuLock\b|Enter-GpuLock\b|\bopen\b.*ninfer-gpu\.lock|ninfer-gpu\.lock.*\bopen\b", re.I | re.S)
FUNCTION = re.compile(r"(?:^|(?<=[\n;]))\s*(?:function\s+([\w:-]+)\s*(?:\([^)]*\))?|(\w+)\s*\(\))\s*\{", re.I)
SCRIPT_COMMENT = re.compile(r"<#.*?#>|\"\"\".*?\"\"\"|\'\'\'.*?\'\'\'|(?:^|(?<=\s))#[^\n]*|^\s*(?:rem\b|::)[^\n]*", re.I | re.S | re.M)
# In a command, only the helper counts, and only for what it covers.
LOCK_BLOCK = re.compile(r"(?:^|[;&|\n{(])\s*Invoke-WithGpuLock\b[^{;\n]*\{", re.I)
ON_WAIT = re.compile(r"\s-O\w*:?\s*\{$", re.I)   # its other block, which runs before the lock is held
TAKES_LOCK = re.compile(r"^(\$[\w:]+\s*=\s*)?Enter-GpuLock\b", re.I)
RELEASES_LOCK = re.compile(r"^Exit-GpuLock\b", re.I)
# CUDA_VISIBLE_DEVICES set for one command (bash), or for the rest of the shell.
CARD_FOR_ONE = re.compile(r"^(?:(?:env|time)\s+)*(?:\w+=\S*\s+)*CUDA_VISIBLE_DEVICES=(\S*)\s+\S")
CARD_FOR_REST = re.compile(r"^(?:export\s+(?:\w+=(?:[\"][^\"]*[\"]|\S*)\s+)*|\$env:)CUDA_VISIBLE_DEVICES\s*=\s*(\S*)", re.I)
HARMLESS_FLAG = re.compile(r"(^|\s)(--help|--version|--list|--print-settings|-h)(\s|$)|\b(ba)?sh\s+-n\s")
GPU_NAME = re.compile(r"\b(ninfer-serve|ninfer-perplexity|ninfer-(multi-gpu|tp)-probe|ninfer_\w*(bench(es)?|tests?)|nsys|ncu|ctest)\b", re.I)
KEYWORDS = {"do", "then", "else", "if", "while", "until", "!", "time"}
WRAPPERS = {"timeout", "nohup", "env", "exec", "command", "start", "start-process", "cmd", "call", "bash", "sh",
            "pwsh", "powershell", "python", "python3", "py"}
# The option that names the program, wherever it stands among the others.
PROGRAM_OPTION = re.compile(r"-(f|file|filepath)$", re.I)
VALUE_OPTIONS = {"-s", "-k", "-u", "-x", "-w", "-executionpolicy", "-ep", "-workingdirectory", "-argumentlist",
                 "-windowstyle", "-verb", "-redirectstandardoutput", "-redirectstandarderror", "-redirectstandardinput"}
# How a PowerShell script starts a program held in a variable. In a shell or batch script, $x or %1 at the start does.
GIVEN, ANY_VARIABLE = "the-program-it-was-given", "$"
STARTS_VARIABLE = re.compile(r"(?<![&>])&\s*(?=['\"]?\$(?!PSScriptRoot))|\b(?:Start-Process|saps|Invoke-Expression|iex)\b(?=[^\n;|]*\$)"
                             r"|\[[\w.]*Process\]::Start\b", re.I)
UNREADABLE = "a GPU program in a command this check cannot parse"


def walk(text):
    """Each character outside comments as (index, character, quoted). Ends with (None, "", True) in an open quote."""
    quote, i = None, 0
    while i < len(text):
        ch = text[i]
        if ch in "\\`" and text[i + 1:i + 2] in ("'", '"') and quote != "'":
            yield i, ch, True             # an escaped quote opens and closes nothing
            yield i + 1, text[i + 1], True
            i += 2
            continue
        if not quote and ch == "#" and (i == 0 or text[i - 1] in " \t\r\n;|&(){}"):
            end = text.find("\n", i)
            i = len(text) if end < 0 else end
            continue
        if quote:
            yield i, ch, True
            quote = None if ch == quote else quote
        else:
            quote = ch if ch in "'\"" else None
            yield i, ch, bool(quote)
        i += 1
    if quote:
        yield None, "", True


def block_end(text, start):
    """Just past the brace that closes the one before start, skipping quoted text; None if it never closes."""
    depth = 1
    for i, ch, quoted in walk(text[start:]):
        if not quoted and ch in "{}":
            depth += 1 if ch == "{" else -1
            if not depth:
                return start + i + 1
    return None


def without_locked_blocks(command):
    """The command with the body of every Invoke-WithGpuLock { ... } removed. One that never closes stays."""
    at = 0
    while match := LOCK_BLOCK.search(command, at):
        end = block_end(command, match.end())
        opens = any(i == match.end() - 1 and not quoted for i, _, quoted in walk(command))
        if end is None or not opens:
            at = match.end()
        elif ON_WAIT.search(match.group()):
            waiting = command[match.end():end - 1]
            command = f"{command[:match.start()]}\n{waiting}\nInvoke-WithGpuLock {command[end:]}"
            at = match.start() + len(waiting) + 1
        else:
            command = command[:match.start()] + "\n" + command[end:]
            at = match.start()
    return command


def inner_commands(segment):
    """What `pwsh -Command "..."`, `bash -c '...'` or `cmd /c "..."` runs, and any $(...) in double quotes."""
    match = re.match(r"[^'\"]*?\b(?:pwsh|powershell|bash|sh|cmd)(?:\.exe)?\s(?:[^'\"]*\s)?(?:-c|-lc|-command|/c)\s+(['\"])(.*)\1",
                     segment, re.I | re.S)
    found = [match.group(2)] if match else []
    for quoted in re.findall(r"\"[^\"]*\"", segment):
        found += re.findall(r"\$\(([^()]*)\)", quoted)
    return found


def segments(command):
    """The command's simple commands, and whether every quote in it closed."""
    # A here-document or here-string is text, not commands.
    command = re.sub(r"<<-?\s*(['\"]?)(\w+)\1([^\n]*)\n.*?\n\s*\2(?=\s|$)", r"\3", command, flags=re.S)
    command = re.sub(r"@(['\"])\r?\n.*?\n\1@", "''", command, flags=re.S)
    part, out, closed = "", [], True
    for i, ch, quoted in walk(command):
        if i is None:
            closed = False
        elif not quoted and ch in ";|&\n(){}":
            out.append(part)
            part = ""
        else:
            part += ch
    return [s.strip() for s in out + [part] if s.strip()], closed


def base_name(token):
    return re.sub(r"\.(exe|bat|cmd)$", "", re.split(r"[\\/]", token)[-1].lower())


def program_and_rest(segment):
    """The program a simple command runs, past assignments and wrappers, with its arguments."""
    if re.match(r"\$[\w:]+\s*=\s*['\"]", segment):
        return "", []                                     # PowerShell: $x = "a string"
    segment = re.sub(r"^\$[\w:]+\s*=\s*", "", segment)   # PowerShell: $x = <command>
    if first := re.match(r"(['\"])(.*?)\1", segment):
        if not re.search(r"[\\/]|\.exe$|^\$", first.group(2), re.I):
            return "", []                                 # a string, not a quoted program
    tokens = [t.strip("'\"") for t in re.findall(r"(?:[^\s'\"]|'[^']*'|\"[^\"]*\")+", segment)]
    wrapped = False
    while tokens:
        name = base_name(tokens[0])
        if name in WRAPPERS:
            wrapped = True
            for i, token in enumerate(tokens[:-1]):
                if PROGRAM_OPTION.match(token):
                    return base_name(tokens[i + 1]), tokens[i + 1:]
                if SCRIPT.search(token):
                    break                                 # what follows is the script's to use
                if token.lower().endswith(".exe") and GPU_PROGRAM.fullmatch(base_name(token)):
                    return base_name(token), tokens[i:]   # whatever the options before it mean
        elif wrapped and tokens[0].lower() in VALUE_OPTIONS:
            tokens = tokens[1:]
        elif not (name in KEYWORDS or re.match(r"\w+=", tokens[0])
                  or wrapped and re.fullmatch(r"-.*|/\w+|\d+[smh]?|", tokens[0])):
            return name, tokens
        tokens = tokens[1:]
    return "", []


def runs_gpu_tests(tokens):
    """Whether a ctest call can run a gpu test: not when it only lists, or is held to the cpu label."""
    if any(token == "-N" or token.startswith("--show-only") for token in tokens):
        return False
    rerun = "--rerun-failed" in tokens   # makes ctest ignore the label
    for token, value in zip(tokens, tokens[1:] + [""]):
        if token in ("-L", "--label-regex") and value in ("cpu", "^cpu$") and not rerun:
            return False      # several -L must all match, so one exact cpu is enough
        if token == "--test-dir" and base_name(value.rstrip("\\/")) == "build-host":
            return False
    return True


def names_gpu_program(arguments):
    """Whether a script is handed a GPU program to run, as opposed to a target to build or a test to pick."""
    for before, token in zip([""] + arguments, arguments):
        if not re.match(r"--?(targets?|goals|standalone|regex|exclude)$", before, re.I):
            for part in re.split(r"[=,;\s]+", token):
                if GPU_PROGRAM.fullmatch(base_name(part)) or base_name(part) == "ctest":
                    return True
    return False


def script_uses_gpu(path, cwd, arguments=()):
    if LAUNCHER.search(path):
        return True
    path = os.path.abspath(os.path.join(cwd, re.sub(r"^/([a-zA-Z])/", r"\1:/", path))).replace("\\", "/")
    for own in OWN_SCRIPTS:
        if path.lower().endswith("/" + own) and os.path.isfile(path[:-len(own)] + ".claude/hooks/gpu_lock_guard.py"):
            return False
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read(1 << 20)
    except OSError:
        return False
    code = SCRIPT_COMMENT.sub("", text)
    if path.lower().endswith(".py"):
        # The usage text counts for what it starts (the program may be an argument), but not for the lock.
        named = PYTHON_STARTS.search(text) or names_gpu_program(list(arguments))
        return bool(named and PYTHON_SPAWNS.search(code)) and not PYTHON_LOCKS.search(code)
    text = code
    starters, at = set(), 0
    if names_gpu_program(list(arguments)):
        if not re.search(r"Invoke-WithGpuLock\b|Enter-GpuLock\b", code, re.I):
            return True
        # It takes the lock: every start of a program held in a variable has to be under it.
        if not path.lower().endswith(".ps1"):
            starters.add(ANY_VARIABLE)
        else:
            starters.add(GIVEN)
            text = STARTS_VARIABLE.sub(f"\n{GIVEN} ", text)
    # A function that starts a GPU program is one itself: what matters is where it is called.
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
    variables = set()   # those holding the path of a GPU program
    parts, closed = segments(without_locked_blocks(command))
    for segment in parts:
        if TAKES_LOCK.search(segment):
            locked = True
        elif RELEASES_LOCK.search(segment):
            locked = False
        if setting := CARD_FOR_REST.search(segment):
            hidden = setting.group(1).strip("'\"") == "-1"
        one = CARD_FOR_ONE.search(segment)
        if locked or (one.group(1).strip("'\"") == "-1" if one else hidden):
            continue
        for inner in inner_commands(segment):
            if what := needs_lock(inner, cwd, scripts, starters):
                return what
        if path := re.fullmatch(r"\$?(\w+)\s*=\s*['\"]?([^'\"]+?)['\"]?", segment):
            if GPU_PROGRAM.fullmatch(base_name(path.group(2))) and re.search(r"[\\/.]", path.group(2)):
                variables.add(path.group(1).lower())
        name, tokens = program_and_rest(segment)
        if not name or HARMLESS_FLAG.search(segment) or "build-host" in tokens[0]:
            continue
        if name == "ctest" and runs_gpu_tests(tokens):
            return "ctest"
        if ANY_VARIABLE in starters and re.match(r"%[\w*~]|\$[\w@*{]", name):
            return name
        if GPU_PROGRAM.fullmatch(name) or name in starters or re.sub(r"^\$\{?|\}$", "", name) in variables and name[0] == "$":
            return name
        if scripts and SCRIPT.search(tokens[0]) and script_uses_gpu(tokens[0], cwd, tokens[1:]):
            return tokens[0]
    return UNREADABLE if scripts and not closed and not (locked or hidden) and GPU_NAME.search(command) else None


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

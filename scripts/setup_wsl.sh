#!/usr/bin/env bash
# Set up TDBF on a Windows machine, inside WSL2 (Ubuntu). Run from the tdbf checkout:
#
#   bash scripts/setup_wsl.sh
#
# Why WSL2 and not native Windows: the SWE-bench / SWT-bench harnesses import Unix-only
# modules (e.g. `resource`) and call `.venv/bin/python`; inside WSL everything runs as on
# Linux, unchanged. A bonus over the Mac: the SWE-bench images are linux/amd64, which an x86
# Windows PC runs natively (Apple Silicon emulates them).
#
# Before running it (once, on Windows):
#   1. PowerShell as admin:  wsl --install -d Ubuntu      (reboot, create the Ubuntu user)
#   2. Install Docker Desktop -> Settings -> Resources -> WSL integration -> enable Ubuntu.
#      Give it disk: images are 4-10 GB per repository family.
#   3. In Ubuntu, clone INSIDE the Linux filesystem (~/), not /mnt/c (10x slower, and
#      Docker bind mounts and file permissions misbehave there):
#        git clone https://github.com/Fernando12filho/tdbf.git ~/tdbf && cd ~/tdbf
#        git checkout eval/swt-lite
#        git clone https://github.com/Fernando12filho/tdbf-notes.git notes   # private
#        notes/link.sh
#   4. Create ~/tdbf/.env yourself with the API key (never commit it; it is git-ignored):
#        OPENROUTER_API_KEY=<your key>
#
# What this script does: system packages, a venv with tdbf installed, the SWT-bench harness
# at the commit the final evaluation used, then checks Docker, .env and the offline smokes.
# It never reads, prints or stores any key.
set -euo pipefail

SWT_COMMIT=eee38624e36a1b39976fffa2bddbc4c3c754d293   # the harness commit of the final eval
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
ok()   { printf '  \033[32mok\033[0m    %s\n' "$*"; }
warn() { printf '  \033[33mWARN\033[0m  %s\n' "$*"; }

echo "== 1. environment"
grep -qi microsoft /proc/version 2>/dev/null && ok "running inside WSL" || warn "not WSL (fine on Linux)"
case "$ROOT" in /mnt/*) warn "checkout is on the Windows drive ($ROOT): clone it under ~/ instead";; *) ok "checkout in the Linux filesystem: $ROOT";; esac

echo "== 2. system packages"
sudo apt-get update -qq
sudo apt-get install -y -qq git python3 python3-venv python3-pip build-essential >/dev/null
ok "$(python3 --version)"

echo "== 3. tdbf venv (.venv)"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -e ".[dev,webapp]"
ok "tdbf installed in $ROOT/.venv"

echo "== 4. SWT-bench harness (~/swt-bench @ ${SWT_COMMIT:0:7})"
if [ ! -d "$HOME/swt-bench/.git" ]; then
  git clone -q https://github.com/logic-star-ai/swt-bench.git "$HOME/swt-bench"
fi
git -C "$HOME/swt-bench" fetch -q origin
git -C "$HOME/swt-bench" checkout -q "$SWT_COMMIT"
[ -d "$HOME/swt-bench/.venv" ] || python3 -m venv "$HOME/swt-bench/.venv"
"$HOME/swt-bench/.venv/bin/pip" install -q --upgrade pip
"$HOME/swt-bench/.venv/bin/pip" install -q -e "$HOME/swt-bench"
ok "swt-bench at $(git -C "$HOME/swt-bench" rev-parse --short HEAD)"

echo "== 5. Docker"
if docker info >/dev/null 2>&1; then
  ok "docker reachable ($(docker version --format '{{.Server.Version}}' 2>/dev/null))"
  ok "free disk for images: $(df -h --output=avail / | tail -1 | tr -d ' ')"
else
  warn "docker not reachable: Docker Desktop -> Settings -> Resources -> WSL integration -> Ubuntu"
fi
[ -z "${DOCKER_HOST:-}" ] || warn "DOCKER_HOST is set ($DOCKER_HOST); unset it unless you need it"

echo "== 6. secrets"
if [ -f .env ]; then
  git check-ignore -q .env && ok ".env present and git-ignored" || warn ".env is NOT ignored: do not commit"
  grep -q '^OPENROUTER_API_KEY=.\+' .env && ok "OPENROUTER_API_KEY set" || warn "OPENROUTER_API_KEY missing in .env"
else
  warn "no .env: create it with OPENROUTER_API_KEY=<key> (needed for real runs, not for smokes)"
fi

echo "== 7. private notes and Claude Code memory"
if [ -d notes/.git ]; then
  [ -L CLAUDE.md ] && ok "notes linked (CLAUDE.md, docs, thesis, memory)" || warn "run notes/link.sh"
else
  warn "notes/ missing: git clone https://github.com/Fernando12filho/tdbf-notes.git notes && notes/link.sh"
fi

echo "== 8. offline smoke tests (no Docker, no API)"
fail=0
for s in scripts/00_smoke_test.py scripts/*_smoke.py; do
  [ "$(basename "$s")" = agent_openrouter_smoke.py ] && continue   # needs a live key
  if .venv/bin/python "$s" >/tmp/tdbf_smoke.log 2>&1; then ok "$(basename "$s")"
  else warn "$(basename "$s") FAILED (see: .venv/bin/python $s)"; fail=1; fi
done

echo
[ $fail -eq 0 ] && echo "Setup done. Activate with: source $ROOT/.venv/bin/activate" \
                || echo "Setup done, but some smokes failed: read their output before running experiments."

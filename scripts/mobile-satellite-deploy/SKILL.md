---
name: mobile-satellite-deploy
description: Deploy Hermes Agent ("mobile satellite") into Termux on a USB-connected Android phone via ADB + SSH. Use when the user wants to run hermes-agent on an Android device, install Termux packages, or build Python/Rust wheels (jiter, cryptography, pydantic-core) for aarch64-linux-android. Covers the non-obvious blockers (input text / RUN_COMMAND both fail) and the exact fixes (SSH-key auth, ANDROID_API_LEVEL, prebuilt psutil, dpkg conffile forcing).
category: devops
---

# Mobile Satellite Deploy — Hermes Agent in Termux via ADB + SSH

Deploy hermes-agent into Termux on a USB-connected Android phone, fully (or near-fully) autonomously from a Windows desktop. The hard part is NOT the install — it is getting a command to EXECUTE inside Termux's sandbox over ADB. This skill documents the working path and the dead ends.

## When to use
- "Deploy Hermes to my phone", "run hermes-agent in Termux", "mobile satellite".
- Need to `pip install` a package with Rust native deps (jiter, cryptography, orjson, pydantic-core) on Termux/aarch64.
- `adb shell input text` or Termux:API RUN_COMMAND isn't reaching the terminal.

## CRITICAL — the execution channels that DO and DON'T work

### DEAD END 1: `adb shell input text`
Keystrokes are ECHOED to Termux's display but the PTY shell never executes them (the input connection isn't wired on many devices/Android builds). Proven: typing `echo X > /sdcard/...` produces no file. Do NOT rely on it to run commands.

### DEAD END 2: Termux:API `RUN_COMMAND` broadcast
Removed in Termux:API v0.53.0. The `RunCommandService` / `com.termux.permission.RUN_COMMAND` intent filter no longer exists in the manifest (verify with `adb shell dumpsys package com.termux.api | grep -i RunCommand` — empty on modern builds). Do NOT use it.

### DEAD END 3: `adb push` / `run-as` into Termux home
Termux is not `debuggable`, so `run-as com.termux` is denied and you cannot write to `/data/data/com.termux/...` from the desktop. You CAN `adb push` into `/sdcard/Download/` (world/group readable).

### WORKING CHANNEL: SSH into Termux
1. Install openssh in Termux: `pkg install openssh -y`
2. Generate host keys: `ssh-keygen -A`
3. Start daemon: `sshd` (listens on localhost:8022)
4. Set a password (interactive in Termux): `passwd` -> e.g. `4444`
5. From desktop, forward + connect:
   `adb forward tcp:8022 tcp:8022`
   `ssh -p 8022 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o PreferredAuthentications=password -o PubkeyAuthentication=no localhost` (password prompt)
6. BETTER: push an SSH public key to `~/.ssh/authorized_keys` in Termux so scripts run passwordless (no GUI `ssh-askpass` popups). See "Windows SSH popup fix" below.

Once SSH works, you can run ANY command in Termux's sandbox with full output — bootstrap, pip installs, `hermes chat`, etc.

## Windows SSH popup fix (Git-for-Windows ssh-askpass)
If your loops/scripted `ssh` calls spawn a "Git for Windows" password GUI popup, OpenSSH refuses to read a password from `<<< "4444"` stdin and launches `ssh-askpass` instead.
- Clear env in the driving shell BEFORE calling ssh:
  `export SSH_ASKPASS=/dev/null; export DISPLAY=`  (bash/MSYS) or
  `$env:SSH_ASKPASS = $null; $env:DISPLAY = $null`  (PowerShell)
- PREFERRED: use SSH KEYS, not passwords. Generate `ssh_keys/id_ed25519` on the desktop, then append the pubkey into Termux `~/.ssh/authorized_keys` (one-time, via the password ssh or by having the user paste it). After that:
  `ssh -p 8022 -i ssh_keys/id_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null localhost "command"` — no popup, no password.
- `sshpass` is installable via `scoop install sshpass` if you must inject a password non-interactively, but keys are cleaner.

## Termux package install gotchas

### conffile prompt aborts `pkg install -y`
`pkg install python git -y` hits a dpkg conffile prompt (`bash.bashrc: Y/I/N/O/D/Z [default=N] ?`) and aborts with "end of file on stdin" because there is no TTY. Fix — force-confold so existing config is kept silently:
```
export DEBIAN_FRONTEND=noninteractive
dpkg --configure -a --force-confdef --force-confold
pkg install -y python git rust
```
(The `/usr/etc/dpkg.cfg.d/` dir may not exist on Termux; the inline `--force` flags are what matter.)

## Building hermes-agent on Termux (Rust native wheels)

hermes-agent pulls `openai` -> `pydantic-core`/`jiter`, plus `cryptography` — all compile Rust. On aarch64 Termux these FAIL out of the box unless you set the env below.

### Prerequisites (install via pkg, NOT pip)
- `pkg install -y python git rust`  (Termux's rust 1.9x ships `rust-std-aarch64-linux-android` — the correct Termux triple is `aarch64-linux-android`, NOT `aarch64-unknown-linux-android`)
- `pkg install -y python-psutil`  (prebuilt; pip CANNOT build psutil on Android — "platform android is not supported")
- Do NOT `pip install --upgrade pip` on Termux — it is forbidden and breaks the python-pip package.

### THE FIX that makes maturin build
maturin fails with: `Failed to determine Android API level. Please set the ANDROID_API_LEVEL environment variable.`
Set it before pip:
```
export CARGO_BUILD_TARGET=aarch64-linux-android
export MATURIN_TARGET=aarch64-linux-android
export ANDROID_API_LEVEL=29
pip install hermes-agent
```
(Android 10 = API 29; 24 also works. This makes jiter/cryptography/pydantic-core build wheels tagged `android_29_arm64_v8a`.)

### Run pip in the background
Rust compilation on a phone is SLOW (jiter + cryptography + pydantic-core can take 10-20 min). A foreground SSH call will time out and KILL the pip process. Always:
```
nohup pip install hermes-agent > ~/pip_install.log 2>&1 &
```
Then poll: `adb shell "ps -A | grep -iE 'pip|cargo|rustc'"` and `tail ~/pip_install.log`.

## Full autonomous workflow (summary)

1. Desktop: download `platform-tools` (https://dl.google.com/android/repository/platform-tools-latest-windows.zip) if `adb` missing; add to PATH or call `./platform-tools/adb.exe`.
2. `adb devices -l` -> authorize phone (revoke/restart server if `unauthorized`: `adb kill-server && adb start-server`).
3. Install Termux + Termux:API as a MATCHED pair (same signature) so APIs line up. GitHub debug builds: `termux-app_v0.118.3+github-debug_arm64-v8a.apk` + `termux-api-app_v0.53.0+github.debug.apk`. Do NOT downgrade an existing newer Termux.
4. `adb push <package>/ /sdcard/Download/hermes-mobile/` (config.yaml, .env with only cloud keys, MEMORY.md, USER.md, bootstrap.sh).
5. In Termux (user types or you SSH once password is set): `pkg install openssh -y && ssh-keygen -A && sshd`. Set password or paste your pubkey into `~/.ssh/authorized_keys`.
6. Desktop: `adb forward tcp:8022 tcp:8022`; SSH in with key.
7. Over SSH run the bootstrap (see bootstrap.sh): force-confold pkg install, prebuilt psutil, rust, then `pip install hermes-agent` with ANDROID_API_LEVEL set (background).
8. Verify: `hermes --version` and `ls ~/.hermes/`. Launch interactively in Termux with `hermes chat` (launched via nohup/SSH it exits "Goodbye" because stdin isn't a TTY — run it directly in the Termux terminal for interactive use).

## Verification checklist
- `adb devices` shows `device` (authorized)
- `adb shell pm list packages | grep termux` shows `com.termux` + `com.termux.api`
- `ssh -p 8022 -i key localhost "id -u"` returns the termux uid (e.g. 10392)
- `ssh ... "hermes --version"` prints `Hermes Agent vX`
- `~/.hermes/{config.yaml,.env,MEMORY.md,USER.md}` present

## Pitfalls
- `input text` and RUN_COMMAND are dead — go straight to SSH.
- dpkg conffile prompt silently aborts pkg installs without `–force-confold`.
- psutil MUST be the pkg prebuilt, never pip-built.
- ANDROID_API_LEVEL is mandatory or maturin aborts.
- Never upgrade pip on Termux.
- Foreground pip over SSH times out and kills the build — use nohup.
- `hermes chat` over nohup/SSH says "Goodbye" (not a TTY); run it in the real Termux terminal for interaction.

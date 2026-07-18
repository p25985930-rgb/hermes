#!/data/data/com.termux/files/usr/bin/sh
# Hermes Mobile Satellite bootstrap - POSIX sh
# Reads package from /sdcard/Download/hermes-mobile, installs hermes-agent in Termux.
# Incorporates the non-obvious Termux fixes:
#   - dpkg conffile prompt -> force-confold (no TTY)
#   - psutil MUST be the prebuilt pkg, never pip-built (Android unsupported)
#   - ANDROID_API_LEVEL + CARGO/MATURIN target so Rust wheels (jiter/cryptography/pydantic-core) build
#   - pip runs in background (phone CPU is slow; foreground SSH times out and kills it)
#   - never `pip install --upgrade pip` (forbidden on Termux)
set -e

SRC=/sdcard/Download/hermes-mobile
LOG=$HOME/hermes-bootstrap.log
exec > "$LOG" 2>&1

echo "[$(date)] bootstrap start (uid=$(id -u))"
echo "[$(date)] SRC=$SRC"
ls "$SRC" 2>&1 | head

# ---- 1. pkg update (noninteractive) ----
export DEBIAN_FRONTEND=noninteractive
echo "[$(date)] pkg update"
pkg update -y

# ---- 2. install toolchain + prebuilt psutil (force-confold avoids conffile prompt abort) ----
echo "[$(date)] dpkg --configure -a --force-confdef --force-confold"
dpkg --configure -a --force-confdef --force-confold || true
echo "[$(date)] pkg install python git rust python-psutil"
pkg install -y python git rust python-psutil || {
  echo "[$(date)] first pkg install attempt had issues, retrying with force-confold"
  dpkg --configure -a --force-confdef --force-confold
  pkg install -y python git rust python-psutil
}

# ---- 3. copy mobile profile into ~/.hermes ----
echo "[$(date)] prepare ~/.hermes"
mkdir -p "$HOME/.hermes"
cp -r "$SRC/." "$HOME/.hermes/" 2>&1 || true
ls -la "$HOME/.hermes" 2>&1 | head

# ---- 4. install hermes-agent (Rust wheels need the env below) ----
export CARGO_BUILD_TARGET=aarch64-linux-android
export MATURIN_TARGET=aarch64-linux-android
export ANDROID_API_LEVEL=29
echo "[$(date)] starting pip install hermes-agent in background (slow on phone CPU)"
nohup pip install hermes-agent > "$HOME/pip_install.log" 2>&1 &
PIP_PID=$!
echo "[$(date)] pip PID=$PIP_PID — polling until done"

# poll up to ~30 min
for i in $(seq 1 180); do
  if ! kill -0 "$PIP_PID" 2>/dev/null; then
    echo "[$(date)] pip process exited"
    break
  fi
  sleep 10
done

echo "[$(date)] pip log tail:"
tail -20 "$HOME/pip_install.log" 2>&1

# ---- 5. verify ----
echo "[$(date)] hermes check:"
if command -v hermes >/dev/null 2>&1; then
  hermes --version 2>&1 | head -3
  echo "Setup Complete. Run: hermes chat"
else
  echo "[$(date)] ERROR: hermes binary not found. Check $HOME/pip_install.log"
  exit 1
fi

#1 +60+a
#th2-wbpa-find-envs-20261217-a02
date -u
uptime
echo "HOME=$HOME USER=$(id -un)"
find / -xdev -maxdepth 7 -type d -name a2_env 2>/dev/null | head -5
find / -maxdepth 4 -type d \( -name 'conda*' -o -name 'miniconda*' -o -name 'micromamba*' -o -name uvenvs \) 2>/dev/null | grep -v -E '^/proc|^/sys' | head -10
ls -la /mnt/local/bin 2>&1 | head -10
df -h /mnt/local / 2>&1 | tail -3

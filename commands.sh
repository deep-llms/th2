#1 +60+a
#th2-wbpa-find-envs-20261217-a01
date -u
ls -la /mnt/local/ 2>&1 | head -30
ls -d /mnt/local/conda*/envs/* /mnt/local/uvenvs/* /mnt/local/*/envs/* 2>&1 | head -20
find /mnt/local /opt /root -maxdepth 6 -type d \( -name a2_env -o -name eval \) 2>/dev/null | head -10
find /mnt/local /opt /root -maxdepth 7 -path '*a2_env*' -name 'python3*' 2>/dev/null | head -10
command -v python3 python3.11 conda 2>&1

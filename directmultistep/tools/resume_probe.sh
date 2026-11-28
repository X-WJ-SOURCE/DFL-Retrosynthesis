#!/bin/bash
set -u
R=/mnt/d/LatentState-assets/directmultistep-reproduction
mkdir -p "$R/preflight/logs" "$R/preflight/cache" "$R/preflight/tmp"
exec > >(tee "$R/preflight/logs/resume_probe.log") 2>&1
date -Is
command -v uv || true
command -v curl || true
cat /etc/os-release
printf '\nHOME directories\n'
ls -la /home/USER /opt
printf '\nD asset environment candidates\n'
ls -la "$R" /mnt/d/LatentState-assets/runtimes
printf '\nExisting installations and download processes\n'
ps -eo pid,args
printf '\nStorage\n'
df -h /mnt/d

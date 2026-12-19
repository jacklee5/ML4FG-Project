#!/bin/bash
# GCE startup script for the cpgpt-gpu VM (installed as metadata by `cloud/cpgpt.sh launch`).
# Runs as root at every boot: if the CpGPT job is pending (RUN_PENDING, no DONE), relaunch the
# driver as the owning user, detached (resumes after the last finished step).
for d in /home/*/cpgpt; do
  [ -f "$d/RUN_PENDING" ] && [ -f "$d/driver.sh" ] && [ ! -f "$d/DONE" ] || continue
  u=$(stat -c %U "$d")
  sudo -u "$u" setsid nohup bash "$d/driver.sh" > /dev/null 2>&1 < /dev/null &
done

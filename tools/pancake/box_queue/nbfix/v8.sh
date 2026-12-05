#!/bin/sh
cat /etc/security/limits.d/99-pancake-memlock.conf 2>&1 | head -8
ls -l --time-style=+%F /etc/security/limits.d/99-pancake-memlock.conf | cut -c1-100
grep -rn -i memlock /etc/systemd/system.conf /etc/systemd/user.conf /etc/systemd/system 2>/dev/null | head -5 | cut -c1-160
who | head -3

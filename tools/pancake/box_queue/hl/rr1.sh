#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/rocm10
echo "##### check BEFORE"; sh rocm10_check.sh 2>&1 | tail -n 20 | cut -c1-170
echo "##### envs_archive dry-run"; sh envs_archive.sh 2>&1 | tail -n 14 | cut -c1-170
echo "##### outside \$D mentions of core-10.0 (read-only)"; grep -rl 'core-10.0' $HOME/.bashrc $HOME/.profile $HOME/.config/systemd /etc/profile.d /etc/systemd/system /etc/cron.d /etc/environment 2>/dev/null | head -10
crontab -l 2>/dev/null | grep -c 'core-10.0'
echo "##### remove DRY-RUN"; sh rocm10_remove.sh 2>&1 | tail -n 30 | cut -c1-190

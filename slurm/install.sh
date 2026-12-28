#!/bin/bash
# Sets up Slurm on this one machine, for jobx: Ubuntu 24.04 or later, Debian 12 or later, also in WSL.
#
#   sudo bash install.sh                          offer about 3/4 of the memory and most of the cores to jobs
#   sudo bash install.sh --memory 12G --threads 20
#
# It installs the packages slurm-wlm and munge, writes /etc/slurm/{slurm,cgroup,gres}.conf, starts the services and
# runs a test job. It stops if there already are Slurm settings. Slurm's worker listens on --port plus 1 (6818) on all networks. It only
# takes orders signed with this machine's munge key; still, close that port in your firewall if others can reach it.
# To undo: sudo apt-get remove --purge slurm-wlm slurmctld slurmd, and sudo rm -r /etc/slurm /var/lib/slurm /var/log/slurm.
# Also remove munge, if nothing else uses it.
set -euo pipefail

memory="" threads="" port=6817
say() { echo "[slurm] $*"; }
fail() { echo "[slurm] $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --memory) memory="${2:-}"; shift 2 || fail "--memory needs a size, such as 12G" ;;
    --threads) threads="${2:-}"; shift 2 || fail "--threads needs a number" ;;
    --port) port="${2:-}"; shift 2 || fail "--port needs a number" ;; # uses this one and the next; for a second Slurm, such as in another WSL distribution
    -h|--help) sed -n '2,12s/^# \{0,1\}//p' "$0"; exit 0 ;;
    *) fail "I don't know the option $1; see --help" ;;
  esac
done

[ "$(id -u)" = 0 ] || fail "run this with sudo"
command -v apt-get >/dev/null || fail "this script is for Ubuntu and Debian; on other systems, set up a one-machine Slurm by hand"
for f in slurm.conf cgroup.conf gres.conf; do
  [ ! -e "/etc/slurm/$f" ] || fail "/etc/slurm/$f exists already, so somebody set up Slurm here; I changed nothing"
done
if [ ! -d /run/systemd/system ]; then
  grep -qi microsoft /proc/version && fail "switch on systemd in WSL first: put these two lines in /etc/wsl.conf, then run  wsl --shutdown  in Windows and try again:
[boot]
systemd=true"
  fail "this needs systemd"
fi
[[ "$port" =~ ^[0-9]+$ ]] || fail "--port: use a number"
if [ -n "$memory" ]; then
  [[ "${memory^^}" =~ ^([0-9]+)([MG])B?$ ]] || fail "--memory: use for example 12G"
  memory=$(( BASH_REMATCH[1] * $([ "${BASH_REMATCH[2]}" = G ] && echo 1024 || echo 1) ))
fi

say "installing the packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
version=$(apt-cache policy slurm-wlm | sed -n 's/ *Candidate: //p')
dpkg --compare-versions "${version:-0}" ge 22.05 || fail "this system has Slurm ${version:-none}; version 22.05 or later is needed (Ubuntu 24.04, Debian 12) because older ones can't enforce limits here"
apt-get install -y -qq slurm-wlm munge >/dev/null

# What this machine has
host=$(hostname -s)
name=$(echo "$host" | tr '[:upper:]' '[:lower:]' | tr -cd 'a-z0-9-')
name=${name:-machine}
address=$(getent ahostsv4 "$host" | awk '{print $1; exit}')
[ -n "$address" ] || fail "this machine's name, $host, leads to no address; add this line to /etc/hosts: 127.0.1.1 $host"
found=$(slurmd -C | head -1)
number() { echo "$found" | sed -n "s/.*\b$1=\([0-9]*\).*/\1/p"; }
sockets=$(number SocketsPerBoard) cores=$(number CoresPerSocket) per_core=$(number ThreadsPerCore) real=$(number RealMemory)
[ -n "$sockets$cores$per_core$real" ] || fail "slurmd -C did not say what this machine has: $found"
all_cores=$(( sockets * cores ))

# What jobs may use. Slurm keeps whole cores back, not threads.
if [ -n "$threads" ]; then
  [[ "$threads" =~ ^[0-9]+$ ]] && [ "$threads" -ge 1 ] && [ "$threads" -le $(( all_cores * per_core )) ] || fail "--threads: this machine has $(( all_cores * per_core ))"
  keep=$(( all_cores - (threads + per_core - 1) / per_core ))
else
  keep=$(( all_cores >= 4 ? (all_cores + 5) / 6 : 0 ))
fi
memory=${memory:-$(( real * 3 / 4 ))}
override=""
if [ "$memory" -gt "$real" ]; then
  grep -qi microsoft /proc/version || fail "--memory: this machine has $real MB"
  # Jobs of the Windows jobx run outside WSL, so they can have more than WSL itself has.
  say "note: $memory MB is more than WSL has ($real MB). That is fine for jobs that jobx starts in Windows, but not for jobs inside WSL"
  override="SlurmdParameters=config_overrides"
fi

gpus=0 device=""
if [ -e /dev/dxg ] && PATH=$PATH:/usr/lib/wsl/lib nvidia-smi -L >/dev/null 2>&1; then
  gpus=1 device=/dev/dxg # WSL shows all graphics cards as this one device
elif [ -e /dev/nvidia0 ]; then
  gpus=$(find /dev -maxdepth 1 -name 'nvidia[0-9]*' | wc -l)
  device=/dev/nvidia0
  [ "$gpus" = 1 ] || device="/dev/nvidia[0-$(( gpus - 1 ))]"
fi

say "offering $(( (all_cores - keep) * per_core )) threads, $memory MB and $gpus graphics cards to jobs"
install -d -m 755 /etc/slurm
install -d -o slurm -g slurm -m 755 /var/lib/slurm /var/lib/slurm/slurmctld /var/log/slurm
install -d -m 755 /var/lib/slurm/slurmd
cat > /etc/slurm/slurm.conf <<CONF
# One machine that is both controller and worker. Written by jobx's slurm/install.sh.
ClusterName=$name
SlurmctldHost=$host($address)
SlurmctldPort=$port
SlurmdPort=$(( port + 1 ))
# The controller listens on that address only. The worker can't do the same (NoInAddrAny): srun would lose its output on 127.0.1.1
CommunicationParameters=NoCtldInAddrAny
AuthType=auth/munge
SlurmUser=slurm
StateSaveLocation=/var/lib/slurm/slurmctld
SlurmdSpoolDir=/var/lib/slurm/slurmd
SlurmctldPidFile=/run/slurmctld.pid
SlurmdPidFile=/run/slurmd.pid
SlurmctldLogFile=/var/log/slurm/slurmctld.log
SlurmdLogFile=/var/log/slurm/slurmd.log
ReturnToService=2
MailProg=/bin/true
$override
# Limits are enforced by the Linux kernel (cgroups)
ProctrackType=proctrack/cgroup
TaskPlugin=task/cgroup,task/affinity
JobAcctGatherType=jobacct_gather/cgroup
JobAcctGatherFrequency=5
SchedulerType=sched/backfill
# Every 2 seconds, start any waiting job that fits now. Without bf_min_prio_reserve, the first waiting job would
# reserve the whole (only) machine and block small jobs that fit beside the running ones.
SchedulerParameters=bf_interval=2,bf_min_prio_reserve=4294967293
# Refuse jobs that ask for more than there is, instead of queueing them forever
EnforcePartLimits=ALL
# Share the machine by cores and memory
SelectType=select/cons_tres
SelectTypeParameters=CR_Core_Memory
DefMemPerCPU=512
$([ "$gpus" = 0 ] || echo GresTypes=gpu)
NodeName=$name NodeHostname=$host NodeAddr=$address Sockets=$sockets CoresPerSocket=$cores ThreadsPerCore=$per_core CoreSpecCount=$keep RealMemory=$memory$([ "$gpus" = 0 ] || echo " Gres=gpu:$gpus") State=UNKNOWN
PartitionName=main Nodes=$name Default=YES DefaultTime=02:00:00 MaxTime=1-00:00:00 State=UP
CONF
cat > /etc/slurm/cgroup.conf <<CONF
CgroupPlugin=cgroup/v2
ConstrainCores=yes
ConstrainRAMSpace=yes
ConstrainSwapSpace=yes
AllowedSwapSpace=0
CONF
if [ "$gpus" = 0 ]; then rm -f /etc/slurm/gres.conf; else echo "NodeName=$name Name=gpu File=$device" > /etc/slurm/gres.conf; fi

say "starting the services"
systemctl enable -q munge slurmctld slurmd
systemctl restart munge
systemctl restart slurmctld slurmd || true
end=$(( SECONDS + 40 ))
until timeout 5 sinfo -h -o %T 2>/dev/null | grep -q idle || [ $SECONDS -ge $end ]; do sleep 1; done
if ! out=$(timeout -k 3 30 srun --mem=100M --time=1 echo works 2>&1) || [ "$out" != works ]; then
  tail -n 5 /var/log/slurm/slurmctld.log /var/log/slurm/slurmd.log >&2 || true
  fail "the test job did not run: $out
Look at: systemctl status slurmctld slurmd, scontrol show node, and the logs in /var/log/slurm. The settings are in /etc/slurm/slurm.conf"
fi
say "note: if others can reach this machine, close port $(( port + 1 ))$([[ "$address" == 127.* ]] || echo " and $port") in your firewall; see the top of this script"
say "Slurm works. Next: jobx setup"

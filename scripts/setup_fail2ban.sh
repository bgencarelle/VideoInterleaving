#!/bin/bash
# The botswarm jails for Fail2Ban: block addresses that scan this site.
#   botswarm-bots      1 request by a known scanning tool          1 day
#   botswarm-scanners  2 requests for /wp-login.php, /.env … in 10 min   1 week
# They read nginx's log and block the web ports only, so a wrong ban cannot cut
# off SSH. Files that are there already are left as they are.
#
#   sudo ./scripts/setup_fail2ban.sh [--ignore-ip ADDRESS]... [--dry-run]
#
# setup_nginx.sh runs this too (--no-fail2ban skips it).
# Unban:  sudo fail2ban-client set botswarm-bots unbanip <IP>
set -euo pipefail

F2B="${FAIL2BAN_DIR:-/etc/fail2ban}"
LOG="${NGINX_LOG:-/var/log/nginx/access.log}"
DRY_RUN=false
IGNORE=()

valid_address() { [[ "$1" =~ ^[0-9a-fA-F.:]+(/[0-9]+)?$ ]] && [[ "$1" == *[.:]* ]]; }

while [ "$#" -gt 0 ]; do
    case "$1" in
        --dry-run) DRY_RUN=true; shift ;;
        --ignore-ip) [ "$#" -ge 2 ] || { echo "❌ --ignore-ip requires an address" >&2; exit 2; }
                     IGNORE+=("$2"); shift 2 ;;
        --ignore-ip=*) IGNORE+=("${1#*=}"); shift ;;
        *) echo "❌ Unknown option: $1" >&2; exit 2 ;;
    esac
done
for address in ${IGNORE[@]+"${IGNORE[@]}"}; do
    valid_address "$address" || { echo "❌ Not an IP address: $address" >&2; exit 2; }
done

if [ "$DRY_RUN" = false ] && [ "$(id -u)" -ne 0 ]; then
    echo "❌ Run this with sudo" >&2
    exit 1
fi
PATH="$PATH:/usr/sbin:/sbin"

for file in filter.d/botswarm-bots.conf filter.d/botswarm-scanners.conf jail.d/botswarm.local; do
    if [ -e "$F2B/$file" ]; then
        echo "✅ botswarm is set up here already ($F2B/$file) – left as it is"
        exit 0
    fi
done
if [ "$DRY_RUN" = true ]; then
    echo "ℹ️  [DRY-RUN] Would install Fail2Ban if missing, and its botswarm jails in $F2B"
    exit 0
fi

if ! command -v fail2ban-client >/dev/null 2>&1; then
    if ! command -v apt-get >/dev/null 2>&1; then
        echo "⚠️  Fail2Ban is not installed and there is no apt-get – skipped"
        exit 0
    fi
    # python3-systemd: the sshd jail reads the journal where there is no auth.log
    DEBIAN_FRONTEND=noninteractive apt-get install -y -q fail2ban python3-systemd
fi
if [ ! -f "$LOG" ]; then
    echo "⚠️  No $LOG yet – run this again once nginx is running"
    exit 0
fi

if [ "${#IGNORE[@]}" -eq 0 ] && [ -t 0 ]; then
    while read -r -p "Your own IP address, never to be banned (Enter for none): " answer && [ -n "$answer" ]; do
        if valid_address "$answer"; then
            IGNORE=("$answer")
            break
        fi
        echo "⚠️  Not an IP address: $answer"
    done
fi

# A ban needs the program behind it.
if command -v iptables >/dev/null 2>&1; then ACTION=iptables-multiport
elif command -v nft >/dev/null 2>&1; then ACTION=nftables-multiport
else echo "⚠️  Neither iptables nor nft is installed – Fail2Ban could not block anyone; skipped"; exit 0
fi

cat > "$F2B/filter.d/botswarm-bots.conf" <<'EOT'
# Scanners and scripts, by the name they give themselves.
[Definition]
failregex = ^<HOST> - \S+ \[\] "[^"]*" \d{3} \d+ "[^"]*" "[^"]*(?i:CensysInspect|masscan|zgrab|sqlmap|nikto|nmap|gobuster|dirbuster|ffuf|nuclei|python-requests|go-http-client|libwww-perl|aiohttp|httpx)[^"]*"$
ignoreregex =
datepattern = %%d/%%b/%%Y:%%H:%%M:%%S %%z
EOT
cat > "$F2B/filter.d/botswarm-scanners.conf" <<'EOT'
# Requests for what this site never had.
[Definition]
failregex = ^<HOST> - \S+ \[\] "(?:GET|POST|HEAD|PROPFIND|OPTIONS) /(?:(?:\.env|\.git|wp-admin|wp-login\.php|xmlrpc\.php|phpmyadmin|pma|admin|cgi-bin|boaform|actuator|vendor/phpunit|autodiscover)|\S*\.\./\S*)\b[^"]*" (?:400|401|403|404|405|444) \d+
ignoreregex =
datepattern = %%d/%%b/%%Y:%%H:%%M:%%S %%z
EOT
jail() {   # name, requests, seconds banned
    cat <<EOT
[$1]
enabled   = true
filter    = $1
logpath   = $LOG
backend   = auto
maxretry  = $2
findtime  = 600
bantime   = $3
port      = 80,443
protocol  = tcp
banaction = $ACTION
ignoreip  = 127.0.0.1/8 ::1 100.64.0.0/10${IGNORE[*]+ ${IGNORE[*]}}

EOT
}
{
    echo "# Written by VideoInterleaving's scripts/setup_fail2ban.sh. Every setting is in"
    echo "# its own jail: under [DEFAULT] it would change the SSH jail too."
    echo "# (100.64.0.0/10: Tailscale)"
    jail botswarm-bots 1 86400
    jail botswarm-scanners 2 604800
} > "$F2B/jail.d/botswarm.local"

if ! fail2ban-client -t >/dev/null; then
    rm -f "$F2B/filter.d/botswarm-bots.conf" "$F2B/filter.d/botswarm-scanners.conf" "$F2B/jail.d/botswarm.local"
    echo "❌ Fail2Ban did not accept the botswarm jails – taken away again" >&2
    exit 1
fi
if fail2ban-client reload >/dev/null 2>&1 || systemctl restart fail2ban; then
    echo "✅ Fail2Ban: botswarm jails are on (web ports only)"
else
    echo "⚠️  Fail2Ban did not reload – see: journalctl -u fail2ban" >&2
fi

# Debian's Fail2Ban blocks with nft, which is not always installed.
if ! command -v nft >/dev/null 2>&1 &&
        fail2ban-client get sshd actions 2>/dev/null | grep -q nftables; then
    echo "⚠️  The SSH jail cannot block anyone: it uses nft, which is not installed."
    echo "   Put  banaction = $ACTION  under [sshd] in $F2B/jail.d/sshd.local, or: sudo apt install nftables"
fi

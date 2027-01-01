#!/bin/bash
# Firewall helpers shared by setup_app.sh and setup_nginx.sh (sourced, not run).
# The caller provides log_* and DRY_RUN, and may set SSH_PORT (--ssh-port).

valid_port() {
    [[ "$1" =~ ^[1-9][0-9]{0,4}$ ]] && [ "$1" -le 65535 ]
}

as_root() {
    if [ "$(id -u)" -eq 0 ]; then "$@"; else sudo "$@"; fi
}

# The port(s) sshd is configured for, one line, e.g. "22" or "22 2222".
# Empty when there is no SSH server.
detect_ssh_ports() {
    local sshd
    sshd=$(command -v sshd || true)
    [ -n "$sshd" ] || { [ -x /usr/sbin/sshd ] && sshd=/usr/sbin/sshd; } || return 0
    # A dry run must not ask for a password.
    if [ "$DRY_RUN" = true ] && [ "$(id -u)" -ne 0 ]; then
        "$sshd" -T 2>/dev/null
    else
        as_root "$sshd" -T 2>/dev/null
    fi | awk '$1 == "port" && !seen[$2]++ { printf "%s%s", sep, $2; sep = " " }' || true
}

# Ask which SSH port the firewall must leave open, and open it. This only adds
# a firewall rule: the port sshd itself listens on is set in sshd_config.
configure_ssh_firewall() {
    local detected answer port ports
    detected=$(detect_ssh_ports)
    ports=${SSH_PORT:-}
    if [ -z "$ports" ] && [ "$DRY_RUN" != true ] && [ -t 0 ]; then
        while true; do
            if [ -n "$detected" ]; then
                read -r -p "SSH port to keep open in the firewall ('none' to skip) [$detected]: " answer || answer=""
            else
                read -r -p "SSH port to keep open in the firewall (Enter for none): " answer || answer=""
            fi
            ports=${answer:-${detected:-none}}
            [ "$ports" = none ] && break
            for port in $ports; do
                valid_port "$port" || { log_warning "Not a port number: $port"; continue 2; }
            done
            break
        done
    fi
    # Nobody to ask: what sshd uses now.
    ports=${ports:-${detected:-none}}
    if [ "$ports" = none ]; then
        log_warning "No firewall rule added for SSH. Add one before enabling ufw on a remote machine."
        return 0
    fi
    for port in $ports; do
        if [ "$DRY_RUN" = true ]; then
            log_info "[DRY-RUN] Would run: ufw allow $port/tcp  # SSH"
        elif as_root ufw allow "$port/tcp" >/dev/null; then
            log_success "SSH port $port is allowed in the firewall"
        else
            log_error "Could not allow SSH port $port. Do not enable ufw until this is fixed."
        fi
        if [ -n "$detected" ] && [[ " $detected " != *" $port "* ]]; then
            log_warning "sshd is set to port $detected, not $port. Change sshd_config too, and keep port $detected open until the new one works."
        fi
    done
}

# Name the rules older versions of the setup added; removing them is left to
# the operator.
report_old_firewall_rules() {
    local port status
    if [ "$DRY_RUN" = true ] && [ "$(id -u)" -ne 0 ]; then
        return 0
    fi
    status=$(as_root ufw show added 2>/dev/null || true)
    for port in "$@"; do
        if grep -qE "^ufw allow $port(/tcp)?$" <<< "$status"; then
            log_warning "Port $port is open and need not be. To close it: sudo ufw delete allow $port/tcp"
        fi
    done
}

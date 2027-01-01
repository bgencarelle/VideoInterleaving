"""What a visitor from outside can reach, and the firewall questions."""
import http.client
import json
import os
import pty
import re
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import web_service

ROOT = Path(__file__).resolve().parents[1]
NGINX = shutil.which("nginx", path=os.environ.get("PATH", "") + ":/usr/sbin")


def rendered_site():
    script = (ROOT / "scripts/setup_nginx.sh").read_text()
    pages = script.find("SCOPE_PAGES=(")       # the one-page-per-mode sites
    pages = "" if pages < 0 else script[pages:script.index("check_port_available()")]
    start = script.index("render_nginx_config() {")
    site = script[start:script.index("\nEOF\n}\n", start) + 7]
    return subprocess.run(
        ["bash", "-c", "APP_PORTS=(); SSL_ENABLED=false; PROJECT_DIR=/nowhere\n"
         "SERVER_NAME_DIRECTIVE=example.test\n" + pages + site + "render_nginx_config"],
        check=True, capture_output=True, text=True).stdout


class MonitorTests(unittest.TestCase):
    def setUp(self):
        server = web_service.ThreadedTCPServer(("127.0.0.1", 0),
                                               web_service.MonitorHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.port = server.server_address[1]

    def ask(self, method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        self.addCleanup(c.close)
        c.request(method, path, body, {k.replace("_", "-"): v for k, v in headers.items()})
        reply = c.getresponse()
        return reply.status, reply.read()

    def test_log_is_gone(self):
        self.assertEqual(self.ask("GET", "/log")[0], 404)

    def test_hostname_stays_on_this_machine(self):
        self.assertIn("hostname", json.loads(self.ask("GET", "/data")[1]))
        status, body = self.ask("GET", "/data", X_Real_IP="203.0.113.5")
        self.assertEqual(status, 200)
        self.assertNotIn("hostname", json.loads(body))

    def test_visitors_cannot_change_the_sound_device(self):
        with patch("scope_display.request_device") as change:
            self.assertEqual(self.ask("POST", "/scope/device", "{}",
                                      X_Real_IP="203.0.113.5")[0], 404)
            change.assert_not_called()
            self.assertEqual(self.ask("POST", "/scope/device", "{}")[0], 200)
            change.assert_called_once()


@unittest.skipUnless(NGINX, "nginx is not installed")
class NginxTests(unittest.TestCase):
    def test_private_paths_are_refused_and_pages_still_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            # A stand-in for every backend answers with the path it was given.
            site = re.sub(r"listen .*;", "", rendered_site())
            site = re.sub(r"http://127\.0\.0\.1:\d+", f"http://unix:{tmp}/app:", site)
            site = site.replace("server {", f"server {{ listen unix:{tmp}/web;", 1)
            conf = Path(tmp, "nginx.conf")
            conf.write_text(
                f"pid {tmp}/pid; error_log {tmp}/err; daemon off; master_process off;\n"
                "events {}\nhttp { access_log off;\n" +
                "".join(f"{k}_temp_path {tmp}/{k};\n" for k in
                        ("client_body", "proxy", "fastcgi", "uwsgi", "scgi")) +
                f"server {{ listen unix:{tmp}/app; return 200 $request_uri; }}\n{site}}}\n")
            check = subprocess.run([NGINX, "-t", "-e", f"{tmp}/err", "-c", str(conf)],
                                   capture_output=True, text=True)
            self.assertEqual(check.returncode, 0, check.stderr)
            server = subprocess.Popen([NGINX, "-e", f"{tmp}/err", "-c", str(conf)])
            try:
                def get(path):
                    return subprocess.run(
                        ["curl", "-s", "--path-as-is", "--retry", "5", "--retry-all-errors",
                         "--retry-delay", "1", "-w", " %{http_code}", "--unix-socket",
                         f"{tmp}/web", "http://x" + path],
                        capture_output=True, text=True).stdout.split()
                get("/")
                mix = "location /scope/mix/" in site
                for path in ("/monitor/log", "/monitor_ascii/log", "/scope/log",
                             "/scope2/log", "/scope/mix/log", "/scope//log",
                             "/scope/%6cog", "/scope/x/../log", "/scope/log?x=1",
                             "/scope/scope/device", "/scope/mix/scope/device"):
                    with self.subTest(path=path):
                        self.assertEqual(get(path)[-1], "404")
                for path, backend in (("/", "/"), ("/monitor/", "/"),
                                      ("/monitor/data", "/data"),
                                      ("/monitor_ascii/", "/"), ("/scope/", "/scope"),
                                      ("/scope/data", "/data"),
                                      ("/scope/mix/data",
                                       "/data" if mix else "/mix/data"),
                                      ("/ascii/", "/ascii"),
                                      ("/video_feed", "/video_feed"),
                                      ("/static/stream.css", "/static/stream.css"),
                                      ("/robots.txt", "/static/robots.txt")):
                    with self.subTest(path=path):
                        self.assertEqual(get(path), [backend, "200"])
            finally:
                server.terminate()
                server.wait(10)


class SshPortTests(unittest.TestCase):
    """firewall.sh with stand-ins for ufw and sshd."""

    def run_it(self, answer=None, sshd="22", given="", dry="false"):
        script = f"""set -euo pipefail
for n in info success warning error; do eval "log_$n() {{ echo \\"$n: \\$*\\"; }}"; done
source '{ROOT}/scripts/firewall.sh'
DRY_RUN={dry}; SSH_PORT='{given}'
as_root() {{ "$@"; }}
ufw() {{ echo "ufw $*" >&2; }}
detect_ssh_ports() {{ echo '{sshd}'; }}
configure_ssh_firewall"""
        if answer is None:
            p = subprocess.run(["bash", "-c", script], stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, timeout=10)
        else:
            master, slave = pty.openpty()
            try:
                os.write(master, answer.encode())
                p = subprocess.run(["bash", "-c", script], stdin=slave,
                                   capture_output=True, text=True, timeout=10)
            finally:
                os.close(master)
                os.close(slave)
        self.assertEqual(p.returncode, 0, p.stderr)
        return re.findall(r"ufw allow (.*)", p.stderr), p.stdout

    def test_answers(self):
        for answer, sshd, opened in (("\n", "2222", ["2222/tcp"]),
                                     ("2200\n", "22", ["2200/tcp"]),
                                     ("abc\n70000\n2200\n", "22", ["2200/tcp"]),
                                     ("none\n", "22", []), ("\n", "", []),
                                     ("\n", "22 2222", ["22/tcp", "2222/tcp"]),
                                     (None, "2222", ["2222/tcp"])):
            with self.subTest(answer=answer, sshd=sshd):
                self.assertEqual(self.run_it(answer, sshd)[0], opened)

    def test_option_is_not_asked_again_and_mismatch_warns(self):
        opened, said = self.run_it(given="2200")
        self.assertEqual(opened, ["2200/tcp"])
        self.assertIn("sshd is set to port 22, not 2200", said)

    def test_dry_run_changes_nothing(self):
        self.assertEqual(self.run_it(dry="true")[0], [])


if __name__ == "__main__":
    unittest.main()

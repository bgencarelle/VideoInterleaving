"""setup_fail2ban.sh in a temporary folder, with stand-ins for root and the server."""
import os
import pty
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/setup_fail2ban.sh"
REGEX = shutil.which("fail2ban-regex")
LINE = '{ip} - - [01/Jan/2027:10:00:00 +0100] "GET {path} HTTP/1.1" {code} 330 "-" "{agent}"\n'


class Fail2BanSetupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for name in ("bin", "f2b/filter.d", "f2b/jail.d"):
            (self.dir / name).mkdir(parents=True)
        self.log = self.dir / "access.log"
        self.log.write_text("")
        self.stub("id", "echo 0")
        self.stub("iptables", "true")
        self.stub("fail2ban-client", "true")
        self.jail = self.dir / "f2b/jail.d/botswarm.local"

    def stub(self, name, body):
        path = self.dir / "bin" / name
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)

    def run_it(self, *args, answer=None, login=None):
        env = dict(os.environ, FAIL2BAN_DIR=str(self.dir / "f2b"), NGINX_LOG=str(self.log),
                   PATH=f"{self.dir}/bin:{os.environ['PATH']}")
        env.pop("SSH_CONNECTION", None)
        command = [str(SCRIPT), *args]
        if login:
            # as with sudo: only the program above has the variable
            command = ["env", f"SSH_CONNECTION={login} 50000 192.0.2.1 22", "bash", "-c",
                       'env -u SSH_CONNECTION "$@"; exit $?', "-", *command]
        if answer is None:
            return subprocess.run(command, env=env, capture_output=True, text=True,
                                  stdin=subprocess.DEVNULL, timeout=20)
        master, slave = pty.openpty()
        try:
            os.write(master, answer.encode())
            return subprocess.run(command, env=env, capture_output=True, text=True,
                                  stdin=slave, timeout=20)
        finally:
            os.close(master)
            os.close(slave)

    def safe(self):
        """The addresses added to those that are always safe, and then start afresh."""
        line = [x for x in self.jail.read_text().splitlines() if x.startswith("ignoreip")][0]
        for path in self.files():
            path.unlink()
        return line.split("100.64.0.0/10")[1].split()

    def files(self):
        return [p for p in (self.dir / "f2b").rglob("*") if p.is_file()]

    def test_writes_jails_that_touch_no_other(self):
        done = self.run_it("--ignore-ip", "203.0.113.9")
        self.assertEqual(done.returncode, 0, done.stderr)
        text = self.jail.read_text()
        self.assertNotIn("\n[DEFAULT]", text)
        self.assertEqual(text.count("port      = 80,443"), 2)
        self.assertEqual(text.count("100.64.0.0/10 203.0.113.9\n"), 2)

    def test_offers_the_address_of_the_ssh_login(self):
        for login, answer, safe in (("203.0.113.7", "\n", ["203.0.113.7"]),
                                    ("203.0.113.7", "y\n", ["203.0.113.7"]),
                                    ("203.0.113.7", "n\n", []),
                                    ("2001:db8::7", "\n", ["2001:db8::7"]),
                                    ("::ffff:203.0.113.7", "\n", ["203.0.113.7"]),
                                    ("100.100.1.2", "", []),         # Tailscale: safe already
                                    ("203.0.113.7", None, [])):      # nobody to ask
            with self.subTest(login=login, answer=answer):
                done = self.run_it(answer=answer, login=login)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertEqual(self.safe(), safe)
        self.assertEqual(self.run_it("--ignore-ip", "203.0.113.9", answer="",
                                     login="203.0.113.7").returncode, 0)
        self.assertEqual(self.safe(), ["203.0.113.9"])

    def test_an_existing_setup_is_left_alone(self):
        self.jail.write_text("mine")
        self.assertEqual(self.run_it().returncode, 0)
        self.assertEqual(self.jail.read_text(), "mine")
        self.assertEqual(len(self.files()), 1)

    def test_an_existing_setup_gets_the_login_address_in_its_own_file(self):
        listed = ("case \"$1\" in get) printf 'These IP addresses/networks are ignored:\\n"
                  "|- 127.0.0.0/8\\n`- 198.51.100.4\\n' ;; {} esac")
        safe = self.dir / "f2b/jail.d/zz-botswarm-safe.local"
        for stub, login, answer, added in (
                ("", "203.0.113.7", "\n", True), ("", "203.0.113.7", "n\n", False),
                ("", "198.51.100.4", "", False),                   # safe already
                ("", "100.100.1.2", "\n", True),                   # not in this list
                ("-t) exit 1 ;;", "203.0.113.7", "\n", False)):    # refused
            with self.subTest(login=login, answer=answer, stub=stub):
                self.stub("fail2ban-client", listed.format(stub))
                self.jail.write_text("mine")
                safe.unlink(missing_ok=True)
                done = self.run_it(answer=answer, login=login)
                self.assertEqual(done.returncode, 1 if stub else 0, done.stderr)
                self.assertEqual(self.jail.read_text(), "mine")
                self.assertEqual(safe.exists(), added, done.stdout + done.stderr)
                if added:
                    self.assertEqual(safe.read_text().count(
                        f"ignoreip = 127.0.0.0/8 198.51.100.4 {login}\n"), 2)

    def test_refused_files_are_taken_away(self):
        self.stub("fail2ban-client", "exit 1")
        self.assertEqual(self.run_it().returncode, 1)
        self.assertEqual(self.files(), [])

    def test_dry_run_and_bad_address_write_nothing(self):
        self.assertEqual(self.run_it("--dry-run").returncode, 0)
        self.assertEqual(self.run_it("--ignore-ip", "me").returncode, 2)
        self.assertEqual(self.files(), [])

    @unittest.skipUnless(REGEX, "Fail2Ban is not installed")
    def test_filters_catch_bots_and_let_visitors_be(self):
        self.assertEqual(self.run_it().returncode, 0)
        firefox = "Mozilla/5.0 (X11; Linux x86_64; rv:140.0) Firefox/140.0"
        cases = {"bots": [("/", 200, "python-requests/2.31"),
                          ("/", 200, "Mozilla/5.0 (compatible; CensysInspect/1.1)")],
                 "scanners": [("/wp-login.php", 404, firefox), ("/.env", 404, firefox)],
                 None: [("/", 200, firefox), ("/monitor/", 200, firefox),
                        ("/scope/data", 200, firefox), ("/favicon.ico", 404, firefox)]}
        self.log.write_text("".join(
            LINE.format(ip="203.0.113.1", path=p, code=c, agent=a)
            for lines in cases.values() for p, c, a in lines))
        for name in ("bots", "scanners"):
            out = subprocess.run([REGEX, str(self.log),
                                  str(self.dir / f"f2b/filter.d/botswarm-{name}.conf")],
                                 capture_output=True, text=True, timeout=30).stdout
            self.assertIn("8 lines, 0 ignored, 2 matched, 6 missed", out)


if __name__ == "__main__":
    unittest.main()

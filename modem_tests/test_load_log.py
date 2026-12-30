"""The load log: what each part of the modem costs, to copy and paste."""
import threading
import time
import unittest

from animation_modem import v8                                 # noqa: F401
from tools import modem_load


def busy(seconds):
    end = time.thread_time()+seconds
    while time.thread_time() < end:
        pass


class LoadLogTests(unittest.TestCase):
    def setUp(self):
        before = modem_load.SECONDS
        modem_load.SECONDS = .5
        self.addCleanup(setattr, modem_load, 'SECONDS', before)

    def test_each_part_gets_its_own_time(self):
        log, stop, said = modem_load.LoadLog(), threading.Event(), []

        def part(name, work):
            while not stop.is_set():
                busy(work)
                log.mark(name)
                log.count('rounds')
                log.took('step', work)
                time.sleep(.02)

        threads = [threading.Thread(target=part, args=arguments)
                   for arguments in (('heavy', .008), ('light', .001))]
        for thread in threads:
            thread.start()
        logger = log.run('test', ('heavy', 'light', 'absent'), ('step',),
                         lambda counts, seconds: [f'{counts["rounds"]} rounds'],
                         stop, said.append)
        time.sleep(1.3)
        stop.set()
        for thread in (*threads, logger):
            thread.join(2)
            self.assertFalse(thread.is_alive())
        self.assertIn('V8 version', said[0])
        self.assertGreaterEqual(len(said), 3)
        shares = dict(share.rsplit(' ', 1) for share in
                      said[-1].split('core: ')[1].split(' |')[0].split(', '))
        self.assertGreater(float(shares['heavy']), 2*float(shares['light']))
        self.assertNotIn('absent', shares)
        self.assertRegex(said[-1], r'step \d+\.\d \(most .* rounds')
        self.assertEqual(log.text(), '\n'.join(said))

    def test_a_closed_terminal_ends_nothing(self):
        log, stop = modem_load.LoadLog(), threading.Event()

        def closed(line):
            raise ValueError('I/O operation on closed file')

        logger = log.run('test', (), (), lambda counts, seconds: [], stop, closed)
        time.sleep(.9)
        self.assertTrue(logger.is_alive())
        stop.set()
        logger.join(2)
        self.assertGreaterEqual(len(log.lines), 2)


if __name__ == '__main__':
    unittest.main()

"""Check explicit allocation lowering and the optimizer, not just text matching."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile


def check(path):
    program = json.loads(path.read_text())
    functions = program['functions']
    main = functions[program['entry_function']]
    code = [i for b in main['basic_blocks'] for i in b['instructions']]
    aligned, = (i for i in code if i[0] == 'ALIGNED_MALLOC')
    assert aligned[1:3] == ['n', 'lcc']
    constants = [bytes.fromhex(c) for c in program['constants']]
    assert [int.from_bytes(constants[i], 'little') for i in aligned[4:6]] == [64, 128]
    assert sum(i[0] == 'MALLOC' for i in code) == 1
    assert sum(i[0] == 'FREE' for i in code) == 2
    calls = [functions[i[3]]['name'][0] for i in code if i[0] == 'CALL']
    assert calls == ['posix_memalign']


if __name__ == '__main__':
    compiler, optimizer = sys.argv[1:]
    source = Path(__file__).with_suffix('.ll').resolve()
    with tempfile.TemporaryDirectory() as work:
        raw, optimized = (Path(work) / name for name in ('raw.json', 'opt.json'))
        subprocess.run([compiler, '--input', source, '--output', raw, '--entry', 'main'],
                       cwd=work, check=True)
        check(raw)
        subprocess.run([optimizer, '--input', raw, '--output', optimized], cwd=work, check=True)
        check(optimized)

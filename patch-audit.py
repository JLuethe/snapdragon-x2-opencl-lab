"""Check each candidate independently against the last stock build, with a temporary index."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

ci=Path('.lab/upstream-ci')
status=dict(line.split('=',1) for line in (ci/'latest/report.txt').read_text().splitlines())
repo=(ci/'mirror.git').resolve()
with tempfile.TemporaryDirectory() as tmp:
    env=dict(os.environ,GIT_INDEX_FILE=tmp+'/index')
    def git(*args):
        return subprocess.run(['git','--git-dir='+str(repo),*args],env=env,capture_output=True)
    git('read-tree',status['revision']).check_returncode()
    patches={}
    for path in ['patches/address-space.patch','patches/argsort.patch','patches/moe.patch',
                 'patches/uniform.patch','candidates/discovery.patch','candidates/driver.patch',
                 'candidates/driver-6a72.patch','candidates/shuffle.patch']:
        flags=['apply','--cached','--check','--whitespace=error']
        if git(*flags,path).returncode==0:
            outcome='applies'
        elif git(*flags,'--reverse',path).returncode==0:
            outcome='already present'
        else:
            outcome='review needed'
        patches[path]=outcome
print(json.dumps(dict(stock=status,patches=patches),indent=2))

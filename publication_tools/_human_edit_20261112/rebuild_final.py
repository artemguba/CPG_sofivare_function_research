from pathlib import Path
import json
import os
import subprocess

root=Path(__file__).resolve().parent
env=os.environ.copy()
env.update(json.loads((root/'tex_environment.json').read_text(encoding='utf-8')))
engine=r'C:\Users\vvguba\AppData\Local\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe'
flags=['--miktex-disable-maintenance','--miktex-disable-diagnose','--disable-installer','-no-shell-escape','-interaction=nonstopmode','-halt-on-error','-file-line-error','sn-article.tex']
for index in range(2):
    with (root/'project'/f'final_pass{index+1}.log').open('wb') as log:
        result=subprocess.run([engine,*flags],cwd=root/'project',env=env,stdout=log,stderr=subprocess.STDOUT)
    print(f'Final pass {index+1}: {result.returncode}',flush=True)
    if result.returncode: raise SystemExit(result.returncode)

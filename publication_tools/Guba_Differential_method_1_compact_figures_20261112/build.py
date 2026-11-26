"""Build the manuscript without a graphical interface."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tex-bin',type=Path)
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    engine=str(args.tex_bin/('pdflatex.exe' if os.name=='nt' else 'pdflatex')) if args.tex_bin else shutil.which('pdflatex')
    if not engine and os.name=='nt':
        candidate=Path.home()/'AppData/Local/Programs/MiKTeX/miktex/bin/x64/pdflatex.exe'
        if candidate.exists():engine=str(candidate)
    if not engine:
        parser.error('pdfLaTeX not found; specify --tex-bin')
    bib=str(Path(engine).with_name('bibtex.exe' if os.name=='nt' else 'bibtex'))
    flags=['-no-shell-escape','-interaction=nonstopmode','-halt-on-error','-file-line-error','sn-article.tex']
    jobs=[('pass1',[engine,*flags]),('bibtex',[bib,'sn-article']),('pass2',[engine,*flags]),('pass3',[engine,*flags])]
    for name,command in jobs:
        log=root/('build_'+name+'.log')
        with log.open('wb') as stream:
            result=subprocess.run(command,cwd=root,stdout=stream,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        if result.returncode:
            print('Build failed; see '+str(log),file=sys.stderr)
            return result.returncode
    print('Built sn-article.pdf')
    return 0

if __name__=='__main__':
    raise SystemExit(main())

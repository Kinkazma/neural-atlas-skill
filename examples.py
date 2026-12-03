#!/usr/bin/env python3
"""Generate both independent examples and the topology view on the recipient's machine."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import shutil

ROOT=Path(__file__).resolve().parent
LAB=ROOT/"lab"
PY=LAB/".venv/bin/python"
MANAGER=LAB/"atlas-lab"
QUAL=LAB/"evidence/qualification"

def call(*argv, capture=False):
    return subprocess.run(list(map(str,argv)), cwd=LAB, check=True,
                          env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTORCH_ENABLE_MPS_FALLBACK="0"),
                          stdout=subprocess.PIPE if capture else None).stdout

def fresh(directory, last, *command):
    if (directory / last).is_file():
        return
    if directory.exists():
        raise ValueError(f"A partial or user-managed example occupies {directory}. Move it before regenerating.")
    try:
        call(*command)
        if not (directory/last).is_file():
            raise ValueError(f"Missing example output: {last}")
    except BaseException:
        # Only the previously absent output of our own failed example run is removed.
        if directory.is_dir(): shutil.rmtree(directory)
        raise

def main():
    from lab.readers.paired.entry import EMPTY_READER, ENTRY, STUDY_OUTPUT, select_reader
    for name in ("evidence/fixtures","evidence/qualification","evidence/atlas","runs"):
        (LAB/name).mkdir(exist_ok=True,parents=True)
    if not ENTRY.is_file():
        installed_study = STUDY_OUTPUT / "index.html"
        select_reader(installed_study if installed_study.is_file() else EMPTY_READER)
    fresh(LAB/"runs/toy-residual-001","index.html",MANAGER,"atlas","toy","--run-dir","runs/toy-residual-001")
    fresh(LAB/"evidence/fixtures/digits-001","digits-qualification.json",MANAGER,"digits","--output","evidence/fixtures/digits-001")
    fresh(LAB/"runs/digits-heldout-001","index.html",MANAGER,"digits-atlas","--fixture-dir","evidence/fixtures/digits-001","--run-dir","runs/digits-heldout-001")
    gpu=call(PY,"-B","-c","import torch;print(int(torch.backends.mps.is_available() and hasattr(torch.mps,'compile_shader')))",capture=True).strip()==b"1"
    if gpu:
        for module,name in [("qualify_metal","metal-independent"),("qualify_ae","rtdae-independent"),("qualify_ae_cli","rtdae-cli")]:
            dest=QUAL/(name+".json")
            output=call(PY,"-B","-m","verification."+module,capture=True)
            json.loads(output)
            with tempfile.NamedTemporaryFile(dir=QUAL,delete=False) as stream:
                stream.write(output)
            Path(stream.name).replace(dest)
        call(PY,"-B","-m","verification.render_topology")
    else:
        # Reuse the original page shell. Claims of GPU qualification require a GPU run.
        import re
        page=(LAB/"atlas/topology-template.html").read_text()
        page=re.sub(r'<a class="evidence"[^>]*>[^<]*</a>',"",page)
        page=re.sub(r'<!--(?:GPU_ORACLE|GPU_DIGITS|AE_CONFIGS|AE_ERROR)-->','—',page)
        page=page.replace('<!--AE_COMMANDS-->','<pre><code>./atlas-lab rtdae fit --dataset digits --device cpu --generators cpu --epochs 3 --output runs/ae-cpu.pt</code></pre>')
        page=page.replace("<!--AE_TRAINING_LINK-->","").replace("--backend metal --verify-cpu","--backend cpu").replace("--backend metal --persistence metal","--backend cpu --persistence cpu")
        page=page.replace("Persistance sur Metal et entraînement d’autoencodeurs avec RTD-AE.","Metal indisponible sur cette machine. Exemples avec le moteur CPU.")
        (LAB/"atlas/topology.html").write_text(page)
    for name in ("toy-residual-001","digits-heldout-001"):
        call(MANAGER,"atlas","validate",LAB/"runs"/name/"ATLAS_EXPORT.json")

if __name__=="__main__":
    main()

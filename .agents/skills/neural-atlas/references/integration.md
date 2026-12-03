# Lab integration

Start at the README in the checkout containing `install.py`. The Python lab, topology commands and HTML reader live under `lab/`. Running the installer in project mode writes a locator beside the installed skill, so tools can still find the lab from the receiving project.

The evidence schemas and templates live inside the skill. Generate each experiment in its own output directory and keep observations, interventions and result files with their provenance. The source verifier checks the distribution manifest. The runtime command `./lab/atlas-lab status --require-ready` checks the installed examples.

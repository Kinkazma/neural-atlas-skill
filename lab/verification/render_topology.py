"""Build the local topology tool reference page from recorded qualification."""

import html
import json
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
QUALIFICATION = LAB / "evidence" / "qualification"


def read(name):
    return json.loads((QUALIFICATION / name).read_text(encoding="utf-8"))


def command(title, source):
    return (
        '<section class="command"><div><h3>' + html.escape(title) +
        '</h3><button type="button">Copier</button></div><pre><code>' +
        html.escape(source) + '</code></pre></section>'
    )


def main():
    gpu = read("metal-independent.json")
    ae = read("rtdae-independent.json")
    ae_probes = ae["ordinary_differentiable_rtd"]["cases"]
    cli = read("rtdae-cli.json")
    commands = [command(title, " ".join(argv)) for title, argv in cli["example_commands"].items()]
    training_evidence = '<a class="evidence" href="../evidence/qualification/rtdae-cli.json">Voir la vérification d’entraînement et de reprise</a>'
    substitutions = {
        "GPU_ORACLE": str(gpu["gpu_persistence"]["oracle_equal_weight_graphs"]),
        "GPU_DIGITS": str(gpu["observed_digitnet"]["n_observations"]),
        "AE_CONFIGS": str(len(ae_probes)),
        "AE_ERROR": f'{max(probe["mps_metal_gradient_max_abs_error"] for probe in ae_probes):.2e}',
        "AE_COMMANDS": "\n        ".join(commands),
        "AE_TRAINING_LINK": training_evidence,
    }

    atlas = LAB / "atlas"
    template = (atlas / "topology-template.html").read_text(encoding="utf-8")
    for key, value in substitutions.items():
        template = template.replace(f"<!--{key}-->", value)
    target = atlas / "topology.html"
    target.write_text(template, encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()

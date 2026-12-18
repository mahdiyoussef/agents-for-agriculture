# Architecture diagram assets

| Diagram | Editable vector | README preview |
| --- | --- | --- |
| Application | [SVG](application-architecture.svg) | [PNG](application-architecture.png) |
| AWS deployment | [SVG](aws-deployment-architecture.svg) | [PNG](aws-deployment-architecture.png) |

The diagrams describe the application and Terraform configuration in this
repository. AWS WAF is associated with the ALB. The raster worker and RDS database
are optional resources enabled by `farm_monitor_enabled`. The external satellite
catalog is a dependency, not infrastructure provisioned by the stack. Networking,
routes / NAT, and the TLS certificate are supplied by the deployment operator.

The deployment lane shows workflow stages: GitHub OIDC credentials, image
publishing to ECR, and Systems Manager deployment of that image reference.
Instances pull their images from ECR. S3 in this diagram holds Terraform state;
it is separate from any manually configured raster artifact bucket.

## Icon attribution

The service icons in [icons/](icons/) are from the official
[AWS Architecture Icons](https://aws.amazon.com/architecture/icons/) package,
release **July 31, 2026**. Their artwork is unchanged. AWS permits these assets for
architecture diagrams; AWS names, logos, and icon artwork remain AWS assets and
are not relicensed under this repository's Apache 2.0 license.

[Source icon package](https://d1.awsstatic.com/onedam/marketing-channels/website/public/shared/architecture-icon-release/Icon-package_07312026.5846e92413caa21490223536cc97f1269e44fa92.zip).

SVGs embed the service artwork as local symbols with unique IDs. They do not
fetch neighboring files, fonts, or remote images. PNG previews are rendered at
1.5× the SVG dimensions for reliable display in GitHub and other Markdown viewers.
Both formats include an opaque white background for consistent contrast.

## Editing and rendering

Edit labels, shapes, and paths in the SVG with a vector editor or text editor.
The AWS SVG uses official symbols for WAF, Elastic Load Balancing, EC2, RDS,
Bedrock, CloudWatch, IAM, ECR, Systems Manager, and S3.

Regenerate previews with CairoSVG, installed in a development environment:

```bash
python -m pip install cairosvg
python - <<'PY'
from pathlib import Path
import cairosvg

for source in Path("docs/architecture").glob("*-architecture.svg"):
    cairosvg.svg2png(
        url=str(source),
        write_to=str(source.with_suffix(".png")),
        scale=1.5,
    )
PY
```

CairoSVG needs the Cairo system library. It is a documentation tool, not an
application dependency. After changes, inspect the previews for clipped labels,
connector crossings, service-icon visibility, and agreement with the code.

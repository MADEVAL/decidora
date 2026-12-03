# Commercial weights license

This page summarizes the commercial license for Decidora weights. It is not the
license itself. Binding terms are in the signed commercial agreement. This page
is not legal advice.

The inference code, ports, demo and tests are Apache-2.0. The weights are a
separate commercial product and are not covered by Apache-2.0.

## License matrix

| use | evaluation | internal production | hosted / SaaS | embedded / redistribution |
|---|---|---|---|---|
| run locally for evaluation | yes | yes | yes | yes |
| production use inside one company | no | yes | yes | yes |
| serve end users through your API | no | no | yes | yes |
| ship weights inside a product | no | no | no | yes |
| modify weights | no | no | no | only if agreed in writing |
| sublicense weights | no | no | no | only if agreed in writing |
| distribute weights | no | no | no | only if agreed in writing |
| updates | evaluation bundle | while subscription active | while subscription active | per agreement |
| support | email, best effort | email, business hours | email, business hours | per agreement |
| term | 30 days | 12 months, renewable | 12 months, renewable | per agreement |

All licenses are non-exclusive. Transfer and sublicensing are allowed only
within the scope above and only in writing. The weights are licensed, not sold.
No ownership rights are transferred.

## What every commercial license includes

- the right to use the weights within the scope above;
- the right to run the weights on your own hardware or on infrastructure you
  control, unless the order says otherwise;
- the right to use the outputs in your product or service within the scope
  above.

Term and renewal are defined in the order. On expiry or termination, stop use
and delete all copies unless the order grants a perpetual license.

Every commercial license excludes:

- redistribution outside the scope above;
- sublicensing outside the scope above;
- removal of copyright, license or provenance notices;
- use of the weights to train or improve a competing model, unless the order
  allows it in writing;
- use in safety-critical decisions without a second filter and a human path.

## Updates and support

Updates, support and service levels are defined in the order. The public
repository does not promise free updates for commercial weights.

The standard offer is email support during business hours. A service level
agreement, dedicated support and custom response times are separate add-ons.

## Custom heads and fine-tunes

A custom head, domain adaptation or fine-tune is a separate services agreement.
Ownership, exclusivity, updates and redistribution rights are defined in that
agreement. Do not assume that a custom build is included in a standard weights
license.

## Evaluation

Evaluation bundles are issued under a written agreement. They are for internal
evaluation only, not production and not redistribution. Do not mirror, repackage
or redistribute evaluation files.

## Data and provenance

The weights were trained on a proprietary corpus from BotBlocker Security. The
public repository contains no training corpus and no customer data. Training
data is not part of any weights license.

## How to buy

Write to `sales@globus.studio` with:

- who you are and the product or service;
- expected volume and deployment model (server, embedded, browser);
- whether you need int8, q4, fp32, Guard or a custom head;
- whether you need a redistribution license or only an internal deployment;
- the term and support level you need.

We will send the matching license, order and evaluation or delivery terms.

## Related

- [`WEIGHTS.md`](WEIGHTS.md): bundle layout, checksums, evaluation request.
- [`../README.md`](../README.md): code and weights licensing overview.
- [`../MODEL_CARD.md`](../MODEL_CARD.md): model version, training and limits.

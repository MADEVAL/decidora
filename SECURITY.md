# Security policy

## Reporting

Report vulnerabilities in code, ports or the demo to `sales@globus.studio`.
Include the affected file, a minimal reproduction and the impact you observed.
Do not open a public issue for an unfixed vulnerability.

The demo has no authentication and is intended for public, read-only samples.
Reports about the demo being able to answer arbitrary text in read-only mode are
in scope. Reports that require filesystem access to the host are not.

## Scope

In scope:

- `src/decidora/`
- `ports/php/`, `ports/js/`, `ports/rust/`
- `demo/`
- bundle parsing and bounds checks
- request validation and rate limiting

Out of scope:

- model quality or bias without a concrete exploit;
- denial of service through the documented read-only bypass, if the operator
  deliberately set `DECIDORA_DEMO_READONLY=0`;
- weights obtained from a host you already control.

## No weights

This repository ships no weights. If you find a committed checkpoint, bundle or
training corpus, treat it as a leak and report it. `model.bin` in
`demo/models/` is ignored by git on purpose.

## Deployment notes

- keep the bundle outside the web root;
- keep the demo read-only in public;
- add a proxy rate limit;
- remove `probabilities` from public responses if the UI does not need them;
- do not use Decidora as the only spam or abuse filter.

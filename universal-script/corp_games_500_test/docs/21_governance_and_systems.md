# Enterprise Game Platform Governance & Core Systems

## Policies
- **POL-REL-01:** Mandatory build verification in `SYS-BUILD-PIPE` and catalog registration in `SYS-CATALOG-API` prior to release.
- **POL-HDR-02:** Frame-pacing and HDR tone-mapping standard enforced by `TEAM-DECK-OPT` for `PLT-DECK-OLED` and `PLT-LGC2-LIVING`.
- **POL-TELEM-03:** Runtime crash and session lineage standard enforced by `TEAM-DATA-ML` for `SYS-TELEM-BUS`.
- **POL-MRM-04:** Model risk governance standard enforced by `TEAM-SEC-MRM` for `SYS-REC-ENGINE` (recommendation and matchmaking models).

## Core Systems
- **SYS-BUILD-PIPE:** Automated build and packaging pipeline feeding `SYS-TELEM-BUS` and `SYS-CATALOG-API`.
- **SYS-TELEM-BUS:** High-throughput telemetry bus monitored by `TEAM-LIVE-OPS`.
- **SYS-CATALOG-API:** Storefront catalog and entitlements service operated by `TEAM-STORE-PUB` and `DIV-ORBITAL`.
- **SYS-REC-ENGINE:** Storefront and session recommendation service governed by `POL-MRM-04` and monitored by `TEAM-SEC-MRM` and `TEAM-DATA-ML`.

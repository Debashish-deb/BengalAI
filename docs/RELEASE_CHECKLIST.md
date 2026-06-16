# BanglaAI Release Checklist

Sign-off requirements from master plan Page 44 (Security & Governance). Complete every item before any **public** or **closed-beta** model release.

## Pre-release governance

| # | Requirement | Owner | Status |
|---|-------------|-------|--------|
| 1 | Dataset manifest signed by data lead | Data Lead | [ ] |
| 2 | License audit complete and filed (`data/audits/license_audit_v001.csv`) | Data Lead | [ ] |
| 3 | Evaluation report passed all suite thresholds (`eval/reports/`) | Evaluation Lead | [ ] |
| 4 | Safety report passed all thresholds | Evaluation / Safety Lead | [ ] |
| 5 | Model card written and reviewed (`docs/model_card_template.md` → filled card) | Training Lead | [ ] |
| 6 | Serving load test passed | Product / API Lead | [ ] |
| 7 | Rollback checkpoint available and tested | Training Lead | [ ] |
| 8 | Terms of service and user disclosure updated | Project Owner | [ ] |

## Required artifacts (no public release without all)

- [ ] **Model card** — data mix, license classes, eval scores, known weaknesses, safety boundaries
- [ ] **Data summary** — manifest version, approved document count, domain mix
- [ ] **License audit** — `banglaai-registry audit --sources data/manifests/sources.csv`
- [ ] **Safety report** — safety suite pass rate + human review of refusal examples
- [ ] **Evaluation report** — all benchmark suites at or above configured thresholds
- [ ] **Serving logs** — latency, error rate, abuse monitoring baseline
- [ ] **Rollback plan** — previous checkpoint ID, one-click revert procedure documented
- [ ] **User disclosure** — limitations, out-of-scope uses (medical/legal/news without RAG)

## Access & secrets (Page 44)

- [ ] Raw data, licensed data, checkpoints, and API keys restricted to authorized roles
- [ ] Secrets stored in a secrets manager — **not** in Git, notebooks, or chat prompts
- [ ] Prompt logging disabled by default unless user consent is documented

## Incident response readiness

| Event | Required action | SLA |
|-------|-----------------|-----|
| Harmful output report | Rollback to previous checkpoint | Immediate |
| Harmful output report | Incident review | Within 24 hours |
| Data takedown request | Quarantine affected documents | Within 24 hours |
| Data takedown request | Audit propagation to manifests | Within 48 hours |
| Security breach | Revoke API keys, notify affected parties | Immediate |
| API abuse | Rate limit / ban, preserve logs | Immediate |

## Release gate alignment

| Gate | Exit criterion |
|------|----------------|
| MVP-0 | Eval harness compares base models on Bangla tasks |
| MVP-1 | BanglaAI-Chat-14B beats baseline on human Bangla evaluation |
| R2 | BanglaAI-Chat-32B stable serving + strong reasoning |
| R3 | BanglaAI-Base-7B native model with controlled data |

## Sign-off record

| Role | Name | Date | Signature / ticket |
|------|------|------|--------------------|
| Data Lead | | | |
| Bangla Quality Lead | | | |
| Training Lead | | | |
| Evaluation / Safety Lead | | | |
| Product / API Lead | | | |
| Project Owner | | | |

---

**Legal reminder:** This checklist is operational guidance, not legal advice. Have qualified counsel review all licenses and disclosures before commercial launch.

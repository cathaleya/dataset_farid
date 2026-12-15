# Differentiating Teacher Professional Development through Data-Driven Personas

Replication repository for Manuscript **SSHO-D-26-05353** (*Social Sciences & Humanities Open*):
> *Differentiating Teacher Professional Development through Data-Driven Personas: A Triangulated Framework for Cross-Curricular Numeracy Integration*

## Ethical Clearance
Approved by the Ethics Committee of the Institute for Research and Community Services, Universitas Negeri Jakarta (**Ethical Clearance No. 871/UN39.14/PT.01.05/VI/2026**, issued 22 June 2026). All teacher identities have been fully anonymised (`G1`–`G52`).

## Repository Structure
- `data/tna_survey_anonymized_N52.csv`: Anonymised Phase 2 Training Needs Analysis (TNA) survey responses (`N = 52`) merged with Phase 3 FGD persona classifications (`G1`–`G52`) and school sector (`Public` vs. `Private`).
- `data/rapor_pendidikan_summary.csv`: Phase 1 macro-institutional *Rapor Pendidikan* baseline indicators across the six participating secondary schools in North Jakarta.
- `scripts/reproduce_analysis.py`: Python script reproducing all reliability coefficients (Cronbach's alpha, McDonald's omega), descriptive statistics, Mann-Whitney *U* tests, Spearman rank correlations, chi-square test, and Fisher–Freeman–Halton exact test reported in the manuscript.
- `figures/Figure1_DTID_Clean.png`: High-resolution (300 DPI) diagram of the Design Thinking for Instructional Designer (DTID) framework.

## Quick Start
```bash
pip install -r requirements.txt
python scripts/reproduce_analysis.py
```

# CGA-IEI-Pipeline

**Computational Governance Analytics (CGA) Pipeline for Cross-National Industry-Education Integration**

> Tang Jinlong, Luan Xi, Li Yi, Li Wen  
> School of Digital Media, Geely University of China  
> Corresponding author: timepassedby@gmail.com

---

## Overview

This repository contains the full Python implementation of the four-stage CGA pipeline described in:

> *Techno-Political Embeddedness in Educational AI: A Computational Governance Analytics Pipeline for Cross-National Industry-Education Integration Using LDA and Random Forest Classification*

The pipeline quantifies AI-driven IEI governance discourse across China, Germany, and the United States using:

| Stage | Method | Key Output |
|-------|--------|-----------|
| 1 | LDA topic modeling (gensim) | k=8 topics, C_v=0.33 |
| 2 | TF-IDF Governance Pattern Score (GPS) | Country GPS profiles |
| 3 | TF-IDF + Random Forest LOOCV | Acc=83.3%, Macro-F1=0.786 |
| 4 | Keyword co-occurrence network | Nodes, edges, betweenness |

---

## GPS Results (Real Corpus, n=98)

| Country | GPS₁ State | GPS₂ Social | GPS₃ Market | Dominant |
|---------|-----------|------------|------------|---------|
| China (n=31) | **0.456** ★ | 0.272 | 0.272 | State-led |
| Germany (n=11) | 0.191 | **0.729** ★ | 0.079 | Neo-corporatist |
| USA (n=12) | 0.180 | 0.128 | **0.692** ★ | Market-drive |

---

## Repository Structure

```
CGA-IEI-Pipeline/
├── CGA_pipeline.py          # Main pipeline (all 4 stages)
├── requirements.txt         # Python dependencies
├── README.md
├── lexicons/
│   ├── state_guidance.txt   # 38 seed keywords (v2 expanded)
│   ├── social_coordination.txt  # 35 seed keywords
│   └── market_drive.txt     # 38 seed keywords
└── results/                 # Output directory (generated on run)
    ├── lda_results.json
    ├── gps_scores.csv
    ├── classification_report.txt
    └── network_edges.csv
```

---

## Installation

```bash
git clone https://github.com/tangjinlong-geely/CGA-IEI-Pipeline.git
cd CGA-IEI-Pipeline
pip install -r requirements.txt
```

---

## Usage

Prepare a CSV file with columns: `title`, `abstract`, `country`

```bash
python CGA_pipeline.py --corpus your_corpus.csv --output results/
```

Country values should be: `China`, `Germany`, `USA`, `Cross` (cross-national)

---

## GPS Lexicons (v2)

Lexicons are derived deductively from VoC/NIS/TPETF theoretical frameworks and expanded inductively via corpus examination (Grimmer & Stewart, 2013):

**State guidance** (38 terms): Combines Hall & Soskice (2001) VoC state-coordination vocabulary with Chinese higher education governance discourse terms (e.g., *cultivation*, *industrial*, *double*, *regional*) following Xu (2025) and Bao et al. (2025).

**Social coordination** (35 terms): German VoC vocabulary extended with Berufsprinzip-related terms (*digitalization*, *occupational*, *unions*, *centred*, *remuneration*) following Krzywdzinski et al. (2023) and GOVET (2025).

**Market drive** (38 terms): U.S. platform capitalism vocabulary extended with workforce policy discourse (*workforce*, *registered*, *career*, *wioa*, *programs*) following Rolf & Schindler (2025) and CSET (2025).

Full lexicons available in `/lexicons/`.

---

## Reproducibility

- Python 3.11, random_state=42 throughout
- TOP Guidelines Level 2 (Nosek et al., 2015)
- FAIR data principles (Wilkinson et al., 2016)
- Sensitivity analysis: GPS v1 (original) vs v2 (expanded) reported in Methods §2.2

---

## Citation

```bibtex
@article{tang2025techno,
  title={Techno-Political Embeddedness in Educational AI: A Computational 
         Governance Analytics Pipeline for Cross-National Industry-Education 
         Integration},
  author={Tang, Jinlong and Luan, Xi and Li, Yi and Li, Wen},
  year={2025},
  note={Manuscript under review}
}
```

---

## License

MIT License. Data features (not raw text) are shared under FAIR principles.

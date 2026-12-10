# STARMAP: Structural Transcriptomic Analysis of Residue-level Mutation-Associated Pathways

STARMAP is a computational framework for integrating protein structure, mutation data, transcriptional networks, and drug response to identify functionally relevant regions of proteins and their downstream effects.

This repository contains example pipelines and analysis code associated with the STARMAP manuscript.

---

## Repository Contents

### 1. Example Pipeline (TP53)
A minimal working pipeline is provided for **TP53** to demonstrate how STARMAP can be run end-to-end. This includes:

- Structural processing and feature generation  
- Dimensionality reduction and clustering (Regions of Functional Interest, RFIs)  
- Transcriptional regulatory network (TRN) association analysis with LOWESS-based protein-length adjustment
- Drug response modeling  

This serves as a reference implementation for applying STARMAP to additional proteins.

---

### 2. LOWESS-Adjusted TRN Scoring

1. **Map TRN associations.** For each protein and TRN, STARMAP uses single-sample gene set enrichment analysis (ssGSEA) scores from mutation-bearing cell lines to construct a residue-level map. It calculates Getis–Ord Gi* statistics on the protein flatmap and averages the summed residue-level Gi* values within each structural region to obtain a raw region score.
2. **Adjust for protein length and mutation density.** Locally weighted scatterplot smoothing (LOWESS) estimates the expected maximum raw region score as a function of protein length. STARMAP divides each raw region score by that expected maximum, then multiplies by the protein's mutation density, defined as the number of distinct protein changes per residue.
3. **Summarize protein–TRN associations.** The protein–TRN score is the maximum adjusted score across its structural regions. The full score matrix retains all finite scores. Analyses that select high-scoring associations use a strict cutoff of `score > 0.077367082` for the manuscript dataset. This is the global mean plus one standard deviation and retains approximately 15% of protein–TRN pairs.

Perturb-seq analyses use experimental perturbation data to evaluate the resulting TRN rankings.

---

### 3. Reproducing Manuscript Analyses
Code used to generate the analyses and figures from the manuscript is included. These scripts:

- Reproduce key statistical analyses  
- Generate plots and summary metrics  
- Recreate figure panels from the paper  

Note that some analyses rely on large intermediate datasets and may require adaptation depending on compute environment.

---

### 4. Data Availability

Due to the size of the full STARMAP outputs, they are not hosted directly in this repository.

Full processed outputs, including:
- Protein-level scores  
- Cluster-level annotations  
- TRN associations  
- Drug response metrics  

are available at:

https://starmap.unc.edu

---

## Getting Started

### Requirements
The pipeline relies on standard scientific Python libraries, including:

- pandas  
- numpy  
- scikit-learn  
- matplotlib / seaborn  
- scipy  

Additional dependencies may be required for specific modules.

### Running the Example
To run the TP53 pipeline:

1. Navigate to the TP53 example directory  
2. Follow the provided script/notebook instructions  
3. Ensure required input data paths are configured  

---

## License

This project is released under the **STARMAP Academic Use License**.

### Summary
- Free for non-commercial academic and research use  
- Modification and redistribution allowed for academic purposes  
- Commercial use is strictly prohibited without explicit permission  

For commercial licensing or other inquiries, please contact the authors.

---

## Citation

A full citation for the STARMAP manuscript will be added upon publication.

---

## Contact

For questions, collaboration inquiries, or licensing requests, please reach out to the repository authors.

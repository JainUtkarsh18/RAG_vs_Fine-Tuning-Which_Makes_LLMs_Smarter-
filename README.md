# RAG vs Fine-Tuning: Which Actually Makes LLMs Smarter?

A controlled benchmark comparing **Retrieval-Augmented Generation (RAG), Supervised Fine-Tuning (SFT), and Hybrid RAG + Fine-Tuning** for domain-specific question answering.

The project evaluates answer accuracy, retrieval quality, factual support, robustness, and computational efficiency using biomedical research questions.
 
## Kaggle Notebook

The original notebook is available on [Kaggle](https://www.kaggle.com/code/utkarshjain76/rag-vs-fine-tuning-which-makes-llms-smarter). This notebook will give you more detailed output explanation.
 
## About the Project

RAG and fine-tuning are two widely used approaches for adapting Large Language Models (LLMs) to specialized domains. However, choosing between them requires more than comparing answer accuracy.

This project investigates how these approaches perform under a controlled experimental setup using the **PubMedQA** dataset.

Four configurations are evaluated using the same underlying model within each run:

| Approach | Input |
|---|---|
| Base LLM | Question only |
| RAG | Question + retrieved abstracts |
| Fine-Tuning | Question only |
| RAG + Fine-Tuning | Question + retrieved abstracts using a fine-tuned model |

The objective is to understand when retrieval, fine-tuning, or their combination provides measurable improvements—and what computational trade-offs they introduce.

## Features

- **Four-System Benchmark:** Direct comparison of Base LLM, RAG, Fine-Tuning, and Hybrid RAG + Fine-Tuning.
- **Leakage-Aware Data Splitting:** Grouped splitting with checks for overlapping questions, article IDs, abstract content, and near-duplicates.
- **FAISS-Based Retrieval:** Embedding-based document retrieval with configurable chunk sizes and top-K selection.
- **Parameter-Efficient Fine-Tuning:** LoRA and QLoRA to adapt the underlying language model.
- **Retrieval Evaluation:** Recall@K, Precision@K, MRR, and NDCG.
- **Answer Evaluation:** Accuracy, Macro-F1, confusion matrices, and per-class performance.
- **Semantic Evaluation:** ROUGE-L, embedding cosine similarity, optional BERTScore, and NLI-based proxies.
- **Robustness Experiments:** Strict document retrieval, controlled evidence updates, noisy retrieval, and external benchmark transfer.
- **Statistical Testing:** Bootstrap confidence intervals, paired McNemar tests, and Holm correction.
- **Efficiency Benchmarking:** Training time, indexing time, inference latency, and memory usage.
- **Failure Analysis:** Inspection of incorrect predictions, invalid answer formats, and missing evidence.

## Experimental Workflow

The notebook follows a structured experimental pipeline:

```text
Dataset Loading (PubMedQA)
          |
          v
Data Exploration & Quality Checks
          |
          v
Leakage-Safe Data Splitting
          |
          v
Load Shared Qwen2.5 Model
          |
          +-----------------------------+
          |              |              |
          v              v              v
       Base LLM         RAG         Fine-Tuning
          |              |              |
          |       FAISS Retrieval       |
          |              |              |
          |              |              |
          +--------------+--------------+
                         |
                         v
                 Hybrid RAG + FT
                         |
                         v
              Evaluation & Comparison
                         |
          +--------------+--------------+
          |              |              |
          v              v              v
       Accuracy       Retrieval       Efficiency
          |           Quality          Metrics
          |
          v
       Robustness & Statistical Analysis
                         |
                         v
                Results Dashboard
                         |
                         v
              Failure Case Investigation
```

## Dataset

**PubMedQA**

The project uses the labeled PubMedQA dataset, a biomedical question-answering benchmark.

- Dataset: [PubMedQA – Hugging Face](https://huggingface.co/datasets/qiaojin/PubMedQA)
- Research Paper: [PubMedQA: A Dataset for Biomedical Research Question Answering](https://arxiv.org/abs/1909.06146)

Each record contains:

- `pubid`: PubMed article identifier.
- `question`: Biomedical research question.
- `context`: Abstract text used as evidence.
- `long_answer`: Reference explanation.
- `final_decision`: Yes, No, or Maybe.

The abstract conclusion, question, and label are excluded from the searchable retrieval corpus. The reference conclusion is used as the supervised fine-tuning target and for explanation-similarity evaluation.

## Models and Technologies

### Language Models

- [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) – CPU configuration.
- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) – GPU configuration.

### Retrieval and Fine-Tuning

- Sentence Transformers – Text embeddings.
- FAISS – Similarity search and document retrieval.
- LoRA – Parameter-efficient fine-tuning.
- QLoRA – 4-bit quantized fine-tuning on supported GPUs.
- PEFT – Adapter configuration and management.

### Evaluation and Analysis

- Scikit-learn
- ROUGE
- BERTScore (optional)
- NLI-based evaluation (optional)
- SciPy
- Matplotlib and Seaborn
- Pandas and NumPy

## Evaluation Metrics

The benchmark evaluates multiple dimensions rather than relying on accuracy alone.

| Category | Metrics |
|---|---|
| Answer Quality | Accuracy, Precision, Recall, Macro-F1 |
| Retrieval Quality | Recall@K, Precision@K, MRR, NDCG |
| Semantic Similarity | ROUGE-L, Cosine Similarity, BERTScore |
| Factual Support | NLI Entailment and Contradiction Proxies |
| Statistical Reliability | Bootstrap CI, McNemar Test, Holm Correction |
| Computational Efficiency | Training Time, Indexing Time, Query Latency, Memory |
| Robustness | Strict Retrieval, Evidence Updates, Noisy Retrieval, BoolQ Transfer |

Semantic similarity and NLI scores are automated proxies, not proof of factual correctness. The notebook also exports a manual factuality-audit template for independent human review.

## Running the Project

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd <repository-folder>
```

### 2. Open the Notebook

Import `RAG_vs_Fine_Tuning_What_Actually_Matter_.ipynb` into Kaggle using:

**New Notebook → Import Notebook**

Enable Internet in the notebook settings to download the dataset, model checkpoints, and dependencies.

### 3. Configure the Experiment

The notebook provides three execution profiles:

| Profile | Purpose |
|---|---|
| `CPU_PILOT` | Small-scale execution on CPU |
| `QUICK` | Faster GPU-based benchmark |
| `FULL` | Expanded retrieval grid, training-volume experiments, and additional evaluations |

The default `AUTO` mode selects `CPU_PILOT` when CUDA is unavailable and `QUICK` when a GPU is available.

Important configuration options:

```python
MODE = "AUTO"
DEVICE_PREFERENCE = "AUTO"

MODEL_OVERRIDE = ""
DATASET_LOCAL = ""

ENABLE_OOD_ON_CPU = False
```

A GPU is recommended for larger experiments. CPU execution is supported through standard FP32 LoRA, although training and generation may be significantly slower.

### 4. Execute the Notebook

Run the notebook sequentially. Dependencies are installed in the setup section, and experiment outputs are saved automatically.

## Output Structure

The notebook creates a profile-specific output directory:

```text
rag_ft_benchmark_v2/
│
├── data/
│   ├── processed_all.csv
│   ├── sft_train.csv
│   ├── validation.csv
│   ├── heldout_test.csv
│   ├── open_book_corpus.csv
│   └── strict_corpus.csv
│
├── indexes/
│
├── adapters/
│
├── predictions/
│
├── metrics/
│   ├── final_leaderboard.csv
│   ├── final_comparison_table.csv
│   ├── paired_tests.csv
│   ├── accuracy_bootstrap.csv
│   ├── retrieval_metrics.csv
│   ├── robustness.csv
│   ├── failure_cases.csv
│   └── research_report.md
│
├── figures/
│
└── config/
    ├── experiment.json
    ├── environment.json
    ├── reproducibility.json
    └── dataset_fingerprints.json
```

The exact artifacts depend on the selected execution profile and which optional experiments successfully run.

## Research Questions

The experiments investigate:

1. Does RAG improve answer quality over the base LLM?
2. Does supervised fine-tuning improve domain-specific question answering?
3. Does combining RAG and fine-tuning provide additional benefits?
4. How reliably do generated explanations reflect the available evidence?
5. How does retrieval configuration affect downstream performance?
6. How do chunk size and top-K selection influence retrieval?
7. How does training-data volume affect fine-tuning performance?
8. What are the computational costs of each approach?
9. How robust are the systems to missing, updated, or noisy evidence?
10. Are observed performance differences statistically significant?

## Limitations

- Foundation-model pretraining exposure to PubMedQA cannot be ruled out.
- Near-duplicate detection cannot guarantee the elimination of all paraphrased overlap.
- The controlled evidence-update experiment is not a real-time knowledge-freshness benchmark.
- BoolQ evaluates transfer to a different question collection, not medical generalization.
- Semantic similarity and NLI metrics cannot independently establish factual correctness.
- CPU_PILOT and QUICK are limited experimental profiles and should not be treated as publication-level evidence.
- Multiple training seeds, independent medical datasets, and human factuality annotations are needed for stronger conclusions.

## Future Improvements

- Evaluate larger language models and additional model families.
- Expand experiments across multiple random seeds.
- Include more independent biomedical question-answering datasets.
- Introduce timestamped document collections for chronological knowledge-update evaluation.
- Conduct a blinded human evaluation of factuality and evidence grounding.
- Investigate adaptive retrieval and reranking strategies.
- Compare additional parameter-efficient fine-tuning methods.
- Evaluate deployment costs under consistent hardware and serving conditions.

## References

- [PubMedQA Dataset](https://huggingface.co/datasets/qiaojin/PubMedQA)
- [PubMedQA Research Paper](https://arxiv.org/abs/1909.06146)
- [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- [Hugging Face PEFT Documentation](https://huggingface.co/docs/peft)
- [FAISS Documentation](https://github.com/facebookresearch/faiss)

## License

This project is intended for educational and research purposes. Refer to the licenses of the underlying datasets, models, and libraries before redistribution or commercial use.

## Collaboration

Suggestions, discussions, and contributions are welcome. Feel free to open an issue or submit a pull request to improve the benchmark.

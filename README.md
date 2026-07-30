# Marathon OCR with Gemma-4 Vision (E4B) Fine-Tuning

A complete pipeline for fine-tuning the **Gemma-4 E4B Vision Language Model** for multilingual marathon bib OCR. This project prepares a vision-language dataset, validates it for Unsloth, converts it into the Hugging Face dataset format, and fine-tunes **Gemma-4 E4B Vision** using **LoRA (PEFT)** for efficient OCR extraction.

The model is trained to extract structured information directly from marathon bib images, including:

- Bib Number
- Runner Name (Korean / English)
- OCR Text

The repository also includes dataset preparation, Hugging Face integration, PEFT configuration, and memory-efficient training using **Unsloth**.

---

# Project Pipeline

```
Raw Marathon Images
        │
        ▼
Bounding Box Crops
        │
        ▼
Annotation (train.json)
        │
        ▼
Vision Chat Dataset Formatting
        │
        ▼
Hugging Face Dataset
        │
        ▼
Gemma-4 E4B Vision Model
        │
        ▼
LoRA (PEFT) Fine-tuning
        │
        ▼
Fine-tuned OCR Vision Model
        │
        ▼
Bib Number & Name Extraction
```

---

# Model Used

The project fine-tunes the following Vision Language Model:

| Component | Value |
|-----------|------|
| Model | Gemma-4 E4B Vision Instruct |
| HuggingFace | `unsloth/gemma-4-E4B-it` |
| Type | Vision Language Model (VLM) |
| Framework | Unsloth |
| Fine-tuning | LoRA (PEFT) |
| Quantization | 4-bit |
| Training | Supervised Fine-Tuning (SFT) |

The model receives an image together with an OCR instruction and learns to generate structured textual outputs.

---

# Features

- Fine-tune Google Gemma-4 E4B Vision
- OCR extraction from marathon bib images
- Hugging Face Dataset creation
- Vision Chat dataset formatting
- LoRA (PEFT) fine-tuning
- 4-bit quantization
- Memory-efficient training
- Hugging Face Hub support
- Automatic dataset validation
- Train / Validation split
- Dataset export & backup
- Colab compatible
- Local training compatible

---

# Repository Structure

```
.
├── finetune_gemma.ipynb
├── README.md
├── train.json
├── images/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── train_dataset/
├── eval_dataset/
└── dataset.zip
```

---

# Dataset Format

The notebook expects:

```
train.json
```

and

```
images/
```

Every image must have an annotation inside `train.json`.

Example:

```json
{
  "img_001.jpg": {
    "bib_number": "1024",
    "korean_name": "홍길동"
  },
  "img_002.jpg": {
    "bib_number": "5643",
    "korean_name": null
  }
}
```

---

# Dataset Preparation

The notebook automatically:

- Reads `train.json`
- Loads corresponding images
- Creates chat-style conversations
- Validates every sample
- Removes invalid entries
- Converts to Hugging Face Dataset format
- Splits train / validation datasets
- Saves locally
- Compresses datasets for backup

---

# Vision Chat Format

Each sample follows the Gemma-4 Vision chat template.

```python
{
    "image": "images/img001.jpg",
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {
                    "type": "text",
                    "text": "Extract bib number and runner name."
                }
            ]
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": "Bib: 1024\nName: 홍길동"
                }
            ]
        }
    ]
}
```

---

# Workflow

## 1. Prepare Dataset

Provide:

```
train.json
```

and

```
images/
```

---

## 2. Create Hugging Face Dataset

The notebook automatically creates:

- Image feature
- Messages feature
- Train dataset
- Validation dataset

Then saves:

```
train_dataset/
eval_dataset/
dataset.zip
```

---

## 3. Upload Dataset (Optional)

Upload directly to Hugging Face Hub.

Example:

```python
dataset.push_to_hub(...)
```

Avoid hardcoding tokens inside notebooks.

Instead use:

```bash
huggingface-cli login
```

or

```python
from huggingface_hub import login
login()
```

---

# Install Dependencies

```bash
pip install unsloth
pip install transformers
pip install datasets
pip install peft
pip install accelerate
pip install bitsandbytes
pip install trl
pip install sentencepiece
pip install huggingface_hub
pip install hf_transfer
```

---

# Load Gemma-4 Vision Model

```python
from unsloth import FastVisionModel

model, tokenizer = FastVisionModel.from_pretrained(
    "unsloth/gemma-4-E4B-it",
    load_in_4bit=True
)
```

---

# Apply LoRA (PEFT)

The notebook converts the base model into a trainable LoRA model.

Example configuration:

- Rank (r): 16
- Alpha: 16
- Bias: none
- 4-bit Quantization
- Gradient Checkpointing

This significantly reduces GPU memory consumption while maintaining high OCR accuracy.

---

# Memory Optimization

The notebook includes:

```python
gc.collect()

torch.cuda.empty_cache()
```

to free GPU memory before training.

Combined with:

- 4-bit Quantization
- LoRA
- Gradient Checkpointing

the model can be trained efficiently on a single GPU.

---

# Notebook Execution Order

Run notebook cells in the following order:

1. Load Dataset
2. Read `train.json`
3. Format Vision Chat Samples
4. Validate Dataset
5. Create Hugging Face Dataset
6. Save Dataset
7. Zip Dataset
8. Upload Dataset (Optional)
9. Install Dependencies
10. Load Gemma-4 Vision Model
11. Apply LoRA (PEFT)
12. Clear GPU Memory
13. Start Fine-Tuning

---

# Expected Outputs

After preprocessing:

```
train_dataset/
eval_dataset/
dataset.zip
```

After model preparation:

```
Gemma-4 E4B Vision
        │
        ▼
LoRA PEFT Model
```

After training:

```
Fine-tuned Gemma-4 Vision OCR Model
```

capable of extracting structured OCR information directly from marathon bib images.

---

# Troubleshooting

## FileNotFoundError

Ensure:

```
train.json
```

exists in the current working directory.

---

## Missing Images

Verify that every filename inside `train.json` exists inside:

```
images/
```

---

## Hugging Face Authentication

Authenticate before uploading:

```bash
huggingface-cli login
```

or

```python
from huggingface_hub import login
login()
```

---

## CUDA Out of Memory

Use:

- 4-bit Quantization
- Smaller batch size
- Gradient accumulation
- Gradient checkpointing

---

## Dataset Validation Errors

Ensure:

- Every sample contains an image.
- `messages` is a list.
- Image messages use:

```python
{"type": "image"}
```

- Text messages use:

```python
{"type": "text", "text": "..."}
```

---

# Technologies Used

- Python
- Google Gemma-4 E4B Vision
- Unsloth
- Hugging Face Transformers
- Hugging Face Datasets
- Hugging Face Hub
- PEFT
- LoRA
- BitsAndBytes
- Accelerate
- TRL
- PyTorch

---

# Future Improvements

- Multi-language OCR
- Better Korean name recognition
- Automatic JSON output generation
- Multi-bib detection
- Confidence score estimation
- Batch inference
- ONNX / TensorRT deployment
- Edge AI deployment
- Real-time marathon OCR pipeline

---

# Acknowledgements

This project is built using the following open-source frameworks:

- Google Gemma-4 Vision
- Unsloth
- Hugging Face
- PEFT
- LoRA
- PyTorch

Special thanks to the open-source community for providing the tools and frameworks that make efficient vision-language model fine-tuning possible.

# Fine-tuning Gemma-4 (Vision -> OCR extraction) — marathon-ocr-gemma4

This repository contains a Colab-style notebook (finetune_gemma.ipynb) that prepares an image+annotation dataset, validates the format for Unsloth / Gemma-4 vision finetuning, and demonstrates steps to push the dataset to the Hugging Face Hub and prepare a PEFT finetune configuration.

This README summarizes the method used in the notebook, which notebook cells are important to run (and in what order), prerequisites, dataset format, and troubleshooting notes.

---

## TL;DR
- Prepare `train.json` and the corresponding images (expected under `/content/images/<image-filename>` in the notebook).
- Run the "DATA → FORMAT → SAVE → ZIP → UPLOAD" cells in order.
- Install dependencies (Unsloth + required HF libs), then load the Gemma-4 model and apply PEFT configuration.
- Don’t put your HF token directly in a public notebook; use `huggingface-cli login` or Colab secrets.

---

## Notebook / Method overview
The notebook implements the following main steps:

1. Load raw annotation JSON (`train.json`) and image files.
2. Format examples into a chat-style dataset compatible with Unsloth/Gemma vision models:
   - Each example contains:
     - `image`: local path to the image (string)
     - `messages`: a list of role/content objects. For image messages the content includes `{"type": "image"}` and for text messages `{"type":"text","text": "<INSTRUCTION>"}`.
   - Assistant reply contains the expected output (e.g., "Bib: X, Name: Y").
3. Build a Hugging Face `datasets.Dataset` with an `Image` feature and `messages` feature.
4. Split into train/validation, save to disk, and zip for download.
5. (Optional) Upload dataset to Hugging Face Hub.
6. Install dependencies (Unsloth, transformers, datasets, etc.).
7. Load Gemma-4 vision model with `FastVisionModel.from_pretrained(...)`.
8. Convert model to a PEFT-friendly model using `FastVisionModel.get_peft_model(...)` with LoRA-style settings for finetuning.
9. (Notebook shows memory clearing utilities and verification steps.)

---

## Files you must provide before running
- train.json — mapping of image filenames to labels/metadata. Notebook attempted to open `train.json` and failed (FileNotFoundError). Ensure this file is present in the notebook working directory.
- images folder — expected path in notebook: `/content/images/<img_name>` (Colab). If running locally change paths accordingly.

Example JSON structure expected by the notebook (example):
{
  "img_001.jpg": {
    "bib_number": "1234",
    "korean_name": "홍길동"
  },
  "img_002.jpg": {
    "bib_number": "5678",
    "korean_name": null
  }
}

Each key is the image filename and the value is an object with `bib_number` and `korean_name`. The notebook sets fallback values when name is missing.

---

## Which notebook cells to run and in what order
(Cells are grouped by logical steps rather than numbered cell indices.)

1. Preparation / Data formatting
   - Cell that opens `train.json`, formats entries into `formatted_data`, constructs the `messages` chat-format entries, and prints `Total valid samples`. (This is the cell that currently raised FileNotFoundError in your notebook.)
   - Make sure the images exist at the expected paths (or update the path in the cell).

2. Create HF Dataset
   - The cell that defines `features = Features({...})` and runs `Dataset.from_list(formatted_data, features=features)`, then `train_test_split`.
   - This cell saves local dataset directories (`train_dataset`, `eval_dataset`) and zips them; keep those steps if you want offline copies.

3. Hugging Face Dataset upload (optional)
   - Cells that call `login("")`, set `HF_USERNAME`, `DATASET_NAME`, and call `dataset_split.push_to_hub(...)`.
   - IMPORTANT: do not hardcode tokens in the notebook. Use `huggingface-cli login` or Colab secrets to store HF_TOKEN.

4. Load / Validate dataset (after pushing or for local use)
   - Cell that runs `load_dataset("HamadSheharyar/marathon-ocr-gemma4", split="train")` or loads zipped data locally.
   - Then run the `fix_messages` and `validate_and_format` mapping cells to ensure `messages` is a proper list and that image content entries are `{ "type": "image" }`.

5. Install dependencies
   - Run the pip install blocks for Unsloth, bitsandbytes, accelerate, peft, trl, triton, datasets, huggingface_hub, hf_transfer, sentencepiece, etc.
   - The notebook included some conditional logic for Colab vs local installs and specific versions (keep those for compatibility).

6. Load model
   - The cell importing `FastVisionModel` and calling `FastVisionModel.from_pretrained("unsloth/gemma-4-E4B-it", load_in_4bit=True, ...)`.

7. Convert to PEFT
   - The cell calling `FastVisionModel.get_peft_model(...)` to enable LoRA/PEFT finetuning options.

8. Memory cleanup / GPU prep
   - Optional cells: `gc.collect()`, `torch.cuda.empty_cache()` and other housekeeping before heavy operations.

9. (Your notebook currently does not show an explicit training loop)
   - If you plan to train, add or run the training cell or trainer code (not present). Use Unsloth's training harness or a Hugging Face Trainer that supports PEFT and 4-bit / bnb if you added that later.

---

## Key notes & recommendations
- FileNotFoundError: The first cell tries to open `train.json`. Put your `train.json` in the same working directory (or change the filename/path).
- HF token safety: I noticed a literal token or token-like string cell in the notebook. Remove any hard-coded tokens and instead:
  - Locally: run `huggingface-cli login` or `from huggingface_hub import login; login()` and paste the token in a prompt.
  - In Colab: use Colab secrets so tokens are not exposed.
- Dataset format:
  - Use the `image` field as a filesystem path the HF `Image()` feature will load.
  - `messages` must be a list. If the dataset stored it as JSON strings, run `json.loads` then standardize message content to have `{ "type": "image" }` for images.
- Dependencies and versions:
  - The notebook installs Transformers 5.5.0, and expects Torch ~2.10+ with CUDA toolkits. The Unsloth stack uses some custom tooling — follow the notebook’s pip installs. If you run into version mismatches, adjust the versions to match your CUDA/torch environment.
- GPU memory:
  - The notebook uses `load_in_4bit=True` and LoRA to reduce memory usage — this is necessary for running large Gemma-4 variants on single GPUs (e.g., T4).
- PEFT settings:
  - The example uses r=16, alpha=16, bias="none". These are good starting points for OCR tasks — increase r if more capacity is needed and VRAM allows.
- Training loop:
  - The notebook prepares the dataset and PEFT model but does not show the final training loop/trainer. Add a training step (HF Trainer or Unsloth training harness) that:
    - uses dataset.map(tokenize/processor) so the processor produces the correct input tensors,
    - sets appropriate batch size, gradient accumulation, and lr for LoRA,
    - verifies outputs on small sample inputs before long training.

---

## Example commands for Colab
- Upload files to Colab (use the Files pane or `files.upload()`).
- Run the dependency install cell(s).
- Run the data formatting cell (the one that opens `train.json`).
- Run the dataset creation & save cells.
- Run dataset validation cells (`fix_messages`, `validate_and_format`).
- Run model load cell and PEFT conversion cells.

---

## Troubleshooting common errors
- FileNotFoundError: Ensure `train.json` exists; check filenames and working directory. Use `!ls -la` or `os.listdir()` to validate.
- HF unauthenticated warnings: run `from huggingface_hub import login; login()` or set `HF_TOKEN` in Colab secrets.
- Out-of-memory when loading model: reduce model token size, switch to 4-bit (`load_in_4bit=True`), or use smaller Gemma variants. Use gradient checkpointing where possible.
- dataset.map timeouts: use small `batch_size` or `num_proc` parameters; check datasets version compatibility.

---

## Next steps I can take for you
- Commit this README.md to the repository (I can open a PR or commit directly if you want).
- Add a minimal training cell example (trainer loop) to the notebook using PEFT and Unsloth interfaces.
- Validate or transform your real `train.json` into the expected format if you provide it or allow me to edit it.

---

## Contact / Credits
Authored by: your notebook (finetune_gemma.ipynb)
If you'd like me to commit this README into the repo, say “Please add README.md to the repo” and I will create the file for you.

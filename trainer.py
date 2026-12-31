import json, modal

app = modal.App("ai-trainer")
vol = modal.Volume.from_name("ai-trainer-models", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch", "transformers>=4.51,<5", "trl>=0.20,<1", "peft>=0.15,<1", "datasets", "accelerate")

@app.function(image=image, timeout=3600, volumes={"/models": vol})
def train(job_id, model_name, rows, epochs):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    out = f"/models/{job_id}"
    trainer = SFTTrainer(
        model=model, processing_class=tok, train_dataset=Dataset.from_list(rows),
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
        args=SFTConfig(output_dir="/tmp/out", num_train_epochs=epochs, per_device_train_batch_size=2,
                       learning_rate=2e-4, logging_steps=5, save_strategy="no", report_to="none"))
    result = trainer.train()
    trainer.save_model(out)
    tok.save_pretrained(out)
    with open(f"{out}/base.json", "w") as f:
        json.dump({"base": model_name}, f)
    vol.commit()
    return {"loss": result.training_loss}

@app.function(image=image, timeout=600, volumes={"/models": vol})
def generate(job_id, prompt):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vol.reload()
    path = f"/models/{job_id}"
    with open(f"{path}/base.json") as f:
        base = json.load(f)["base"]
    tok = AutoTokenizer.from_pretrained(path)
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base), path).to(device)
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True).to(device)
    new = model.generate(**ids, max_new_tokens=256)
    return tok.decode(new[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

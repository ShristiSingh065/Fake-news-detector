import pandas as pd
from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
fake = pd.read_csv("data/Fake.csv/Fake.csv")
true = pd.read_csv("data/True.csv/True.csv")

fake["label"] = 0
true["label"] = 1

df = pd.concat([fake, true])
df = df.sample(n=15000, random_state=42)

df["content"] = df["title"] + " " + df["text"]

df = df[["content", "label"]]
dataset = Dataset.from_pandas(df)

dataset = dataset.train_test_split(
    test_size=0.2,
    seed=42
)
tokenizer = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased"
)
def tokenize(batch):
    return tokenizer(
        batch["content"],
        truncation=True,
        padding="max_length",
        max_length=256
    )
dataset = dataset.map(
    tokenize,
    batched=True
)
dataset.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "label"]
)
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2
)
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=2,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    eval_strategy="epoch",
    save_steps=100,
    save_total_limit=2
)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"]
)
trainer.train()
model.save_pretrained("bert_model")
tokenizer.save_pretrained("bert_model")
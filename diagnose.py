from datasets import load_dataset
ds = load_dataset("ptb_text_only", "penn_treebank", split="test", trust_remote_code=True)
print(len(ds), ds[0])
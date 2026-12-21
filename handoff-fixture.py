"""Make a second, unrelated 64-token Llama 3.2 control using the matching cached tokenizer."""
from tokenizers import Tokenizer
import sys
prompt="""A museum is lending three ceramic bowls to a gallery near the harbor. Each bowl travels in a separate wooden crate lined with foam. The ferry leaves on Tuesday morning, but the gallery cannot receive deliveries until Friday. Write a practical packing and storage checklist for the curator. Include a way to record each condition check and specify what should happen if the seal on a crate is damaged."""
t=Tokenizer.from_file(sys.argv[1])
ids=[128000]+t.encode(prompt,add_special_tokens=False).ids[:63]
assert len(ids)==64 and max(ids)<128256
print(*ids)

pip install transformers torch

!pip install transformers accelerate torch soundfile ffmpeg-python


!pip install bitsandbytes sentencepiece


from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
import torch
import subprocess

device = "cuda" if torch.cuda.is_available() else "cpu"
device


import os

print(os.listdir())


import subprocess

def convert_mp4_to_mp3(input_file, output_file):
    command = f"ffmpeg -y -i {input_file} -ac 1 -ar 16000 {output_file}"
    result = subprocess.run(command.split(), capture_output=True)

    if result.returncode == 0:
        print("Conversion OK :", output_file)
    else:
        print("Erreur FFmpeg :")
        print(result.stderr.decode())


convert_mp4_to_mp3("meeting.mp4", "meeting.mp3")


from transformers import pipeline

pipe = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-small",
    chunk_length_s=30,
    stride_length_s=5,
    return_timestamps=True,
    device=device,
    generate_kwargs={"language": "english", "task": "transcribe"}
)

transcription = pipe("meeting.mp3")


formatted_lyrics = ""
for line in transcription['chunks']:
    text = line["text"]
    ts = line["timestamp"]
    formatted_lyrics += f"{ts}-->{text}\n"

print(formatted_lyrics.strip())


with open("transcription.txt", "w", encoding="utf-8") as file:
    file.write(formatted_lyrics.strip())

print("Transcription saved to transcription.txt")


**SUMMARIZING WITH LLAMA**

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# 🔥 Modèle GRATUIT et non-gated
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

# Chargement du modèle
model = AutoModelForCausalLM.from_pretrained(
    DEFAULT_MODEL,
    torch_dtype=torch.float16,
    device_map="auto"
)

tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
tokenizer.pad_token_id = tokenizer.eos_token_id

print("✅ Qwen2.5-1.5B chargé avec succès !")


conversation = [
    {"role": "system", "content": "Summarize the meeting transcript clearly and concisely."},
    {"role": "user", "content": formatted_lyrics.strip()},
]

# Préparer le prompt au format Qwen
prompt = tokenizer.apply_chat_template(conversation, tokenize=False)

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    output = model.generate(
        **inputs,
        max_new_tokens=500,
        do_sample=True,
        temperature=0.4,
        top_p=0.9,
    )

summary = tokenizer.decode(output[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
print("📌 SUMMARY:\n")
print(summary)


import os
os.listdir()


import json

# Ton fichier actuel
input_nb = "meeting_summarizer_project.ipynb"
output_nb = "meeting_summarizer_project_clean.ipynb"

with open(input_nb, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Supprimer metadata.widgets si existe
if "widgets" in nb.get("metadata", {}):
    del nb["metadata"]["widgets"]

# Supprimer 'state' dans toutes les cellules si trouvé
for cell in nb["cells"]:
    if "metadata" in cell and "widgets" in cell["metadata"]:
        if "state" in cell["metadata"]["widgets"]:
            del cell["metadata"]["widgets"]["state"]

with open(output_nb, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("Notebook cleaned ➜", output_nb)


import os
os.listdir()


from google.colab import files

files.download("/content/meeting_summarizer_project.ipynb")



from google.colab import files
uploaded = files.upload()


!ls -l


from google.colab import files
files.download("meeting_summarizer_project.ipynb")


import json

input_nb = "meeting_summarizer_project.ipynb"
output_nb = "meeting_summarizer_project_clean.ipynb"

with open(input_nb, "r", encoding="utf-8") as f:
    nb = json.load(f)

# supprimer toutes les cellules de widgets
for cell in nb["cells"]:
    if "metadata" in cell and "widgets" in cell["metadata"]:
        del cell["metadata"]["widgets"]

with open(output_nb, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("Clean notebook saved as", output_nb)


files.download("meeting_summarizer_project_clean.ipynb")

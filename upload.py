from huggingface_hub import HfApi

api = HfApi()

print("Započeto slanje ZIP arhive na Hugging Face...")

# Šaljemo folder koji sadrži samo tvoj .zip fajl
api.upload_folder(
    folder_path="./za_upload", 
    repo_id="BogdanTomic/Serbian-Speech-to-Text",
    repo_type="dataset"
)

print("Uspješno završeno! Ceo dataset je na serveru u jednom paketu.")
import os
import ast
import torch
import pandas as pd
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
import open_clip

# 🏠 Caminho das imagens
base_image_dir = r"C:\Users\lumor\Downloads\images_with_person"

# 📄 Caminho do CSV
csv_path = r"C:\Users\lumor\Downloads\images_with_person\detections_filtered(1).csv"

# 📥 Carregar CSV e filtrar apenas classe "person"
df = pd.read_csv(csv_path)
df = df[df["class_name"] == "person"].reset_index(drop=True)

# 🎯 Device
device = "cuda" if torch.cuda.is_available() else "cpu"

model_name = "ViT-L-14"
pretrained = "laion2b_s32b_b82k"

model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
tokenizer = open_clip.get_tokenizer(model_name)
model = model.to(device).eval()

# 📝 Prompts e codificação dos textos
texts = [
    "an image of a female figure",
    "an image of a male figure"
]
with torch.no_grad():
    text_tokens = model.encode_text(tokenizer(texts).to(device))

# 🗂️ Listas de resultados
female_entries = []
non_female_entries = []

# ⚙️ Parâmetros de batch
batch_size = 32
batch_images = []
batch_infos = []

# 🔁 Função para processar um batch
def process_batch(batch_images, batch_infos):
    inputs = torch.stack(batch_images).to(device)
    with torch.no_grad():
        image_features = model.encode_image(inputs)
        logits = image_features @ text_tokens.T
        probs = logits.softmax(dim=-1).cpu().numpy()

    for i, prob in enumerate(probs):
        prediction = prob.argmax()
        entry = {
            "image_id": batch_infos[i]["image_id"],
            "bbox": batch_infos[i]["bbox"],
            "confidence_female": float(prob[0])
        }
        if prediction == 0:
            female_entries.append(entry)
        else:
            non_female_entries.append(entry)

# 📦 Loop principal com batches
for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processando imagens"):
    image_id = row["image_id"]
    bbox = ast.literal_eval(row["bbox"])
    x1, y1, x2, y2 = map(int, bbox)

    full_path = os.path.join(base_image_dir, image_id)
    if not os.path.exists(full_path):
        print(f"Imagem não encontrada: {full_path}")
        continue

    try:
        img = Image.open(full_path).convert("RGB")
        crop = img.crop((x1, y1, x2, y2))
        input_tensor = preprocess(crop)
        batch_images.append(input_tensor)
        batch_infos.append({"image_id": image_id, "bbox": bbox})

        if len(batch_images) == batch_size:
            process_batch(batch_images, batch_infos)
            batch_images, batch_infos = [], []

    except Exception as e:
        print(f"Erro ao processar {image_id}: {e}")

# 📦 Processar o último batch restante
if batch_images:
    process_batch(batch_images, batch_infos)

# 💾 Salvar resultados
df_female = pd.DataFrame(female_entries)
df_non_female = pd.DataFrame(non_female_entries)

df_female.to_csv(os.path.join(base_image_dir, "predicted_female_clip2.csv"), index=False)
df_non_female.to_csv(os.path.join(base_image_dir, "predicted_male_clip2.csv"), index=False)

print("✅ Classificação concluída. Arquivos CSV salvos.")

# 👀 Função de visualização
def show_images_from_df(df_subset, title, n=50):
    plt.figure(figsize=(20, 20))
    for i, row in enumerate(df_subset.head(n).itertuples()):
        try:
            img_path = os.path.join(base_image_dir, row.image_id)
            img = Image.open(img_path).convert("RGB")
            x1, y1, x2, y2 = map(int, ast.literal_eval(row.bbox))
            crop = img.crop((x1, y1, x2, y2))

            plt.subplot(10, 5, i + 1)
            plt.imshow(crop)
            plt.axis('off')
        except:
            continue
    plt.suptitle(title, fontsize=24)
    plt.tight_layout()
    plt.show()

# 👁️ Visualizar algumas amostras
show_images_from_df(df_female, "Figuras Femininas Detectadas")
show_images_from_df(df_non_female, "Figuras Não-Femininas Detectadas")

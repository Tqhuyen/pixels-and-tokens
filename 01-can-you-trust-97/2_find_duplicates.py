"""How similar is each test image to its closest training image? Same split as pt01 (seed 0)."""
import json, random
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw
from torchvision import transforms as T

SRC = next(p.parent for p in Path("/kaggle/input").rglob("annotations") if p.is_dir())
names = [ET.parse(x).getroot().find("filename").text for x in sorted((SRC / "annotations").glob("*.xml"))]
sizes = {n: Image.open(SRC / "images" / n).size for n in names}
dev = "cuda" if torch.cuda.is_available() else "cpu"
net = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(dev)
tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([.485, .456, .406], [.229, .224, .225])])
E = []
with torch.no_grad():
    for i in range(0, len(names), 32):
        x = torch.stack([tf(Image.open(SRC / "images" / n).convert("RGB")) for n in names[i:i + 32]]).to(dev)
        E.append(torch.nn.functional.normalize(net(x), dim=1).cpu())
E = torch.cat(E).numpy()
order = list(range(len(names))); random.Random(0).shuffle(order)
n = len(order); tr, te = order[: int(.7 * n)], order[int(.85 * n):]
S = E[te] @ E[tr].T
best, arg = S.max(1), S.argmax(1)
print("test images", len(te), "quantiles of nearest-train cosine", np.quantile(best, [0, .1, .25, .5, .75, .9, 1]).round(3).tolist())
for t in (.8, .85, .9, .95, .98): print(f"cos >= {t}: {(best >= t).sum()} test images ({(best >= t).mean():.0%})")
rank = np.argsort(-best); pick = [rank[int(k)] for k in np.linspace(0, len(rank) - 1, 18)]
sheet = Image.new("RGB", (3 * 420, 6 * 240)); d = ImageDraw.Draw(sheet)
for k, j in enumerate(pick):
    x, y = (k % 3) * 420, (k // 3) * 240
    for m, idx in enumerate((te[j], tr[arg[j]])):
        sheet.paste(Image.open(SRC / "images" / names[idx]).convert("RGB").resize((205, 215)), (x + m * 208, y))
    d.text((x + 4, y + 217), f"test {names[te[j]]} | train {names[tr[arg[j]]]} | {best[j]:.3f}", fill="white")
sheet.save("/kaggle/working/pairs.png")
np.savez_compressed("/kaggle/working/emb.npz", E=E, names=np.array(names))
json.dump({names[te[j]]: [names[tr[arg[j]]], float(best[j])] for j in range(len(te))}, open("/kaggle/working/nearest.json", "w"))

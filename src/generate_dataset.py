"""Génération de la base de données de documents (originaux et falsifiés).
Produit 280 images (512x512) réparties entre :
- 4 gabarits synthétiques : facture, attestation, formulaire administratif, diplôme officiel
- Des documents réels placés dans data/real_originals/ (si présents)
Et applique 4 types de falsifications artificielles avec masques de vérité terrain.
"""

import io
import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from src.config import (
    DATA_DIR,
    DOC_HEIGHT,
    DOC_WIDTH,
    FORGED_DIR,
    MASKS_DIR,
    METADATA_PATH,
    NUM_ORIGINALS,
    ORIGINAL_DIR,
    RANDOM_SEED,
    ensure_dirs,
)

REAL_ORIGINALS_DIR = DATA_DIR / "real_originals"

FIRST_NAMES = ["Amine", "Sara", "Youssef", "Nadia", "Karim", "Lina", "Omar", "Salma", "Mehdi", "Ines"]
LAST_NAMES = ["Benali", "El Mansouri", "Tazi", "Berrada", "Chraibi", "Idrissi", "Alami", "Fassi", "Ziani", "Kettani"]
COMPANIES = ["Atlas Tech SARL", "Maghreb Solutions", "Horizon Services", "Nova Conseil", "Delta Industrie"]
ITEMS = [
    "Audit systeme",
    "Licence logiciel",
    "Maintenance annuelle",
    "Formation equipe",
    "Hebergement cloud",
    "Developpement API",
    "Support technique",
]
TAMPER_TYPES = ["text_modification", "region_replacement", "element_addition", "element_removal"]


def _get_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Charge une police système Windows/Linux ou bascule sur la police par défaut."""
    # Sélectionne un chemin de police TrueType selon le style (gras ou normal)
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/calibri.ttf", "DejaVuSans.ttf"]
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _add_paper_texture(rng: np.random.Generator, width: int, height: int) -> np.ndarray:
    """Génère un fond papier réaliste légèrement texturé."""
    # Crée une base uniforme gris très clair simulant une feuille blanche
    base_val = rng.integers(240, 252)
    paper = np.full((height, width, 3), base_val, dtype=np.float32)
    # Léger gradient d'éclairage
    gx = np.linspace(-6, 6, width, dtype=np.float32)[None, :]
    gy = np.linspace(-6, 6, height, dtype=np.float32)[:, None]
    paper += (gx + gy)[:, :, None]
    # Grain fin du papier
    noise = rng.normal(0, 2.2, (height, width, 3)).astype(np.float32)
    paper = np.clip(paper + noise, 0, 255).astype(np.uint8)
    return paper


def _draw_stamp(draw: ImageDraw.ImageDraw, cx: int, cy: int, text: str, color: Tuple[int, int, int]) -> None:
    """Dessine un cachet circulaire."""
    # Double cercle concentrique + texte centré pour imiter un tampon officiel
    r = 34
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=color, width=2)
    draw.ellipse((cx - r + 5, cy - r + 5, cx + r - 5, cy + r - 5), outline=color, width=1)
    font = _get_font(11, bold=True)
    draw.text((cx - 24, cy - 6), text, fill=color, font=font)


def _draw_signature(draw: ImageDraw.ImageDraw, x: int, y: int, rng: random.Random) -> None:
    """Dessine une signature manuscrite synthétique."""
    # Génère une courbe sinusoïdale perturbée aléatoirement pour simuler une signature
    pts = []
    cur_x, cur_y = x, y
    for i in range(14):
        cur_x += rng.randint(4, 9)
        cur_y = y + int(10 * np.sin(i * 0.9) + rng.randint(-4, 4))
        pts.append((cur_x, cur_y))
    draw.line(pts, fill=(25, 45, 110), width=2)


def _render_invoice(rng: random.Random, np_rng: np.random.Generator) -> Tuple[Image.Image, Dict[str, Tuple[int, int, int, int]]]:
    """Génère une facture synthétique et retourne les zones clés."""
    img = Image.fromarray(_add_paper_texture(np_rng, DOC_WIDTH, DOC_HEIGHT))
    draw = ImageDraw.Draw(img)

    f_title = _get_font(20, bold=True)
    f_bold = _get_font(13, bold=True)
    f_reg = _get_font(12, bold=False)
    f_small = _get_font(10, bold=False)

    company = rng.choice(COMPANIES)
    client = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    inv_num = f"FAC-2026-{rng.randint(1000, 9999)}"
    date_str = f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2026"

    # En-tête
    draw.rectangle((24, 24, DOC_WIDTH - 24, 78), fill=(32, 64, 112))
    draw.text((38, 38), f"FACTURE  {inv_num}", fill=(255, 255, 255), font=f_title)
    draw.text((360, 44), f"Date: {date_str}", fill=(230, 238, 250), font=f_reg)

    # Émetteur & Client
    draw.text((32, 95), f"Emetteur : {company}", fill=(20, 20, 20), font=f_bold)
    draw.text((32, 115), "Adresse : 14 Av. Mohammed V, Rabat", fill=(60, 60, 60), font=f_small)
    draw.text((290, 95), f"Client : {client}", fill=(20, 20, 20), font=f_bold)
    draw.text((290, 115), f"Ref Client : CL-{rng.randint(100, 999)}", fill=(60, 60, 60), font=f_small)

    # Tableau
    y_table = 155
    draw.rectangle((28, y_table, DOC_WIDTH - 28, y_table + 26), fill=(225, 232, 242), outline=(140, 150, 165))
    draw.text((36, y_table + 6), "Description", fill=(20, 20, 20), font=f_bold)
    draw.text((280, y_table + 6), "Qte", fill=(20, 20, 20), font=f_bold)
    draw.text((340, y_table + 6), "PU (DH)", fill=(20, 20, 20), font=f_bold)
    draw.text((420, y_table + 6), "Total", fill=(20, 20, 20), font=f_bold)

    total_ht = 0
    chosen_items = rng.sample(ITEMS, 4)
    row_boxes = []
    for idx, item in enumerate(chosen_items):
        ry = y_table + 26 + idx * 32
        qty = rng.randint(1, 5)
        pu = rng.choice([450, 800, 1200, 1500, 2400, 3200])
        line_tot = qty * pu
        total_ht += line_tot
        draw.rectangle((28, ry, DOC_WIDTH - 28, ry + 32), outline=(180, 185, 195))
        draw.text((36, ry + 9), item, fill=(30, 30, 30), font=f_reg)
        draw.text((286, ry + 9), str(qty), fill=(30, 30, 30), font=f_reg)
        draw.text((342, ry + 9), f"{pu}", fill=(30, 30, 30), font=f_reg)
        draw.text((420, ry + 9), f"{line_tot}", fill=(30, 30, 30), font=f_reg)
        row_boxes.append((32, ry + 2, DOC_WIDTH - 32, ry + 30))

    tva = int(total_ht * 0.20)
    ttc = total_ht + tva

    # Totaux
    yt = y_table + 26 + 4 * 32 + 20
    draw.text((310, yt), f"Total HT  : {total_ht} DH", fill=(30, 30, 30), font=f_reg)
    draw.text((310, yt + 22), f"TVA (20%) : {tva} DH", fill=(30, 30, 30), font=f_reg)
    draw.rectangle((302, yt + 44, DOC_WIDTH - 28, yt + 72), fill=(235, 240, 248), outline=(32, 64, 112))
    draw.text((310, yt + 50), f"Total TTC : {ttc} DH", fill=(20, 40, 90), font=f_bold)

    # Cachet & signature
    _draw_stamp(draw, 110, 415, "CERTIFIE", (175, 45, 45))
    _draw_signature(draw, 330, 425, rng)
    draw.text((330, 455), "Signature autorisee", fill=(90, 90, 90), font=f_small)

    # Définit les coordonnées (x1, y1, x2, y2) des zones cibles pour les futures falsifications
    regions = {
        "amount": (302, yt + 44, DOC_WIDTH - 28, yt + 72),
        "date": (355, 38, 485, 65),
        "stamp": (70, 375, 150, 455),
        "signature": (320, 405, 465, 452),
        "row": row_boxes[1],
        "empty": (40, 330, 240, 365),
    }
    return img, regions


def _render_certificate(rng: random.Random, np_rng: np.random.Generator) -> Tuple[Image.Image, Dict[str, Tuple[int, int, int, int]]]:
    """Génère une attestation / certificat synthétique."""
    img = Image.fromarray(_add_paper_texture(np_rng, DOC_WIDTH, DOC_HEIGHT))
    draw = ImageDraw.Draw(img)

    f_title = _get_font(22, bold=True)
    f_bold = _get_font(14, bold=True)
    f_reg = _get_font(13, bold=False)
    f_small = _get_font(10, bold=False)

    # Double bordure
    draw.rectangle((18, 18, DOC_WIDTH - 18, DOC_HEIGHT - 18), outline=(40, 70, 120), width=3)
    draw.rectangle((26, 26, DOC_WIDTH - 26, DOC_HEIGHT - 26), outline=(140, 160, 190), width=1)

    draw.text((105, 52), "ATTESTATION OFFICIELLE", fill=(30, 55, 105), font=f_title)
    draw.line((90, 86, DOC_WIDTH - 90, 86), fill=(40, 70, 120), width=2)

    person = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    cin = f"AB{rng.randint(100000, 999999)}"
    date_str = f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2026"
    ref_num = f"REF-{rng.randint(10000, 99999)}"

    draw.text((48, 125), f"Reference : {ref_num}", fill=(60, 60, 60), font=f_small)
    draw.text((48, 160), "Nous soussignes certifions par la presente que :", fill=(25, 25, 25), font=f_reg)
    draw.text((120, 200), f"M./Mme {person}", fill=(15, 35, 85), font=f_bold)
    draw.text((48, 240), f"Titulaire de la piece d'identite N° : {cin}", fill=(25, 25, 25), font=f_reg)
    draw.text((48, 275), "A valide avec succes l'ensemble des modules requis", fill=(25, 25, 25), font=f_reg)
    draw.text((48, 305), f"Fait a Rabat, le {date_str}.", fill=(25, 25, 25), font=f_reg)

    _draw_stamp(draw, 125, 405, "VALIDE", (35, 125, 65))
    _draw_signature(draw, 320, 405, rng)
    draw.text((320, 442), "Le Directeur", fill=(70, 70, 70), font=f_small)

    # Définit les coordonnées (x1, y1, x2, y2) des zones cibles pour les futures falsifications
    regions = {
        "amount": (115, 194, 340, 224),
        "date": (140, 300, 265, 326),
        "stamp": (85, 365, 165, 445),
        "signature": (312, 385, 455, 435),
        "row": (45, 235, 370, 262),
        "empty": (180, 340, 420, 370),
    }
    return img, regions


def _render_admin_form(rng: random.Random, np_rng: np.random.Generator) -> Tuple[Image.Image, Dict[str, Tuple[int, int, int, int]]]:
    """Génère un relevé / formulaire administratif synthétique."""
    img = Image.fromarray(_add_paper_texture(np_rng, DOC_WIDTH, DOC_HEIGHT))
    draw = ImageDraw.Draw(img)

    f_title = _get_font(18, bold=True)
    f_bold = _get_font(12, bold=True)
    f_reg = _get_font(12, bold=False)

    draw.rectangle((24, 24, DOC_WIDTH - 24, 68), fill=(235, 238, 242), outline=(80, 85, 95))
    draw.text((38, 37), "RELEVE ADMINISTRATIF / DOSSIER", fill=(25, 25, 35), font=f_title)

    fields = [
        ("Nom complet", f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"),
        ("N° Dossier", f"DOS-{rng.randint(10000, 99999)}"),
        ("Date emission", f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2026"),
        ("Montant alloue", f"{rng.randint(25, 180) * 100} DH"),
        ("Statut", rng.choice(["APPROUVE", "VERIFIE", "CONFORME"])),
    ]

    field_boxes = []
    for i, (k, v) in enumerate(fields):
        y = 95 + i * 48
        draw.rectangle((32, y, 210, y + 36), fill=(242, 244, 247), outline=(150, 155, 165))
        draw.rectangle((210, y, DOC_WIDTH - 32, y + 36), outline=(150, 155, 165))
        draw.text((42, y + 10), k, fill=(40, 40, 40), font=f_bold)
        draw.text((224, y + 10), v, fill=(15, 25, 55), font=f_reg)
        field_boxes.append((215, y + 3, DOC_WIDTH - 36, y + 33))

    # Code-barres simulé
    bx = 40
    for _ in range(38):
        w = rng.choice([2, 3, 5])
        draw.rectangle((bx, 375, bx + w, 430), fill=(25, 25, 25))
        bx += w + rng.choice([2, 4])

    _draw_stamp(draw, 395, 405, "ORIGINAL", (45, 75, 155))

    # Définit les coordonnées (x1, y1, x2, y2) des zones cibles pour les futures falsifications
    regions = {
        "amount": field_boxes[3],
        "date": field_boxes[2],
        "stamp": (355, 365, 435, 445),
        "signature": (355, 365, 435, 445),
        "row": field_boxes[1],
        "empty": (220, 345, 340, 375),
    }
    return img, regions


def _render_diploma(rng: random.Random, np_rng: np.random.Generator) -> Tuple[Image.Image, Dict[str, Tuple[int, int, int, int]]]:
    """Génère un diplôme officiel synthétique (bordures ornées, sceau, mentions, signatures)."""
    img = Image.fromarray(_add_paper_texture(np_rng, DOC_WIDTH, DOC_HEIGHT))
    draw = ImageDraw.Draw(img)

    f_header = _get_font(15, bold=True)
    f_title = _get_font(23, bold=True)
    f_bold = _get_font(14, bold=True)
    f_reg = _get_font(12, bold=False)
    f_small = _get_font(10, bold=False)

    # Bordures officielles dorées / bleu marine
    draw.rectangle((14, 14, DOC_WIDTH - 14, DOC_HEIGHT - 14), outline=(28, 52, 94), width=4)
    draw.rectangle((22, 22, DOC_WIDTH - 22, DOC_HEIGHT - 22), outline=(178, 142, 58), width=2)

    draw.text((118, 42), "MINISTERE DE L'ENSEIGNEMENT SUPERIEUR", fill=(45, 55, 75), font=f_small)
    draw.text((130, 62), "UNIVERSITE NATIONALE - DIPLOME", fill=(28, 52, 94), font=f_header)
    draw.line((70, 90, DOC_WIDTH - 70, 90), fill=(178, 142, 58), width=2)

    draw.text((130, 108), "DIPLOME DE MASTER", fill=(20, 42, 85), font=f_title)

    person = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    mention = rng.choice(["Tres Bien", "Bien", "Assez Bien"])
    date_str = f"{rng.randint(1, 28):02d}/{rng.randint(6, 7):02d}/2026"
    num_dip = f"DIP-2026-{rng.randint(10000, 99999)}"

    draw.text((52, 160), "Le President de l'Universite certifie que :", fill=(30, 30, 30), font=f_reg)
    draw.text((135, 195), f"M./Mme {person}", fill=(15, 35, 85), font=f_bold)
    draw.text((52, 235), "A satisfait aux epreuves du Master Intelligence Artificielle", fill=(30, 30, 30), font=f_reg)
    draw.text((52, 265), f"Delivre avec la mention : {mention}", fill=(25, 25, 25), font=f_bold)
    draw.text((52, 298), f"Fait le {date_str}  |  N° Enregistrement : {num_dip}", fill=(55, 55, 55), font=f_small)

    _draw_stamp(draw, 115, 405, "OFFICIEL", (165, 40, 40))
    _draw_signature(draw, 315, 400, rng)
    draw.text((315, 438), "Le Doyen / President", fill=(70, 70, 70), font=f_small)

    # Définit les coordonnées (x1, y1, x2, y2) des zones cibles pour les futures falsifications
    regions = {
        "amount": (50, 260, 340, 288),
        "date": (80, 294, 210, 316),
        "stamp": (75, 365, 155, 445),
        "signature": (308, 382, 455, 430),
        "row": (130, 190, 360, 222),
        "empty": (190, 338, 380, 368),
    }
    return img, regions


def _render_cv(rng: random.Random, np_rng: np.random.Generator) -> Tuple[Image.Image, Dict[str, Tuple[int, int, int, int]]]:
    """Génère un CV synthétique (colonne latérale, photo, expériences, formation, compétences)."""
    img = Image.fromarray(_add_paper_texture(np_rng, DOC_WIDTH, DOC_HEIGHT))
    draw = ImageDraw.Draw(img)

    f_name = _get_font(18, bold=True)
    f_section = _get_font(13, bold=True)
    f_bold = _get_font(11, bold=True)
    f_small = _get_font(9, bold=False)

    # Palette de couleur aléatoire pour la colonne latérale du CV
    accent = rng.choice([(32, 58, 96), (42, 82, 72), (65, 52, 92), (45, 55, 65)])
    draw.rectangle((0, 0, 165, DOC_HEIGHT), fill=accent)

    # Avatar / photo de profil simulée
    draw.ellipse((42, 26, 122, 106), fill=(220, 225, 232), outline=(255, 255, 255), width=2)
    draw.ellipse((67, 42, 97, 72), fill=(150, 160, 175))
    draw.chord((52, 74, 112, 112), start=180, end=360, fill=(150, 160, 175))

    person = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    role = rng.choice(["Ingenieur IA & Data", "Developpeur Full-Stack", "Analyste Cybersecurite", "Chef de Projet IT"])
    skills = rng.sample(["Python", "PyTorch", "SQL", "Docker", "Machine Learning", "React", "Git", "Linux"], 5)

    # Colonne gauche : Contact & Compétences
    draw.text((16, 128), "CONTACT", fill=(235, 240, 250), font=f_bold)
    draw.line((16, 144, 148, 144), fill=(180, 195, 215), width=1)
    draw.text((16, 152), f"Tel: +212 6{rng.randint(10,99)} {rng.randint(100,999)} {rng.randint(10,99)}", fill=(220, 228, 238), font=f_small)
    draw.text((16, 168), f"{person.lower().replace(' ', '.')}@mail.com", fill=(220, 228, 238), font=f_small)
    draw.text((16, 184), "Rabat / Casablanca", fill=(220, 228, 238), font=f_small)

    draw.text((16, 220), "COMPETENCES", fill=(235, 240, 250), font=f_bold)
    draw.line((16, 236, 148, 236), fill=(180, 195, 215), width=1)
    for idx, sk in enumerate(skills):
        sy = 248 + idx * 28
        draw.text((16, sy), f"- {sk}", fill=(235, 240, 248), font=f_small)
        draw.rectangle((16, sy + 13, 145, sy + 18), fill=(80, 95, 115))
        draw.rectangle((16, sy + 13, rng.randint(90, 142), sy + 18), fill=(215, 225, 240))

    # Colonne droite : En-tête, Expériences & Formation
    draw.text((185, 30), person.upper(), fill=(20, 35, 65), font=f_name)
    draw.text((185, 55), role, fill=accent, font=f_bold)
    draw.line((185, 76, DOC_WIDTH - 20, 76), fill=accent, width=2)

    draw.text((185, 92), "EXPERIENCES PROFESSIONNELLES", fill=accent, font=f_section)
    exp1_co = rng.choice(COMPANIES)
    exp2_co = rng.choice(COMPANIES)
    draw.text((185, 116), f"2024 - 2026 | {exp1_co}", fill=(25, 25, 25), font=f_bold)
    draw.text((185, 132), "- Conception de modeles predictifs et pipelines NLP", fill=(55, 55, 55), font=f_small)
    draw.text((185, 146), "- Deploiement d'API et automatisation de tests", fill=(55, 55, 55), font=f_small)

    draw.text((185, 174), f"2022 - 2024 | {exp2_co}", fill=(25, 25, 25), font=f_bold)
    draw.text((185, 190), "- Analyse de donnees et tableaux de bord decisionnels", fill=(55, 55, 55), font=f_small)
    draw.text((185, 204), "- Collaboration agile et revue de code", fill=(55, 55, 55), font=f_small)

    draw.text((185, 240), "FORMATION", fill=accent, font=f_section)
    draw.line((185, 258, DOC_WIDTH - 20, 258), fill=(180, 185, 195), width=1)
    draw.text((185, 268), "2021 - 2023 | Master Intelligence Artificielle", fill=(25, 25, 25), font=f_bold)
    draw.text((185, 284), "Universite Nationale des Sciences", fill=(55, 55, 55), font=f_small)
    draw.text((185, 308), "2018 - 2021 | Licence Informatique", fill=(25, 25, 25), font=f_bold)
    draw.text((185, 324), "Faculte des Sciences et Techniques", fill=(55, 55, 55), font=f_small)

    draw.text((185, 362), "LANGUES", fill=accent, font=f_section)
    draw.line((185, 380, DOC_WIDTH - 20, 380), fill=(180, 185, 195), width=1)
    draw.text((185, 390), "Francais (Courant)  |  Anglais (Technique)  |  Arabe (Natif)", fill=(45, 45, 45), font=f_small)

    # Zones cibles pour les falsifications sur CV
    regions = {
        "amount": (182, 264, 440, 286),
        "date": (182, 112, 345, 132),
        "stamp": (40, 24, 125, 108),
        "signature": (185, 386, 460, 412),
        "row": (182, 170, 380, 192),
        "empty": (210, 425, 410, 465),
    }
    return img, regions


def _simulate_scan(img: Image.Image, rng: random.Random, np_rng: np.random.Generator) -> Image.Image:
    """Simule une numérisation ou photo (rotation, éclairage, bruit capteur, compression JPEG)."""
    angle = rng.uniform(-1.2, 1.2)
    bg_color = (242, 242, 242)
    rotated = img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=bg_color)
    arr = np.array(rotated, dtype=np.float32)
    # Variation d'éclairage / contraste (simule photo smartphone / scan)
    alpha = rng.uniform(0.92, 1.06)
    beta = rng.uniform(-8.0, 8.0)
    arr = arr * alpha + beta
    arr += np_rng.normal(0, 1.8, arr.shape).astype(np.float32)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    scanned = Image.fromarray(arr)
    buf = io.BytesIO()
    scanned.save(buf, format="JPEG", quality=rng.randint(72, 93))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _apply_tampering(
    orig_img: Image.Image,
    regions: Dict[str, Tuple[int, int, int, int]],
    tamper_type: str,
    rng: random.Random,
    np_rng: np.random.Generator,
    apply_jpeg_pass: bool = True,
    jpeg_quality: int = 82,
) -> Tuple[Image.Image, np.ndarray]:
    """Applique une falsification artificielle et retourne l'image + masque binaire."""
    forged = orig_img.copy()
    mask = np.zeros((DOC_HEIGHT, DOC_WIDTH), dtype=np.uint8)
    draw = ImageDraw.Draw(forged)

    # Récupère les coordonnées du champ cible et le recouvre avec un texte différent
    if tamper_type == "text_modification":
        x1, y1, x2, y2 = regions["amount"]
        # Échantillonne la couleur locale du fond et réécrit un faux montant/texte
        arr = np.array(forged)
        bg = tuple(int(c) for c in np.median(arr[y1:y2, x1:x2], axis=(0, 1)))
        draw.rectangle((x1 + 2, y1 + 2, x2 - 2, y2 - 2), fill=bg)
        fake_font = _get_font(13, bold=True)
        fake_text = rng.choice(["99990 DH", "12/12/2029", "95000 DH", "M. X. Inconnu"])
        draw.text((x1 + 8, y1 + 6), fake_text, fill=(10, 10, 10), font=fake_font)
        mask[y1:y2, x1:x2] = 255

    # Copier-coller d'une zone du document sur une autre zone (splicing / copy-move)
    elif tamper_type == "region_replacement":
        sx1, sy1, sx2, sy2 = regions["row"]
        tx1, ty1, tx2, ty2 = regions["date"]
        w = min(sx2 - sx1, tx2 - tx1, 140)
        h = min(sy2 - sy1, ty2 - ty1, 28)
        patch = forged.crop((sx1, sy1, sx1 + w, sy1 + h))
        # Légère modification de luminosité lors du copier-coller
        patch_arr = np.clip(np.array(patch, dtype=np.float32) * rng.uniform(0.95, 1.05), 0, 255).astype(np.uint8)
        forged.paste(Image.fromarray(patch_arr), (tx1, ty1))
        mask[ty1 : ty1 + h, tx1 : tx1 + w] = 255

    # Ajout d'un faux tampon rouge sur une zone initialement vide
    elif tamper_type == "element_addition":
        ex1, ey1, ex2, ey2 = regions["empty"]
        cx = (ex1 + ex2) // 2
        cy = (ey1 + ey2) // 2
        _draw_stamp(draw, cx, cy, rng.choice(["PAYE", "URGENT", "MODIFIE"]), (185, 30, 30))
        mask[max(0, cy - 36) : min(DOC_HEIGHT, cy + 36), max(0, cx - 36) : min(DOC_WIDTH, cx + 36)] = 255

    # Effacement d'un élément (tampon) par remplissage médian + léger flou gaussien
    elif tamper_type == "element_removal":
        x1, y1, x2, y2 = regions["stamp"]
        arr = np.array(forged)
        # Remplace la zone par un patch papier flouté (effacement)
        patch = arr[max(0, y1 - 10) : min(DOC_HEIGHT, y2 + 10), max(0, x1 - 10) : min(DOC_WIDTH, x2 + 10)]
        median_col = np.median(patch, axis=(0, 1)).astype(np.uint8)
        clean_patch = np.full((y2 - y1, x2 - x1, 3), median_col, dtype=np.uint8)
        clean_patch = np.clip(clean_patch.astype(np.float32) + np_rng.normal(0, 1.0, clean_patch.shape), 0, 255).astype(np.uint8)
        forged.paste(Image.fromarray(clean_patch), (x1, y1))
        forged_part = forged.crop((x1 - 4, y1 - 4, x2 + 4, y2 + 4)).filter(ImageFilter.GaussianBlur(radius=0.8))
        forged.paste(forged_part, (x1 - 4, y1 - 4))
        mask[y1:y2, x1:x2] = 255

    # Re-compression JPEG symétrique (identique à celle de l'original) si la paire est en JPEG
    if apply_jpeg_pass:
        buf = io.BytesIO()
        forged.save(buf, format="JPEG", quality=jpeg_quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB"), mask
    return forged, mask


def _box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """Calcule l'IoU entre deux boîtes (x1, y1, x2, y2) pour éviter le chevauchement."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(1, area_a + area_b - inter)


def _rank_windows_by_energy(
    energy: np.ndarray,
    box_w: int,
    box_h: int,
    step: int = 24,
    margin: int = 16,
    descending: bool = True,
) -> List[Tuple[float, Tuple[int, int, int, int]]]:
    """Classe des fenêtres candidates selon leur densité de contours/texte (Sobel)."""
    h, w = energy.shape
    candidates: List[Tuple[float, Tuple[int, int, int, int]]] = []
    # Image intégrale pour évaluer chaque fenêtre en O(1)
    integral = cv2.integral(energy)
    for y1 in range(margin, max(margin + 1, h - margin - box_h + 1), step):
        y2 = y1 + box_h
        for x1 in range(margin, max(margin + 1, w - margin - box_w + 1), step):
            x2 = x1 + box_w
            s = integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]
            score = float(s / (box_w * box_h))
            candidates.append((score, (x1, y1, x2, y2)))
    candidates.sort(key=lambda item: item[0], reverse=descending)
    return candidates


def _pick_distinct_boxes(
    ranked: List[Tuple[float, Tuple[int, int, int, int]]],
    count: int,
    rng: random.Random,
    pool_size: int = 20,
    max_iou: float = 0.2,
    exclude: List[Tuple[int, int, int, int]] | None = None,
) -> List[Tuple[int, int, int, int]]:
    """Choisit aléatoirement `count` boîtes parmi les meilleures sans fort chevauchement."""
    pool = [box for _, box in ranked[: min(pool_size, len(ranked))]]
    rng.shuffle(pool)
    chosen: List[Tuple[int, int, int, int]] = []
    blocked = list(exclude) if exclude else []
    for box in pool:
        if all(_box_iou(box, b) <= max_iou for b in blocked):
            chosen.append(box)
            blocked.append(box)
            if len(chosen) == count:
                return chosen
    # Complète si le document est très dense ou petit
    for _, box in ranked:
        if box not in chosen:
            chosen.append(box)
            if len(chosen) == count:
                break
    return chosen


def _detect_real_regions(img: Image.Image, rng: random.Random) -> Dict[str, Tuple[int, int, int, int]]:
    """Détecte dynamiquement des zones avec contenu (texte/logo) et une zone vide sur un document réel."""
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    # Gradient de Sobel : insensible à la couleur du fond (marche sur texte noir/blanc ou coloré)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    energy = np.hypot(gx, gy)

    # 3 zones horizontales contenant du contenu réel (montant, date, ligne source)
    text_ranked = _rank_windows_by_energy(energy, box_w=150, box_h=30, step=20, margin=16, descending=True)
    text_boxes = _pick_distinct_boxes(text_ranked, count=3, rng=rng, pool_size=24, max_iou=0.15)
    amount_box, date_box, row_box = text_boxes

    # 2 zones carrées denses pour la suppression d'élément (tampon/logo/signature)
    stamp_ranked = _rank_windows_by_energy(energy, box_w=84, box_h=84, step=24, margin=16, descending=True)
    stamp_boxes = _pick_distinct_boxes(
        stamp_ranked, count=2, rng=rng, pool_size=18, max_iou=0.2, exclude=text_boxes
    )
    stamp_box, signature_box = stamp_boxes

    # 1 zone calme/peu chargée pour l'ajout d'un faux tampon
    empty_ranked = _rank_windows_by_energy(energy, box_w=92, box_h=92, step=24, margin=16, descending=False)
    empty_box = _pick_distinct_boxes(
        empty_ranked, count=1, rng=rng, pool_size=20, max_iou=0.1, exclude=text_boxes + stamp_boxes
    )[0]

    return {
        "amount": amount_box,
        "date": date_box,
        "stamp": stamp_box,
        "signature": signature_box,
        "row": row_box,
        "empty": empty_box,
    }


def generate_dataset(num_originals: int = NUM_ORIGINALS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Génère la base complète de documents originaux et falsifiés."""
    ensure_dirs()
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    renderers = [
        ("facture", _render_invoice),
        ("attestation", _render_certificate),
        ("formulaire", _render_admin_form),
        ("diplome", _render_diploma),
        ("cv", _render_cv),
    ]

    # Collecte d'éventuels documents réels locaux dans data/real_originals/
    real_files: List[Path] = []
    if REAL_ORIGINALS_DIR.exists():
        real_files = sorted(
            [p for p in REAL_ORIGINALS_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        )
    # Chaque document réel génère 12 variantes (train/val/test) en restant dans la plage 200-300 images
    variants_per_real = 12
    n_real_variants = variants_per_real * len(real_files)
    n_synth = max(90, num_originals - n_real_variants)
    total_pairs = n_synth + n_real_variants

    # Découpage par document source (évite toute fuite entre train/val/test)
    # 1. Documents synthétiques : chaque paire (doc_id) est un groupe indépendant (70/15/15)
    synth_ids = list(range(n_synth))
    rng.shuffle(synth_ids)
    n_synth_train = int(0.70 * n_synth)
    n_synth_val = int(0.15 * n_synth)
    split_map: Dict[int, str] = {}
    group_map: Dict[int, str] = {}
    for idx, d_id in enumerate(synth_ids):
        if idx < n_synth_train:
            split_map[d_id] = "train"
        elif idx < n_synth_train + n_synth_val:
            split_map[d_id] = "val"
        else:
            split_map[d_id] = "test"
        group_map[d_id] = f"synth_{d_id:03d}"

    # 2. Documents réels : toutes les variantes d'un même fichier source restent dans le même split
    n_real = len(real_files)
    if n_real > 0:
        real_indices = list(range(n_real))
        rng.shuffle(real_indices)
        if n_real == 1:
            real_split_by_idx = {real_indices[0]: "train"}
            print("[Dataset] Attention : 1 seul document réel trouvé -> placé en train (ajoutez >=3 documents pour couvrir train/val/test sans fuite).")
        elif n_real == 2:
            real_split_by_idx = {real_indices[0]: "train", real_indices[1]: "test"}
            print("[Dataset] Note : 2 documents réels trouvés -> 1 en train, 1 en test (aucune fuite entre splits).")
        else:
            n_real_val = max(1, round(0.15 * n_real))
            n_real_test = max(1, round(0.15 * n_real))
            n_real_train = n_real - n_real_val - n_real_test
            real_split_by_idx = {}
            for pos, r_idx in enumerate(real_indices):
                if pos < n_real_train:
                    real_split_by_idx[r_idx] = "train"
                elif pos < n_real_train + n_real_val:
                    real_split_by_idx[r_idx] = "val"
                else:
                    real_split_by_idx[r_idx] = "test"

        for r_idx in range(n_real):
            r_split = real_split_by_idx[r_idx]
            r_group = f"real_{r_idx:02d}_{real_files[r_idx].stem}"
            for v in range(variants_per_real):
                d_id = n_synth + r_idx * variants_per_real + v
                split_map[d_id] = r_split
                group_map[d_id] = r_group

    # Nettoie les anciens fichiers générés pour éviter tout mélange .jpg / .png périmé
    for folder in (ORIGINAL_DIR, FORGED_DIR, MASKS_DIR):
        for old_file in folder.glob("doc_*"):
            if old_file.is_file():
                old_file.unlink()

    records: List[Dict[str, object]] = []
    for doc_id in range(total_pairs):
        # Mélange symétrique : ~35% documents numériques nets, ~65% numérisés/scannés
        is_digital = rng.random() < 0.35
        if doc_id < n_synth:
            doc_type, renderer = renderers[doc_id % len(renderers)]
            raw_img, regions = renderer(rng, np_rng)
            orig_img = raw_img if is_digital else _simulate_scan(raw_img, rng, np_rng)
            acquisition = "digital" if is_digital else "scanned"
        else:
            variant_num = doc_id - n_synth
            real_idx = variant_num // variants_per_real
            doc_type = "document_officiel_reel"
            base_real = Image.open(real_files[real_idx]).convert("RGB").resize((DOC_WIDTH, DOC_HEIGHT), Image.Resampling.LANCZOS)
            # Garde des variantes nettes (non pivotées) + des variantes légèrement numérisées
            if variant_num % 2 == 0:
                orig_img = base_real
                acquisition = "digital"
                is_digital = True
            else:
                orig_img = _simulate_scan(base_real, rng, np_rng)
                acquisition = "scanned"
                is_digital = False
            # Détecte dynamiquement les zones de contenu (texte/logo) et une zone vide du document réel
            regions = _detect_real_regions(orig_img, rng)

        # Format identique pour l'original et le falsifié d'une même paire (aucun biais PNG vs JPEG)
        save_as_png = is_digital and (rng.random() < 0.70)
        ext = ".png" if save_as_png else ".jpg"
        inter_q = rng.randint(75, 90)
        final_q = rng.randint(78, 92)

        # Pipeline de sauvegarde 100% symétrique (élimine le biais de double compression globale)
        orig_to_save = orig_img
        if not save_as_png:
            buf_orig = io.BytesIO()
            orig_img.save(buf_orig, format="JPEG", quality=inter_q)
            buf_orig.seek(0)
            orig_to_save = Image.open(buf_orig).convert("RGB")

        orig_path = ORIGINAL_DIR / f"doc_{doc_id:03d}_orig{ext}"
        if save_as_png:
            orig_to_save.save(orig_path, format="PNG")
        else:
            orig_to_save.save(orig_path, format="JPEG", quality=final_q)

        tamper_type = TAMPER_TYPES[doc_id % len(TAMPER_TYPES)]
        forged_img, mask = _apply_tampering(
            orig_img,
            regions,
            tamper_type,
            rng,
            np_rng,
            apply_jpeg_pass=not save_as_png,
            jpeg_quality=inter_q,
        )

        forged_path = FORGED_DIR / f"doc_{doc_id:03d}_forged_{tamper_type}{ext}"
        if save_as_png:
            forged_img.save(forged_path, format="PNG")
        else:
            forged_img.save(forged_path, format="JPEG", quality=final_q)

        mask_path = MASKS_DIR / f"doc_{doc_id:03d}_mask.png"
        cv2.imwrite(str(mask_path), mask)

        split = split_map[doc_id]
        source_group = group_map[doc_id]
        file_fmt = "png" if save_as_png else "jpg"
        records.append(
            {
                "doc_id": doc_id,
                "source_group": source_group,
                "image_path": str(orig_path.relative_to(ORIGINAL_DIR.parent.parent)),
                "label": 0,
                "category": "original",
                "doc_type": doc_type,
                "tamper_type": "none",
                "acquisition": acquisition,
                "format": file_fmt,
                "mask_path": "",
                "split": split,
            }
        )
        records.append(
            {
                "doc_id": doc_id,
                "source_group": source_group,
                "image_path": str(forged_path.relative_to(FORGED_DIR.parent.parent)),
                "label": 1,
                "category": "forged",
                "doc_type": doc_type,
                "tamper_type": tamper_type,
                "acquisition": acquisition,
                "format": file_fmt,
                "mask_path": str(mask_path.relative_to(MASKS_DIR.parent.parent)),
                "split": split,
            }
        )

    df = pd.DataFrame(records)
    df.to_csv(METADATA_PATH, index=False)
    print(f"[Dataset] Généré {len(df)} images ({total_pairs} originaux, {total_pairs} falsifiés) -> {METADATA_PATH}")
    return df


if __name__ == "__main__":
    generate_dataset()

"""Migre les anciens enregistrements vers la nouvelle arborescence DE / Type / Nom / Numéro.

Avant cette évolution, un produit était rangé directement sous data/recordings/<nom>_<numéro>/.
Ce script déplace chaque produit ainsi trouvé vers data/recordings/<DE>/<type>/<nom>/<numéro>/ et
ajoute son n° de DE dans product.json.

Tous les produits déjà enregistrés sont des demandes d'essai 2026 (DE 26) : voir DE_PAR_DEFAUT
ci-dessous si ce n'est plus le cas pour toi.

Lancement : python migrer_arborescence.py [dossier_recordings]
(dossier_recordings par défaut : data/recordings)

Le script est sans danger à relancer plusieurs fois : un produit déjà migré (ou déjà dans le bon
format) est simplement ignoré.
"""

import json
import shutil
import sys
from pathlib import Path

DE_PAR_DEFAUT = "26"
TYPES_VALIDES = {"KT", "LT"}


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name.strip()) or "produit"


def migrer(base_dir: str = "data/recordings", de_par_defaut: str = DE_PAR_DEFAUT) -> None:
    root = Path(base_dir)
    if not root.is_dir():
        print(f"Dossier introuvable : {root.resolve()}")
        return

    migres = []
    ignores = []

    # Un dossier à migrer est un ANCIEN produit : il contient product.json directement
    # (data/recordings/<nom>_<numero>/product.json), contrairement à un dossier DE déjà migré
    # (data/recordings/26/KT/...) qui ne contient que des sous-dossiers.
    anciens = sorted(p for p in root.iterdir() if p.is_dir() and (p / "product.json").is_file())

    if not anciens:
        print("Rien à migrer (aucun ancien dossier produit trouvé).")
        return

    for ancien in anciens:
        product_json = ancien / "product.json"
        metadata = json.loads(product_json.read_text(encoding="utf-8"))

        type_test = (metadata.get("type_test") or "").strip().upper()
        nom = metadata.get("nom") or ancien.name
        numero = metadata.get("numero") or ""

        if type_test not in TYPES_VALIDES:
            ignores.append((ancien, f"type de test inconnu ({type_test or 'vide'}), à migrer à la main"))
            continue
        if not numero:
            ignores.append((ancien, "numéro vide, à migrer à la main"))
            continue

        de = (metadata.get("de") or de_par_defaut).strip()
        cible = root / _safe(de) / _safe(type_test) / _safe(nom) / _safe(numero)

        if cible.exists():
            ignores.append((ancien, f"cible déjà existante : {cible.relative_to(root)}"))
            continue

        cible.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(ancien), str(cible))

        metadata["de"] = de
        (cible / "product.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        migres.append((ancien.name, cible.relative_to(root).as_posix()))

    print(f"{len(migres)} produit(s) migré(s) :")
    for avant, apres in migres:
        print(f"  {avant}  ->  {apres}")

    if ignores:
        print(f"\n{len(ignores)} produit(s) ignoré(s) (à traiter à la main) :")
        for dossier, raison in ignores:
            print(f"  {dossier.name} : {raison}")


if __name__ == "__main__":
    dossier = sys.argv[1] if len(sys.argv) > 1 else "data/recordings"
    migrer(dossier)

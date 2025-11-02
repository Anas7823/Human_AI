# PyTorch GAN pour la Génération de Visages (CelebA)

Ce projet implémente un Réseau Antagoniste Génératif (GAN) en PyTorch pour générer des images de visages réalistes. L'architecture s'inspire de DCGAN (Deep Convolutional GAN) tout en intégrant une couche de Self-Attention, similaire à SAGAN (Self-Attention Generative Adversarial Networks), pour améliorer la qualité et la cohérence des images générées.

L'entraînement est effectué (ou prévu) sur le dataset CelebA : https://www.kaggle.com/datasets/jessicali9530/celeba-dataset

## Fonctionnalités Principales ✨

* Génération d'images de visages en résolution 64x64.
* Architecture basée sur DCGAN avec des convolutions transposées (Générateur) et des convolutions (Discriminateur).
* Intégration d'une couche **Self-Attention** dans le Générateur et le Discriminateur pour la capture des dépendances spatiales à longue portée.
* Implémentation en **PyTorch** avec utilisation de `torchvision` pour le chargement et la transformation des données.
* Optimisé pour l'entraînement sur **GPU NVIDIA** via CUDA.
* Visualisation de la progression de l'entraînement par sauvegarde d'images générées à chaque époque.
* Sauvegarde de **checkpoints** réguliers et des modèles finaux (`.pth`).

---

## Prérequis et Installation 🛠️

* Python 3.11 (ou supérieur)
* PyTorch (avec support CUDA si entraînement GPU)
* Torchvision
* NumPy
* Matplotlib
* IPython (pour l'affichage dans le notebook)

**Étapes d'installation :**

1.  **Créer un environnement virtuel** (recommandé) :
    ```bash
    python -m venv .venv
    # Sur Linux/macOS
    source .venv/bin/activate
    # Sur Windows
    .\.venv\Scripts\activate
    ```
2.  **Installer les dépendances** (adaptez `cu121` à votre version de CUDA si nécessaire) :
    ```bash
    pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)
    pip install matplotlib numpy ipython
    ```

---

## Dataset 🖼️

* Le dataset **CelebA** est nécessaire pour l'entraînement.

---

## Utilisation 🚀

1.  Ouvrez le notebook `GAN_Pytorch.ipynb` dans un environnement compatible (Jupyter Lab, VS Code avec l'extension Python/Jupyter, Google Colab...).
2.  Assurez-vous que le kernel/interpréteur sélectionné est bien celui de votre environnement virtuel où les dépendances sont installées.
3.  Vérifiez que la variable `DATA_DIR` pointe vers votre dataset CelebA.
4.  Exécutez les cellules.
5.  Les paramètres principaux (`IMAGE_SIZE`, `BATCH_SIZE`, `LATENT_DIM`, `EPOCHS`, `LR`, `BETA1`) peuvent être ajustés dans la cellule "Paramètres du modèle". Attention à la VRAM disponible si vous augmentez `BATCH_SIZE` ou `IMAGE_SIZE`.

---

## Choix Architecturaux et Techniques 🧠

### 1. Architecture Générale (DCGAN)

* **Générateur (G) :**
    * Prend en entrée un vecteur de bruit aléatoire (`LATENT_DIM=100`) issu d'une distribution normale.
    * Utilise une couche `Linear` initiale suivie de `BatchNorm1d` et `LeakyReLU` pour projeter et remodeler le bruit en une feature map spatiale (ici 1024x4x4).
    * Enchaîne des blocs `ConvTranspose2d` (convolution transposée, parfois appelée déconvolution) avec `stride=2` et `padding=1` pour **doubler progressivement la taille spatiale** (4x4 -> 8x8 -> 16x16 -> 32x32 -> 64x64).
    * Utilise `BatchNorm2d` après les convolutions transposées (sauf la dernière) pour stabiliser l'entraînement et `LeakyReLU(0.2)` comme fonction d'activation, choix courants dans les DCGANs.
    * La sortie utilise une activation `Tanh` pour mapper les valeurs dans l'intervalle [-1, 1], correspondant à la normalisation des images d'entraînement.
* **Discriminateur (D) :**
    * Prend en entrée une image (réelle ou générée) de taille 64x64x3.
    * Architecture globalement **miroir** du générateur : utilise des couches `Conv2d` avec `stride=2` et `padding=1` pour **réduire progressivement la taille spatiale** (64x64 -> 32x32 -> ... -> 4x4).
    * Utilise `LeakyReLU(0.2)` (évite les problèmes de "dying ReLU") et `BatchNorm2d` (sauf première couche conv et dernière couche). Du `Dropout` est ajouté pour la régularisation.
    * La dernière couche de convolution (`kernel_size=4, stride=1, padding=0`) réduit la feature map 4x4x1024 en 1x1x1.
    * Une activation `Sigmoid` finale produit une probabilité (entre 0 et 1) indiquant si l'image est considérée comme réelle ou fausse.
* **Initialisation des Poids :** La fonction `weights_init` initialise les poids des couches Conv et BatchNorm à partir d'une distribution normale (mean=0, std=0.02), comme recommandé dans le papier DCGAN pour stabiliser l'entraînement.

### 2. Couche Self-Attention

* **Motivation :** Les convolutions classiques ont un champ réceptif local. Pour générer des images cohérentes (ex: s'assurer que l'œil gauche correspond à l'œil droit), le modèle doit pouvoir modéliser des dépendances spatiales à **longue portée**. La Self-Attention (inspirée de SAGAN) permet à chaque pixel (ou feature) de "regarder" tous les autres pour calculer sa propre valeur.
* **Implémentation :**
    * Intégrée dans G (après 32x32) et D (après 16x16), tailles où les features représentent un bon compromis entre détails et contexte global.
    * Utilise des convolutions 1x1 pour projeter l'entrée en `Query`, `Key`, et `Value`.
    * Calcule une **carte d'attention** par multiplication matricielle entre `Query` et `Key` (transposé), suivie d'un `Softmax`. Cette carte indique "l'importance" de chaque autre position pour la position actuelle.
    * Applique cette carte d'attention aux `Value` par multiplication matricielle.
    * Le résultat est combiné à l'entrée originale via une **connexion résiduelle** pondérée par un paramètre apprenable `gamma` (initialisé à 0 pour que le réseau apprenne d'abord les features locales).
* **Avantage :** Aide à améliorer la structure globale et les détails fins des images générées.

### 3. Entraînement

* **Optimiseur :** `Adam` est choisi car c'est un optimiseur adaptatif efficace, très utilisé pour les GANs. Les paramètres `lr=0.0002` et `beta1=0.5` sont des valeurs standards issues de la littérature GAN qui aident à stabiliser l'entraînement souvent instable de ces modèles.
* **Fonction de Perte :** `BCELoss` (Binary Cross-Entropy Loss) est la perte standard pour les GANs originaux. Le discriminateur minimise la somme des erreurs de classification des images réelles (vues comme 1) et fausses (vues comme 0). Le générateur minimise l'erreur du discriminateur lorsqu'il classe ses images fausses (en essayant de les faire passer pour 1).
* **Normalisation des Données :** Les images sont normalisées entre [-1, 1] (`transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))`). C'est crucial car la sortie `Tanh` du générateur est dans cette plage.
* **DataLoader :** L'utilisation de `num_workers > 0` permet de charger et préparer les batches de données en parallèle sur le CPU pendant que le GPU effectue les calculs, réduisant les goulots d'étranglement. `pin_memory=True` (si CUDA) accélère le transfert CPU -> GPU.
* **Boucle d'entraînement GAN :** Suit la procédure standard : mise à jour du Discriminateur (sur un batch réel puis un batch faux généré), puis mise à jour du Générateur (en essayant de tromper le Discriminateur mis à jour).

---

## Sorties Attendues 📊

* **Images Générées :** Des fichiers `.png` (grilles 4x4) sont sauvegardés dans le dossier `gan_images_pytorch/` à chaque époque, montrant l'évolution de la qualité des images produites par le générateur à partir du même vecteur de bruit fixe (`fixed_noise`).
* **Checkpoints :** Des fichiers `.pth` contenant l'état du générateur, du discriminateur et des optimiseurs sont sauvegardés dans `training_checkpoints_pytorch/` toutes les 10 époques (par défaut). Utile pour reprendre l'entraînement.
* **Modèles Finaux :** Les `state_dict` du générateur (`generator_final_celeba.pth`) et du discriminateur (`discriminator_final_celeba.pth`) sont sauvegardés à la fin de l'entraînement.
* **Courbe de Perte :** Un graphique `gan_pytorch_loss_curve.png` est généré à la fin, montrant l'évolution des pertes du générateur et du discriminateur au fil des itérations.

---

## Pistes d'Amélioration 💡

* **U-Net GAN :** Explorer l'utilisation d'une architecture de type **U-Net** pour le générateur. Les connexions skip pourraient améliorer la **cohérence spatiale** et la préservation des détails fins entre les différentes échelles.
* **Modèle de Diffusion :** Remplacer l'approche GAN par un **Modèle de Diffusion** (type DDPM ou DDIM). Ces modèles ont montré d'excellents résultats en génération d'images et une comparaison serait intéressante.
* **Conditionnement :** Introduire un **mécanisme de conditionnement** pour guider la génération. On pourrait conditionner sur des attributs présents dans CelebA (ex: genre, port de lunettes, sourire) en utilisant des étiquettes ou des embeddings.
* **Évaluation Avancée :** Implémenter une métrique d'évaluation quantitative plus robuste que l'inspection visuelle, comme le **score FID** (Fréchet Inception Distance), pour comparer objectivement la distribution des images générées à celle des images réelles.

---
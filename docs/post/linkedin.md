🤖 Les robots humanoïdes manquent de démonstrations. YouTube en contient des millions d'heures.
Comment transformer une vidéo monoculaire en données d'entraînement physiques sans « halluciner » la physique ?

Voici où en est **Praxis**, mon projet open source (MIT) de moteur *Video-to-Physical-Digital-Twin* :

Le problème : la téléopération (VR, ALOHA) ne passe pas à l'échelle, et entraîner directement sur des vidéos web se heurte à trois murs — des doigts qui traversent les objets en 3D, aucune information de masse/force, et l'écart entre une main humaine et une pince robotique.

Ce qui tourne aujourd'hui dans le dépôt (en local CPU et sur Google Colab GPU) :
🔹 Découpage automatique + 5 pré-contrôles d'entrée & 4 post-contrôles de sortie avec **Quarantaine** isolée
🔹 Reconstruction 3D bimanuelle **WiLoR GPU** + **TemporalHandLifterNet** entraîné sur 2 936 séquences DexYCB (`17,56 mm` MPJPE relatif sur 8 caméras jamais vues)
🔹 Segmentation **Grounded-SAM-2** + plugins 360° **Hunyuan3D / SF3D-TripoSR / TripoSG** + registre dynamique multi-objets (≤ 1 objet par main, cycle de vie, poids & dimensions via Gemini Vision / Google Lens / Web)
🔹 Couplage 6-DoF de prise (*Grasp-Coupled 6-DoF*), barrière SDF rigide sans étirement d'os (`0,00 mm` pénétration, `LH ∩ RH = ∅`), audit URDF et simulation physique **MuJoCo 3.x**
🔹 Export batch **Hugging Face LeRobot** (Parquet : 2 936 épisodes / 90 393 frames) + policy *Action Chunking* (`15,68 mm` erreur pas-1, `98,2 %` stabilité boucle fermée, `100 %` MuJoCo)
🔹 **Praxis Studio** (WebGL Three.js, superposition 2D/3D 1:1, retargeting Unitree H1 / Tesla Optimus / ALOHA / Franka), 68+ tests automatisés

En toute transparence sur ce qu'il reste à perfectionner : le suivi bimanuel des mains est déjà très solide sur des vidéos YouTube réelles, mais la reconstruction 3D multi-objets sur scènes denses (5–6 objets, unboxing, occultations fortes) et la validation MuJoCo des policies sur clips YouTube in-the-wild restent nos prochains chantiers actifs.

Retours, critiques et contributions bienvenus 👇
https://github.com/silveremartin-dev/Praxis

#Robotique #RobotsHumanoides #OpenSource #VisionParOrdinateur #DigitalTwin #MachineLearning #LeRobot #MuJoCo

<p align="center">
  <img src="docs/reading-papers-banner.png?v=2" width="100%" alt="Reading-Papers banner"/>
</p>

<h1 align="center">📚 Reading-Papers</h1>

<p align="center">
  <a href="#-study"><img src="https://img.shields.io/badge/Study-ff69b4.svg" alt="Study"/></a>
  <a href="#-deep-learning"><img src="https://img.shields.io/badge/Deep--Learning-9cf.svg" alt="Deep Learning"/></a>
  <a href="#-diffusion"><img src="https://img.shields.io/badge/Diffusion-blueviolet.svg" alt="Diffusion"/></a>
  <a href="#-llm"><img src="https://img.shields.io/badge/LLM-success.svg" alt="LLM"/></a>
  <a href="#-vlm"><img src="https://img.shields.io/badge/VLM-brightgreen.svg" alt="VLM"/></a>
  <a href="#-vlm-ocr"><img src="https://img.shields.io/badge/VLM--OCR-yellowgreen.svg" alt="VLM-OCR"/></a>
  <a href="#-ocr"><img src="https://img.shields.io/badge/OCR-yellow.svg" alt="OCR"/></a>
  <a href="#-3d"><img src="https://img.shields.io/badge/3D-red.svg" alt="3D"/></a>
  <a href="#-recommendation"><img src="https://img.shields.io/badge/Recommendation-lightgrey.svg" alt="Recommendation"/></a>
  <a href="#-forecasting"><img src="https://img.shields.io/badge/Forecasting-blue.svg" alt="Forecasting"/></a>
</p>

<p align="center">
  이 공간은 🎭 <b><a href="https://github.com/Pierrot-vision">Pierrot Universe</a></b> 안에 구현되어 있는 관련/참조 연구들과, 연구자가 관심 있는 분야의 연구들을 리뷰하는 공간입니다.
</p>

---

## 📰 News

- **2026-12-10** — 📂 `Study` 섹션 신설: [패션 코디에서 AUC란?](Study/auc_outfit.png) · [Flow Matching이란?](Study/flow_matching.png) · [FLUX.3의 PE·RoPE란?](Study/flux3_pe.png) · [DiT란?](Study/dit.png) 직접 그린 개념 정리 그림 4장 추가
- **2026-11-19** — [eDMD](Diffusion-Distillation/PAPER_eDMD.md) (Diffusion-Distillation) 리뷰 추가 — 끝점 분포 매칭 few-step 증류
- **2026-10-26** — [DiffusionOPD](Diffusion-Distillation/PAPER_DiffusionOPD.md) · [DanceOPD](Diffusion-Distillation/PAPER_DanceOPD.md) · [ArcFlow](Diffusion-Distillation/PAPER_ArcFlow.md) · [PVD](Diffusion-Distillation/PAPER_PVD.md) (Diffusion-Distillation) 리뷰 추가
- **2026-10-22** — [GroundAnything](VLM/PAPER_GroundAnything.md) (VLM) 리뷰 추가 — 블록 확산 grounding
- **2026-09-30** — [LocateAnything](VLM/PAPER_LocateAnything.md) (VLM, ECCV 2026) 리뷰 추가

---

## 📂 Study

> 논문 리뷰 중 나온 개념을 직접 그림으로 정리한 학습 노트.

| No | Title | Related | Figure | Updated |
|---|---|---|---|---|
| 4 | [DiT (Diffusion Transformer)란? — U-Net→Transformer 전환·patchify·adaLN-Zero·MMDiT (SD3·FLUX) 확장 한 장 정리](Study/dit.png) | Diffusion | [png](Study/dit.png) | 2026-12-10 |
| 3 | [FLUX.3의 위치 정보 (PE·RoPE)란? — 절대 PE→RoPE→4축 (t,h,w,l) 계보·회전 원리 한 장 정리](Study/flux3_pe.png) | Diffusion | [png](Study/flux3_pe.png) | 2026-12-10 |
| 2 | [Flow Matching이란? — CNF→DDPM→DDIM→FM 계보·선형 보간·marginal velocity 한 장 정리](Study/flow_matching.png) | Diffusion | [png](Study/flow_matching.png) | 2026-12-10 |
| 1 | [패션 코디(Outfit)에서 AUC란? — GT 쌍 비교·ROC·Mann-Whitney U 한 장 정리](Study/auc_outfit.png) | Recommendation (CSA-Net·TCOR) | [png](Study/auc_outfit.png) | 2026-12-10 |

## 📂 Deep Learning

| No | Title | Venue | Paper | Code | Updated |
|---|---|---|---|---|---|
| 1 | [OpenAI Astra and Looped Transformers](Deep-Learning/PAPER_Astra-Looped-Transformers.md) | Raschka Blog 2026 | [blog](https://sebastianraschka.com/blog/2026/openai-astra-looped-transformers.html) | - | 2026-09-04 |

## 📂 Diffusion

| No | Title | Venue | Paper | Code | Updated |
|---|---|---|---|---|---|
| 36 | [Learning Representations to Guide Pixel Diffusion Transformers](Diffusion/PAPER_RG.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2610.12978) | [github](https://github.com/Pan-Zihao/Representation-Guidance) | 2026-10-16 |
| 35 | [Qwen-Image-2.1](Diffusion/PAPER_Qwen-Image-2.1.md) | Blog 2026 | [blog](https://qwen.ai/blog?id=qwen-image-2.1) | [github](https://github.com/QwenLM/Qwen-Image-2.1) | 2026-09-30 |
| 34 | [LLaDA-Image: Building Strong Image Generators with Fully Open Training Recipes](Diffusion/PAPER_LLaDA-Image.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2609.03796) | [github](https://github.com/inclusionAI/LLaDA-Image) | 2026-09-08 |
| 33 | [Mage-Flow: A 4B Image Generation and Editing Stack with Mage-VAE](Diffusion/PAPER_Mage-Flow.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2607.19064) | [github](https://github.com/microsoft/Mage) | 2026-07-29 |
| 32 | [DAR: Rethinking Cross-Layer Information Routing in Diffusion Transformers](Diffusion/PAPER_DAR.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2605.20708) | - | 2026-07-15 |
| 31 | [SFD: Semantics Lead the Way — Harmonizing Semantic and Texture Modeling with Asynchronous Latent Diffusion](Diffusion/PAPER_SFD.md) | arXiv 2025 | [arxiv](https://arxiv.org/abs/2512.04926) | [project](https://yuemingpan.github.io/SFD.github.io/) | 2026-07-09 |
| 30 | [SeFi-Image: A Text-to-Image Foundation Model with Semantic-First Diffusion](Diffusion/PAPER_SeFi-Image.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2606.22568) | [github](https://github.com/jmliu206/SeFi-Image) | 2026-07-06 |
| 29 | [i1: A Recipe for Text-to-Image Diffusion from Public Materials](Diffusion/PAPER_i1.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2606.11289) | [github](https://github.com/zlab-princeton/i1) | 2026-06-19 |
| 28 | [Ovis-Image Technical Report](Diffusion/PAPER_Ovis-Image.md) | arXiv 2025 | [arxiv](https://arxiv.org/abs/2511.22982) | [github](https://github.com/AIDC-AI/Ovis-Image) | 2026-06-19 |
| 27 | [Query-Kontext: An Unified Multimodal Model for Image Generation and Editing](Diffusion/PAPER_Query-Kontext.md) | arXiv 2025 | [arxiv](https://arxiv.org/abs/2509.26641) | - | 2026-06-19 |
| 26 | [MiniT2I: A Minimalist Baseline for Text-to-Image Generation](Diffusion/PAPER_MiniT2I.md) | Blog 2026 | [blog](https://peppaking8.github.io/#/post/minit2i) | [github](https://github.com/Hope7Happiness/minit2i-torch) | 2026-06-18 |
| 24 | [TREAD: Token Routing for Efficient Architecture-agnostic Diffusion Training](Diffusion/PAPER_TREAD.md) | arXiv 2025 | [arxiv](https://arxiv.org/abs/2501.04765) | - | 2026-06-17 |
| 23 | [REPA: Representation Alignment for Generation](Diffusion/PAPER_REPA.md) | ICLR 2025 (Oral) | [arxiv](https://arxiv.org/abs/2410.06940) | [github](https://github.com/sihyun-yu/REPA) | 2026-06-17 |
| 22 | [EMA: Exponential Moving Average of Model Weights (Algorithm Reference)](Diffusion/PAPER_EMA.md) | Algorithm Ref | [ddpm](https://arxiv.org/abs/2006.11239) | - | 2026-06-16 |
| 21 | [LPIPS: The Unreasonable Effectiveness of Deep Features as a Perceptual Metric](Diffusion/PAPER_LPIPS.md) | CVPR 2018 | [arxiv](https://arxiv.org/abs/1801.03924) | [github](https://github.com/richzhang/PerceptualSimilarity) | 2026-06-16 |
| 20 | [PRX (Photoroom eXperimental) — Open-source T2I Research](Diffusion/PAPER_PRX.md) | HF Blog 2026 | [blog](https://huggingface.co/blog/Photoroom/prx-open-source-t2i-model) | [github](https://github.com/Photoroom/PRX) | 2026-06-12 |
| 19 | [DDT: Decoupled Diffusion Transformer](Diffusion/PAPER_DDT.md) | arXiv 2025 | [arxiv](https://arxiv.org/abs/2504.05741) | [github](https://github.com/MCG-NJU/DDT) | 2026-06-10 |
| 18 | [PixelDiT: Towards Pixel-Space Image Generation via Single-Stage Diffusion Transformer](Diffusion/PAPER_PixelDiT.md) | CVPR 2026 | [arxiv](https://arxiv.org/abs/2511.20645) | [github](https://github.com/NVlabs/PixelDiT) | 2026-06-10 |
| 17 | [Qwen-Image-2.0 Technical Report](Diffusion/PAPER_Qwen-Image-2.0.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2605.10730) | [github](https://github.com/QwenLM/Qwen-Image) | 2026-09-23 |
| 16 | [Qwen-Image Technical Report](Diffusion/PAPER_Qwen-Image.md) | arXiv 2025 | [arxiv](https://arxiv.org/abs/2508.02324) | [github](https://github.com/QwenLM/Qwen-Image) | 2026-07-23 |
| 15 | [Nucleus-Image: Sparse MoE for Image Generation](Diffusion/PAPER_Nucleus-Image.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2604.12163) | - | 2026-06-02 |
| 14 | [PiD: Fast and High-Resolution Latent Decoding with Pixel Diffusion](Diffusion/PAPER_PiD.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2605.23902) | [github](https://github.com/nv-tlabs/PiD) | 2026-06-19 |
| 13 | [Lumina-Image 2.0: A Unified and Efficient Image Generative Model](Diffusion/PAPER_Lumina-Image-2.0.md) | arXiv 2025 | [arxiv](https://arxiv.org/abs/2503.21758) | [github](https://github.com/Alpha-VLLM/Lumina-Image-2.0) | 2026-05-29 |
| 12 | [SANA 1.5: Efficient Scaling of Training-Time and Inference-Time Compute in Linear Diffusion Transformer](Diffusion/PAPER_SANA-1.5.md) | arXiv 2025 | [arxiv](https://arxiv.org/abs/2501.18427) | [github](https://github.com/NVlabs/Sana) | 2026-05-29 |
| 11 | [LongCat-Image: 6B Bilingual Efficient Image Generation Foundation Model](Diffusion/PAPER_LongCat-Image.md) | arXiv 2025 | [arxiv](https://arxiv.org/abs/2512.07584) | [github](https://github.com/meituan-longcat/LongCat-Image) | 2026-05-28 |
| 10 | [UniCustom: Unified Visual Conditioning for Multi-Reference Image Generation](Diffusion/PAPER_UniCustom.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2605.12088) | - | 2026-05-27 |
| 9 | [DreamLite: A Lightweight On-Device Unified Model for Image Generation and Editing](Diffusion/PAPER_DreamLite.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2603.28713) | [github](https://github.com/ByteVisionLab/DreamLite) | 2026-05-26 |
| 8 | [Asymmetric Flow Models](Diffusion/PAPER_AsymFlow.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2605.12964) | [github](https://github.com/Lakonik/LakonLab) | 2026-05-22 |
| 7 | [Lumina-Next: Making Lumina-T2X Stronger and Faster with Next-DiT](Diffusion/PAPER_Lumina-Next.md) | arXiv 2024 | [arxiv](https://arxiv.org/abs/2406.18583) | [github](https://github.com/Alpha-VLLM/Lumina-T2X) | 2026-05-29 |
| 6 | [Efficient Diffusion Training via Min-SNR Weighting Strategy](Diffusion/PAPER_Min-SNR.md) | ICCV 2023 | [arxiv](https://arxiv.org/abs/2303.09556) | [github](https://github.com/TiankaiHang/Min-SNR-Diffusion-Training) | 2026-05-15 |
| 5 | [SANA: Efficient High-Resolution Image Synthesis with Linear Diffusion Transformers](Diffusion/PAPER_Sana.md) | arXiv 2024 | [arxiv](https://arxiv.org/abs/2410.10629) | [github](https://github.com/NVlabs/Sana) | 2026-05-29 |
| 4 | [PixArt-α: Fast Training of Diffusion Transformer for Photorealistic Text-to-Image Synthesis](Diffusion/PAPER_PixArt-alpha.md) | ICLR 2024 (Spotlight) | [arxiv](https://arxiv.org/abs/2310.00426) | [github](https://github.com/PixArt-alpha/PixArt-alpha) | 2026-05-14 |
| 2 | [Z-Image: An Efficient Image Generation Foundation Model](Diffusion/PAPER_Z-Image.md) | arXiv 2025 | [arxiv](https://arxiv.org/abs/2511.22699) | [github](https://github.com/Tongyi-MAI/Z-Image) | 2026-05-26 |
| 1 | [Mean Mode Screaming: Mean–Variance Split Residuals for 1000-Layer Diffusion Transformers](Diffusion/PAPER_MVSplit-DiT.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2605.06169) | [github](https://github.com/erwold/mv-split) | 2026-05-13 |

## 📂 Diffusion-Native-Unified

> 사전학습된 **LLM/VLM을 백본으로 재사용**해, 하나의 모델이 이미지 이해와 생성을 모두 하는 unified 계열.

| No | Title | Venue | Paper | Code | Updated |
|---|---|---|---|---|---|
| 3 | [SenseNova-U1: Unifying Multimodal Understanding and Generation with NEO-unify Architecture](Diffusion-Native-Unified/PAPER_SenseNova-U1.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2605.12500) | [github](https://github.com/OpenSenseNova/SenseNova-U1) | 2026-07-06 |
| 2 | [TUNA-2: Encoder-free Native Unified Multimodal Model](Diffusion-Native-Unified/PAPER_TUNA-2.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2604.24763) | [github](https://github.com/facebookresearch/tuna-2) | 2026-06-17 |
| 1 | [HiDream-O1-Image: A Natively Unified Image Generative Foundation Model with Pixel-level Unified Transformer](Diffusion-Native-Unified/PAPER_HiDream-O1-Image.md) | Tech Report 2026 | [pdf](https://github.com/HiDream-ai/HiDream-O1-Image/blob/main/assets/HiDream-O1-Image.pdf) | [github](https://github.com/HiDream-ai/HiDream-O1-Image) | 2026-06-02 |

## 📂 Diffusion-Edit

| No | Title | Venue | Paper | Code | Updated |
|---|---|---|---|---|---|
| 10 | [Mage-Flow: A 4B Image Generation and Editing Stack with Mage-VAE](Diffusion/PAPER_Mage-Flow.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2607.19064) | [github](https://github.com/microsoft/Mage) | 2026-07-23 |
| 9 | [Query-Kontext: An Unified Multimodal Model for Image Generation and Editing](Diffusion/PAPER_Query-Kontext.md) | arXiv 2025 | [arxiv](https://arxiv.org/abs/2509.26641) | - | 2026-06-19 |
| 8 | [Tstars-Tryon 1.0: Industrial-Grade Virtual Try-On](Diffusion-Edit/PAPER_Tstars-Tryon.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2604.19748) | - | 2026-06-15 |
| 7 | [UniRef-Image-Edit: Towards Scalable and Consistent Multi-Reference Image Editing](Diffusion-Edit/PAPER_UniRef-Image-Edit.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2602.14186) | - | 2026-06-10 |
| 6 | [FireRed-Image-Edit-1.0 Technical Report](Diffusion-Edit/PAPER_FireRed-Image-Edit.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2602.13344) | [github](https://github.com/FireRedTeam/FireRed-Image-Edit) | 2026-06-10 |
| 5 | [Qwen-Image-2.0 Technical Report](Diffusion/PAPER_Qwen-Image-2.0.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2605.10730) | [github](https://github.com/QwenLM/Qwen-Image) | 2026-09-23 |
| 4 | [HiDream-O1-Image: A Natively Unified Image Generative Foundation Model with Pixel-level Unified Transformer](Diffusion-Native-Unified/PAPER_HiDream-O1-Image.md) | Tech Report 2026 | [pdf](https://github.com/HiDream-ai/HiDream-O1-Image/blob/main/assets/HiDream-O1-Image.pdf) | [github](https://github.com/HiDream-ai/HiDream-O1-Image) | 2026-06-02 |
| 3 | [DreamLite: A Lightweight On-Device Unified Model for Image Generation and Editing](Diffusion/PAPER_DreamLite.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2603.28713) | [github](https://github.com/ByteVisionLab/DreamLite) | 2026-05-26 |
| 2 | [UniCustom: Unified Visual Conditioning for Multi-Reference Image Generation](Diffusion/PAPER_UniCustom.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2605.12088) | - | 2026-05-27 |
| 1 | [Any2AnyTryon: Leveraging Adaptive Position Embeddings for Versatile Virtual Clothing Tasks](Diffusion-Edit/PAPER_Any2AnyTryon.md) | ICCV 2025 | [arxiv](https://arxiv.org/abs/2501.15891) | [github](https://github.com/logn-2024/Any2anyTryon) | 2026-05-27 |

## 📂 Diffusion-Post-Training

| No | Title | Venue | Paper | Code | Updated |
|---|---|---|---|---|---|
| 1 | [Qwen-Image-2.0-RL: RLHF + On-Policy Distillation Recipe](Diffusion-Post-Training/PAPER_Qwen-Image-2.0-RL.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2606.27608) | - | 2026-06-19 |

## 📂 Diffusion-Distillation

| No | Title | Venue | Paper | Code | Updated |
|---|---|---|---|---|---|
| 7 | [eDMD: Endpoint Distribution Matching for Few-Step Diffusion Distillation](Diffusion-Distillation/PAPER_eDMD.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2611.17194) | [github](https://github.com/Westlake-AGI-Lab/eDMD) | 2026-11-19 |
| 6 | [Two Halves are More than One: Phase-wise Velocity Distillation for Fast and High-Quality Image Generation](Diffusion-Distillation/PAPER_PVD.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2610.08070) | [github](https://github.com/PolyU-VCLab/PVD) | 2026-10-27 |
| 5 | [ArcFlow: Unleashing 2-Step Text-to-Image Generation via High-Precision Non-Linear Flow Distillation](Diffusion-Distillation/PAPER_ArcFlow.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2602.09014) | [github](https://github.com/pnotp/ArcFlow) | 2026-10-26 |
| 4 | [DanceOPD: On-Policy Generative Field Distillation](Diffusion-Distillation/PAPER_DanceOPD.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2606.27377) | [github](https://github.com/worldbench/DanceOPD) | 2026-10-26 |
| 3 | [DiffusionOPD: A Unified Perspective of On-Policy Distillation in Diffusion Models](Diffusion-Distillation/PAPER_DiffusionOPD.md) | SIGGRAPH Asia 2026 | [arxiv](https://arxiv.org/abs/2605.15055) | - | 2026-10-26 |
| 2 | [Improved Distribution Matching Distillation for Fast Image Synthesis](Diffusion-Distillation/PAPER_DMD2.md) | NeurIPS 2024 | [arxiv](https://arxiv.org/abs/2405.14867) | [github](https://github.com/tianweiy/dmd2) | 2026-05-22 |
| 1 | [One-step Diffusion with Distribution Matching Distillation](Diffusion-Distillation/PAPER_DMD.md) | CVPR 2024 | [arxiv](https://arxiv.org/abs/2311.18828) | - | 2026-05-22 |

## 📂 LLM

| No | Title | Venue | Paper | Code | Updated |
|---|---|---|---|---|---|
| 1 | [MiniMind — Train a Tiny LLM from Scratch (Educational Repo)](LLM/PAPER_MiniMind.md) | GitHub 2026 | - | [github](https://github.com/jingyaogong/minimind) | 2026-09-22 |

## 📂 VLM

| No | Title | Venue | Paper | Code | Updated |
|---|---|---|---|---|---|
| 19 | [GroundAnything: Reconciling Parallel Decoding with Precise Visual Grounding at Flash Speed](VLM/PAPER_GroundAnything.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2609.39600) | [github](https://github.com/groundingpi/GroundAnything) | 2026-10-26 |
| 18 | [EmbeddingGemma 2](VLM/PAPER_EmbeddingGemma-2.md) | Blog 2026 | [blog](https://blog.google/innovation-and-ai/technology/developers-tools/embeddinggemma-2/) | [hf](https://huggingface.co/google/embeddinggemma-2) | 2026-10-16 |
| 17 | [LocateAnything: Fast and High-Quality Vision-Language Grounding with Parallel Box Decoding](VLM/PAPER_LocateAnything.md) | ECCV 2026 | [paper](https://research.nvidia.com/labs/lpr/locate-anything/LocateAnything.pdf) | [github](https://github.com/NVlabs/Eagle/tree/main/Embodied) | 2026-09-30 |
| 16 | [Scaffolding Minds: Optimizing Latent Visual Target Representations for Multimodal Reasoning](VLM/PAPER_Scaffolding-Minds.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2608.19669) | - | 2026-09-14 |
| 15 | [Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](VLM/PAPER_Qwen2-VL.md) | arXiv 2024 | [arxiv](https://arxiv.org/abs/2409.12191) | [github](https://github.com/QwenLM/Qwen2-VL) | 2026-09-08 |
| 14 | [Qwen2.5-VL Technical Report](VLM/PAPER_Qwen2.5-VL.md) | arXiv 2025 | [arxiv](https://arxiv.org/abs/2502.13923) | [github](https://github.com/QwenLM/Qwen2.5-VL) | 2026-09-08 |
| 13 | [Qwen-Drive-1.0: An Initial Step towards a Vision-Language Foundation Model for Autonomous Driving](VLM/PAPER_Qwen-Drive-1.0.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2609.00111) | [github](https://github.com/QwenLM/Qwen-Drive-1.0) | 2026-09-08 |
| 12 | [Penguin-VL: Exploring the Efficiency Limits of VLM with LLM-based Vision Encoders](VLM/PAPER_Penguin-VL.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2603.06569) | [github](https://github.com/tencent-ailab/Penguin-VL) | 2026-08-24 |
| 11 | [Qwen3-VL Technical Report](VLM/PAPER_Qwen3-VL.md) | arXiv 2025 | [arxiv](https://arxiv.org/abs/2511.21631) | [github](https://github.com/QwenLM/Qwen3-VL) | 2026-09-10 |
| 10 | [LFM2 Technical Report](VLM/PAPER_LFM2.md) | arXiv 2025 | [arxiv](https://arxiv.org/abs/2511.23404) | - | 2026-07-29 |
| 9 | [BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](VLM/PAPER_BLIP-2.md) | ICML 2023 | [arxiv](https://arxiv.org/abs/2301.12597) | [github](https://github.com/salesforce/LAVIS) | 2026-07-29 |
| 8 | [Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks](VLM/PAPER_Florence-2.md) | CVPR 2024 | [arxiv](https://arxiv.org/abs/2311.06242) | - | 2026-07-29 |
| 7 | [nanoVLM: A Lightweight Vision Language Model Toolkit](VLM/PAPER_nanoVLM.md) | HF Blog 2025 | [blog](https://huggingface.co/blog/nanovlm) | [github](https://github.com/huggingface/nanoVLM) | 2026-07-22 |
| 6 | [SmolVLM: Redefining small and efficient multimodal models](VLM/PAPER_SmolVLM.md) | arXiv 2025 | [arxiv](https://arxiv.org/abs/2504.05299) | [hf](https://huggingface.co/blog/smolvlm) | 2026-07-15 |
| 5 | [PaliGemma 2: A Family of Versatile VLMs for Transfer](VLM/PAPER_PaliGemma-2.md) | arXiv 2024 | [arxiv](https://arxiv.org/abs/2412.03555) | [github](https://github.com/google-research/big_vision) | 2026-07-22 |
| 4 | [PaliGemma: A versatile 3B VLM for transfer](VLM/PAPER_PaliGemma.md) | arXiv 2024 | [arxiv](https://arxiv.org/abs/2407.07726) | - | 2026-07-15 |
| 3 | [Phi-4-Mini Technical Report: Compact yet Powerful Multimodal Language Models via Mixture-of-LoRAs](VLM/PAPER_Phi-4-Mini.md) | arXiv 2025 | [arxiv](https://arxiv.org/abs/2503.01743) | - | 2026-07-09 |
| 2 | [Gemma 3 Technical Report](VLM/PAPER_Gemma-3.md) | arXiv 2025 | [arxiv](https://arxiv.org/abs/2503.19786) | - | 2026-07-09 |
| 1 | [Gemma 4 Technical Report](VLM/PAPER_Gemma-4.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2607.02770) | - | 2026-08-28 |

## 📂 VLM-OCR

| No | Title | Venue | Paper | Code | Updated |
|---|---|---|---|---|---|
| 7 | [Multimodal OCR: Parse Anything from Documents](VLM-OCR/PAPER_dots-mocr.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2603.13032) | [github](https://github.com/rednote-hilab/dots.mocr) | 2026-09-08 |
| 6 | [MinerU2.5: A Decoupled Vision-Language Model for Efficient High-Resolution Document Parsing](VLM-OCR/PAPER_MinerU2.5.md) | arXiv 2025 | [arxiv](https://arxiv.org/abs/2509.22186) | [github](https://github.com/opendatalab/MinerU) | 2026-08-13 |
| 5 | [ColPali: Efficient Document Retrieval with Vision Language Models](VLM-OCR/PAPER_ColPali.md) | ICLR 2025 | [arxiv](https://arxiv.org/abs/2407.01449) | [github](https://github.com/illuin-tech/colpali) | 2026-08-04 |
| 4 | [PaddleOCR-VL-1.6: Expanding the Frontier of Document Parsing with Under-Optimized Region Refinement and Progressive Post-Training](VLM-OCR/PAPER_PaddleOCR-VL-1.6.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2606.03264) | [github](https://github.com/PaddlePaddle/PaddleOCR) | 2026-08-13 |
| 3 | [MinerU2.5-Pro: Pushing the Limits of Data-Centric Document Parsing at Scale](VLM-OCR/PAPER_MinerU2.5-Pro.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2604.04771) | [github](https://github.com/opendatalab/MinerU) | 2026-08-13 |
| 2 | [GLM-OCR Technical Report](VLM-OCR/PAPER_GLM-OCR.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2603.10910) | [github](https://github.com/zai-org/GLM-OCR) | 2026-08-13 |
| 1 | [DeepSeek-OCR: Contexts Optical Compression](VLM-OCR/PAPER_DeepSeek-OCR.md) | arXiv 2025 | [arxiv](https://arxiv.org/abs/2510.18234) | [github](https://github.com/deepseek-ai/DeepSeek-OCR) | 2026-08-04 |

## 📂 OCR

| No | Title | Venue | Paper | Code | Updated |
|---|---|---|---|---|---|
| 2 | [TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models](OCR/PAPER_TrOCR.md) | AAAI 2023 | [arxiv](https://arxiv.org/abs/2109.10282) | [github](https://github.com/microsoft/unilm/tree/master/trocr) | 2026-07-31 |
| 1 | [CRAFT: Character Region Awareness for Text Detection](OCR/PAPER_CRAFT.md) | CVPR 2019 | [arxiv](https://arxiv.org/abs/1904.01941) | [github](https://github.com/clovaai/CRAFT-pytorch) | 2026-07-29 |

## 📂 3D

| No | Title | Venue | Paper | Code | Updated |
|---|---|---|---|---|---|
| 9 | [R³: 3D Reconstruction via Relative Regression](3D/PAPER_R3.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2605.26519) | [github](https://github.com/KevinXu02/R3) | 2026-09-04 |
| 8 | [Revisiting Local Context for Long-Horizon Streaming 3D Reconstruction](3D/PAPER_ABot-Recon.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2608.27529) | [github](https://github.com/amap-cvlab/ABot-Recon) | 2026-09-04 |
| 7 | [4DAnyone: Create Anyone in 4D from a Casual Monocular Video](3D/PAPER_4DAnyone.md) | SIGGRAPH Asia 2026 | [arxiv](https://arxiv.org/abs/2608.20335) | [github](https://github.com/ant-research/4DAnyone) | 2026-09-02 |
| 6 | [DepthLab: From Partial to Complete](3D/PAPER_DepthLab.md) | arXiv 2024 | [arxiv](https://arxiv.org/abs/2412.18153) | [github](https://github.com/ant-research/DepthLab) | 2026-09-02 |
| 5 | [DUSt3R: Geometric 3D Vision Made Easy](3D/PAPER_DUSt3R.md) | CVPR 2024 | [arxiv](https://arxiv.org/abs/2312.14132) | [github](https://github.com/naver/dust3r) | 2026-08-24 |
| 4 | [Multi-view Reconstruction via SfM-guided Monocular Depth Estimation](3D/PAPER_Murre.md) | CVPR 2025 (Oral) | [arxiv](https://arxiv.org/abs/2503.14483) | [github](https://github.com/zju3dv/Murre) | 2026-08-24 |
| 3 | [SAM 3D Body: Robust Full-Body Human Mesh Recovery](3D/PAPER_SAM-3D-Body.md) | arXiv 2026 | [arxiv](https://arxiv.org/abs/2602.15989) | [github](https://github.com/facebookresearch/sam-3d-body) | 2026-08-04 |
| 2 | [Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data](3D/PAPER_Depth-Anything.md) | CVPR 2024 | [arxiv](https://arxiv.org/abs/2401.10891) | [github](https://github.com/LiheYoung/Depth-Anything) | 2026-07-31 |
| 1 | [Depth Anything V2](3D/PAPER_Depth-Anything-V2.md) | NeurIPS 2024 | [arxiv](https://arxiv.org/abs/2406.09414) | [github](https://github.com/DepthAnything/Depth-Anything-V2) | 2026-07-31 |

## 📂 Recommendation

| No | Title | Venue | Paper | Code | Updated |
|---|---|---|---|---|---|
| 2 | [Text-Conditioned Outfit Recommendation with Hybrid Attention Layer](Recommendation/PAPER_TCOR.md) | IEEE Access 2023 | [paper](https://ieeexplore.ieee.org/document/10373838) | [github](https://github.com/WangXin93/text-conditioned-outfit-recommendation) | 2026-09-04 |
| 1 | [Fashion Outfit Complementary Item Retrieval](Recommendation/PAPER_CSA-Net.md) | CVPR 2020 | [paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Lin_Fashion_Outfit_Complementary_Item_Retrieval_CVPR_2020_paper.pdf) | - | 2026-09-04 |

## 📂 Forecasting

| No | Title | Venue | Paper | Code | Updated |
|---|---|---|---|---|---|
| 6 | [SAMformer: Unlocking the Potential of Transformers in Time Series Forecasting with Sharpness-Aware Minimization and Channel-Wise Attention](Forecasting/PAPER_SAMformer.md) | ICML 2024 (Oral) | [arxiv](https://arxiv.org/abs/2402.10198) | [github](https://github.com/romilbert/samformer) | 2026-09-22 |
| 5 | [TimesFM-3: A zero-shot foundation model for multivariate forecasting](Forecasting/PAPER_TimesFM-3.md) | Google Blog 2026 | [blog](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/) | [github](https://github.com/google-research/timesfm) | 2026-09-14 |
| 4 | [Chronos: Learning the Language of Time Series](Forecasting/PAPER_Chronos.md) | TMLR 2024 | [arxiv](https://arxiv.org/abs/2403.07815) | [github](https://github.com/amazon-science/chronos-forecasting) | 2026-09-08 |
| 3 | [A decoder-only foundation model for time-series forecasting](Forecasting/PAPER_TimesFM.md) | ICML 2024 | [arxiv](https://arxiv.org/abs/2310.10688) | [github](https://github.com/google-research/timesfm) | 2026-09-14 |
| 2 | [iTransformer: Inverted Transformers Are Effective for Time Series Forecasting](Forecasting/PAPER_iTransformer.md) | ICLR 2024 (Spotlight) | [arxiv](https://arxiv.org/abs/2310.06625) | [github](https://github.com/thuml/iTransformer) | 2026-09-08 |
| 1 | [A Time Series is Worth 64 Words: Long-term Forecasting with Transformers](Forecasting/PAPER_PatchTST.md) | ICLR 2023 | [arxiv](https://arxiv.org/abs/2211.14730) | [github](https://github.com/yuqinie98/PatchTST) | 2026-09-08 |

🧠 Latent Diffusion Super-Resolution

Este projeto implementa um modelo de super-resolução baseado em difusão latente (Latent Diffusion Model - LDM) totalmente em PyTorch, sem dependência de bibliotecas externas de difusão.
O objetivo é reconstruir imagens em alta resolução (HR) a partir de versões degradadas (LR), explorando o poder da difusão condicional no espaço latente de um VAE.

🚀 Visão Geral

O pipeline é composto por três estágios principais:

VAE (Variational Autoencoder)

Codifica a imagem em um espaço latente comprimido (4 canais).

Implementa downsampling progressivo, self-attention espacial e residual blocks.

Reconstrói a imagem via upsampling + convoluções residuais.

Latent Diffusion Model (LDM)

Modelo de difusão condicional, treinado diretamente no espaço latente do VAE.

Prediz o vetor de velocidade (v-pred) e reconstrói o ruído implícito (v-target).

Suporte a DDIM sampling para geração determinística e mais eficiente.

Super-Resolução Condicional

A entrada é o latente codificado da imagem degradada (z_lr).

O modelo aprende a reconstruir o latente correspondente à imagem em alta resolução (z_hr).

Inclui suporte a amostragem por blocos (tiling), permitindo inferência em imagens grandes sem perda de borda.

🧩 Principais Recursos

Implementação do zero em PyTorch (sem Stable Diffusion, sem Hugging Face).

Encoder / Decoder personalizados com ResBlocks + Self-Attention 2D.

Amostragem DDIM integrada com número de steps configurável.

EMA (Exponential Moving Average) para suavizar o aprendizado do modelo.

Tiling condicional para reconstrução de imagens completas com sobreposição e blending.

Estrutura modular para facilitar experimentos com diferentes VAEs, escalas e ruídos.

⚙️ Estrutura do Projeto
latent_vae_diffusion.py   # Treino, VAE, DDIM e pipeline de difusão latente
datasets.py               # Dataset com degradação sintética (blur, JPEG, noise)
configs/                  # Parâmetros de treino e ruído (beta schedule)
samples/                  # Imagens geradas ao longo do treino

📊 Resultados Parciais

Após ~200 épocas de treino com lr=1e-5 e batch=16, o modelo já apresenta reconstruções coerentes e detalhadas, mostrando boa correspondência entre v_pred e v_target.
O próximo passo é expandir o dataset e testar fine-tuning com VAE de maior capacidade.
	
	
🧠 Conceitos-Chave

Difusão Latente: aprendizado de ruído no espaço comprimido do VAE, reduzindo custo computacional.

Condicionalidade: a rede de difusão recebe z_lr como condição para gerar z_hr.

v-prediction: estabiliza o treino, aproximando diretamente v_pred e v_target.

DDIM Sampling: método determinístico que reduz os passos de amostragem mantendo qualidade.


💡 Próximos Passos

Treinar com datasets de maior diversidade.

Aumentar a resolução do VAE (mais blocos / canais).

Avaliar métricas objetivas (PSNR, SSIM, LPIPS).
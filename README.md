# theres-still-an-egg-YOLO-tensorflowjs

Aplicação web (Nuxt.js + Vue + TensorFlow.js) que usa a câmera (ou uma foto)
para inspecionar uma bandeja de ovos, contar quantos ovos estão presentes e
calcular quantos estão faltando para completar a bandeja.

## Como funciona

```
Câmera ou seleção de arquivo
    ↓
Captura de frame (canvas)
    ↓
YOLOv8 (TensorFlow.js, rodando no navegador)
    ↓
Detecta, por cavidade da bandeja:
    - Vazio  (cavidade sem ovo)
    - Ovo    (cavidade com ovo)
    ↓
Conta ovos e cavidades vazias
    ↓
Faltantes = contagem direta de cavidades "Vazio"
    ↓
Mostra tudo no front (contagem, faltantes, caixas desenhadas na imagem)
```

Toda a inferência roda **no navegador**, com o TensorFlow.js — nenhuma
imagem é enviada para um servidor.

Se o modelo YOLO não estiver disponível (por exemplo, antes de ele ser
treinado/copiado para o projeto), o app cai automaticamente para uma
**heurística visual local** (detecção de blobs claros por brilho), que é
mais fraca mas mantém a aplicação funcional sem depender de um modelo
treinado. Isso é decidido em tempo de execução em
[`components/EggInspectionWorkflow.vue`](components/EggInspectionWorkflow.vue).

### Por que "Vazio"/"Ovo" e não "Bandeja"/"Ovo"?

O dataset usado para treinar o modelo anota cada **cavidade** da bandeja
individualmente (vazia ou com ovo), não a bandeja como um todo. Isso é na
prática melhor para o objetivo do projeto: em vez de contar ovos e fazer
`30 - contagem` para descobrir quantos faltam, o modelo já aponta
diretamente **quais cavidades estão vazias** — então "faltantes" é apenas
a contagem de detecções `Vazio`.

## Como o modelo foi gerado e treinado

O modelo em [`static/models/egg-yolo/`](static/models/egg-yolo/) foi
treinado a partir de um dataset próprio com **117 imagens** de bandejas de
ovos, anotadas no formato YOLO (uma caixa por cavidade, classe `0` =
vazio, classe `1` = ovo). O dataset original está em
[`datasets/egg-yolo/unpacked/missing-egg-dataset/`](datasets/egg-yolo/unpacked/missing-egg-dataset/).

Passos do treino:

1. **Split treino/validação**: as 117 imagens foram divididas em 99 (85%)
   para treino e 18 (15%) para validação, gerando
   [`datasets/egg-yolo/yolo_dataset/`](datasets/egg-yolo/yolo_dataset/)
   com `data.yaml` (formato padrão do Ultralytics).
2. **Treino**: `yolov8n` (a menor variante do YOLOv8, apropriada para um
   dataset pequeno) por 100 épocas, com early stopping — parou na época 59
   por falta de melhora (`patience=20`). Resultado (validação, melhor
   época = 39):
   - mAP50 geral: **0.61**
   - classe `vazio`: mAP50 **0.90** (boa detecção)
   - classe `ovo`: mAP50 **0.33** (fraca — ver "Limitações" abaixo)
3. **Export para TensorFlow.js**: o `best.pt` (checkpoint PyTorch) foi
   convertido para ONNX → TensorFlow SavedModel → TensorFlow GraphDef →
   TensorFlow.js (`model.json` + `group1-shard*.bin`), formato
   `graph-model`, carregado no app via `tf.loadGraphModel`.

O passo a passo completo (comandos exatos, versões de pacotes usadas e os
problemas de compatibilidade encontrados pelo caminho — a versão mais
recente do `ultralytics`, por exemplo, removeu o export clássico para
TFJS) está documentado em
[`datasets/egg-yolo/TRAINING.md`](datasets/egg-yolo/TRAINING.md).

## Como treinar seu próprio modelo

Resumo rápido (detalhes completos, incluindo troubleshooting, em
[`datasets/egg-yolo/TRAINING.md`](datasets/egg-yolo/TRAINING.md)):

```bash
# 1. Instalar o Ultralytics (fixado numa versão que ainda exporta para TFJS)
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install "ultralytics==8.3.253"

# 2. Treinar
cd datasets/egg-yolo/yolo_dataset
yolo detect train data=data.yaml model=yolov8n.pt epochs=100 imgsz=640 patience=20

# 3. Exportar para TensorFlow.js (ver TRAINING.md para as dependências extras
#    necessárias nesse passo: onnx2tf, tensorflow, tensorflowjs, etc.)
yolo export model=runs/detect/train/weights/best.pt format=tfjs imgsz=640

# 4. Copiar o resultado para o projeto
cp runs/detect/train/weights/best_web_model/model.json \
   runs/detect/train/weights/best_web_model/group1-shard*.bin \
   static/models/egg-yolo/
```

Para adicionar mais dados de treino, siga o mesmo formato do dataset atual
(imagens + arquivos `.txt` no formato YOLO, uma linha por cavidade:
`classe centro_x centro_y largura altura`, normalizado 0–1).

## Rodando o projeto

```bash
# instalar dependências
$ npm install

# rodar com hot reload
$ npm run dev

# build para produção
$ npm run build
$ npm start

# gerar projeto estático
$ npm run generate
```

Veja a documentação do [Nuxt.js](https://nuxtjs.org/) para mais detalhes
sobre a estrutura do framework.

## Limitações conhecidas

- A classe `ovo` tem detecção mais fraca (mAP50 0.33) que a classe `vazio`
  (0.90) no modelo atual. Para melhorar: mais imagens rotuladas com ovos em
  condições variadas de luz/ângulo, e/ou mais épocas de treino.
- O dataset de treino (117 imagens) é pequeno; o modelo tende a generalizar
  melhor para bandejas fotografadas em condições parecidas com as de
  treino (mesma iluminação, mesmo ângulo de cima).

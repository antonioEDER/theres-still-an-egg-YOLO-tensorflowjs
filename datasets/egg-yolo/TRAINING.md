
# Como gerar o modelo TFJS a partir do dataset

## Classes reais do dataset

Inspecionando as caixas de `unpacked/missing-egg-dataset/labels/labels/*.txt`, o
dataset anota **cavidades da bandeja**, nao a bandeja inteira:

- classe `0` = cavidade **vazia** (sem ovo)
- classe `1` = cavidade com **ovo**

Nao ha classe "bandeja". Isso e melhor do que o esquema atual do front-end
(`Bandeja`/`Ovo`): o modelo ja informa diretamente quantos slots estao vazios,
sem precisar da conta `30 - contagem`.

`datasets/egg-yolo/yolo_dataset/` ja foi gerado (split 99 treino / 18
validacao, seed fixa) com `data.yaml` apontando `names: {0: vazio, 1: ovo}`.
Ajuste os nomes no `data.yaml` se preferir outro rotulo.

## Status: primeiro modelo ja treinado e plugado no projeto

Um primeiro modelo ja foi treinado e esta em `static/models/egg-yolo/`
(model.json + group1-shard*.bin). Resultado (validacao, epoca 39, early
stop na 59/100 por `patience=20`):

- mAP50 geral: 0.613
- `vazio` (slot sem ovo): mAP50 0.897 -- boa deteccao
- `ovo`: mAP50 0.329 -- fraca, precisa de mais dados/epocas para melhorar

O front-end (`components/EggInspectionWorkflow.vue`, `package.json`,
`static/models/egg-yolo/metadata.json`) ja foi atualizado para consumir
esse modelo (`@tensorflow/tfjs@^4.22.0`, `tf.loadGraphModel`,
`tf.browser.fromPixels`, classes `Vazio`/`Ovo`, faltantes calculados a
partir da contagem direta de slots vazios).

As secoes abaixo documentam como foi feito e as pegadinhas encontradas,
para o caso de precisar re-treinar (mais dados, mais epocas) ou rodar em
outra maquina.

## 1. Ambiente de treino

Requer `ultralytics` + PyTorch. Se sua maquina nao tiver GPU, use a build
CPU do PyTorch (bem mais leve):

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install ultralytics
```

Neste sandbox nao havia `pip` de sistema nem GPU visivel de inicio; foi
resolvido bootstrapando um venv (`python3 -m venv` + `get-pip.py`, sem
precisar de root) -- so e necessario se voce estiver num ambiente igualmente
restrito.

## 2. Treinar

```bash
cd datasets/egg-yolo/yolo_dataset
yolo detect train \
  data=data.yaml \
  model=yolov8n.pt \
  epochs=100 \
  imgsz=640 \
  patience=20
```

117 imagens e um dataset pequeno: `yolov8n` (nano) evita overfitting mais
que variantes maiores. ~20s/epoca em CPU (12 nucleos); com GPU e bem mais
rapido. Para melhorar a classe `ovo` (mAP50 fraco no primeiro treino),
considere: mais imagens rotuladas, `epochs` maior com `patience` maior, ou
revisar se os rotulos de `ovo` no dataset original tem contornos
consistentes.

## 3. Exportar para TFJS -- ATENCAO a versao do ultralytics

**`ultralytics>=8.4.0` removeu o export classico para TFJS.** `format=tfjs`
hoje e redirecionado para um formato novo do Google ("LiteRT"), que alem de
não ser TFJS de verdade, esta com um bug de incompatibilidade com PyTorch
no momento deste treino. Use a ultima versao antes dessa mudanca:

```bash
pip install "ultralytics==8.3.253"
```

Essa versao antiga precisa do toolchain classico de export, que por sua vez
precisa do pacote `tensorflow` em Python -- e `tensorflow` ainda nao tem
build para Python 3.14. Se seu `python3` for 3.14, crie um venv com Python
3.12 (por exemplo via `uv python install 3.12 && uv venv --python 3.12`).

Instale as dependencias de export e rode:

```bash
pip install onnx onnx2tf==1.28.8 onnxslim onnxruntime onnx_graphsurgeon sng4onnx tensorflow tensorflowjs
pip install "protobuf>=6.31.1,<7"   # tensorflowjs precisa disso; ignore o aviso do pip sobre o tensorflow
export PATH="$(dirname "$(which python3)"):$PATH"   # tensorflowjs_converter precisa estar no PATH
yolo export model=runs/detect/.../weights/best.pt format=tfjs imgsz=640
```

Pegadinhas encontradas nesse export (nesta ordem, cada uma so aparece
depois de resolver a anterior):

1. `onnx2tf` recente (2.x) tem um modo novo ("flatbuffer_direct") que nao
   devolve o objeto Keras que o `ultralytics==8.3.253` espera -- fixado
   pinando `onnx2tf==1.28.8` (a ultima versao 1.x, de dezembro/2025).
2. `tensorflow==2.19` exige `protobuf<6`, mas o `tensorflowjs` mais novo
   depende de `tensorflow_decision_forests`, que exige `protobuf>=6.31`
   (via `yggdrasil_decision_forests`) -- os avisos do pip sobre isso podem
   ser ignorados, o import funciona na pratica.
3. O comando `tensorflowjs_converter` e chamado pelo ultralytics via
   subprocesso `sh -c`, que nao ve o `PATH` do venv automaticamente --
   e preciso exportar `PATH` incluindo a pasta `bin` do venv antes de
   rodar `yolo export`.

O resultado e uma pasta `..._web_model/` com `model.json` +
`group1-shard*.bin` (formato `graph-model`, compativel com
`tf.loadGraphModel`). Foi validado carregando com `@tensorflow/tfjs@4.22.0`
em Node: input `[1, 640, 640, 3]` (NHWC, bate com `tf.browser.fromPixels`
+ `expandDims(0)` no componente), output `[1, 6, 8400]` (4 coords de caixa
+ 2 scores de classe, formato padrao YOLOv8).

## 4. Copiar para o projeto

```bash
cp .../best_web_model/model.json .../best_web_model/group1-shard*.bin static/models/egg-yolo/
```

`static/models/egg-yolo/metadata.json` ja esta configurado com
`modelType: graph`, `labels: ["Vazio", "Ovo"]` e `inputSize: 640` -- so
precisa reescrever se mudar o numero de classes ou o tamanho de entrada em
um novo treino.

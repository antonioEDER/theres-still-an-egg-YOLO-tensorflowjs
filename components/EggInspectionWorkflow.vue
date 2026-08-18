<template>
  <section class="inspection-page">
    <div class="hero">
      <p class="eyebrow">TensorFlow.js</p>
      <h1>Inspecao de bandeja e contagem de ovos</h1>
      <p class="description">
        Capture a imagem da camera ou selecione um arquivo, processe no
        navegador e veja na tela as deteccoes encontradas, a contagem de
        ovos e quanto falta para atingir a meta de 30 unidades.
      </p>
      <p class="notice">
        A tela ja prepara a imagem em tensor. A deteccao atual usa uma
        heuristica visual experimental enquanto um modelo treinado especifico
        para bandeja e ovo nao for conectado ao projeto.
      </p>
      <div class="model-banner">
        <div>
          <p class="model-title">Motor de deteccao: {{ detectionEngineLabel }}</p>
          <p class="model-text">{{ yoloStatusMessage }}</p>
        </div>
        <button
          class="secondary"
          @click="loadYoloModel(true)"
          :disabled="yoloStatus === 'loading'">
          {{ yoloStatus === 'loading' ? 'Carregando YOLO...' : 'Recarregar YOLO' }}
        </button>
      </div>
    </div>

    <div class="workspace">
      <div class="panel">
        <div class="panel-header">
          <h2>Camera</h2>
          <span class="chip" :class="{ active: cameraActive }">
            {{ cameraActive ? 'ativa' : 'parada' }}
          </span>
        </div>

        <div class="video-shell">
          <video
            ref="video"
            autoplay
            playsinline
            muted
            class="video"
          />
          <div v-if="!cameraActive" class="video-placeholder">
            Inicie a camera para capturar a bandeja.
          </div>
        </div>

        <div class="actions">
          <button class="primary" @click="startCamera" :disabled="cameraLoading">
            {{ cameraLoading ? 'Abrindo...' : 'Iniciar camera' }}
          </button>
          <button class="secondary" @click="captureFrame" :disabled="!cameraActive">
            Capturar imagem
          </button>
          <button class="secondary" @click="selectImageFile">
            Selecionar imagem
          </button>
          <button class="secondary" @click="analyzeCapture" :disabled="!hasCapture || isAnalyzing">
            {{ isAnalyzing ? 'Analisando...' : 'Identificar com TensorFlow' }}
          </button>
          <button class="ghost" @click="stopCamera" :disabled="!cameraActive">
            Parar camera
          </button>
        </div>

        <input
          ref="fileInput"
          type="file"
          accept="image/*"
          class="hidden-input"
          @change="onFileSelected"
        >

        <p class="status">{{ statusMessage }}</p>
        <p v-if="errorMessage" class="error">{{ errorMessage }}</p>
      </div>

      <div class="panel">
        <div class="panel-header">
          <h2>Resultado</h2>
          <span class="chip" :class="{ active: hasCapture }">
            {{ hasCapture ? 'capturado' : 'aguardando' }}
          </span>
        </div>

        <div class="canvas-shell">
          <canvas ref="resultCanvas" class="result-canvas" />
          <div v-if="!hasCapture" class="canvas-placeholder">
            A imagem capturada aparecera aqui com as marcacoes.
          </div>
        </div>

        <canvas ref="sourceCanvas" class="hidden-canvas" />

        <div class="summary-grid">
          <div class="summary-card">
            <span class="summary-label">Bandeja</span>
            <strong>{{ trayDetected ? 'Detectada' : 'Nao detectada' }}</strong>
          </div>
          <div class="summary-card">
            <span class="summary-label">Ovos contados</span>
            <strong>{{ eggCount }}</strong>
          </div>
          <div class="summary-card">
            <span class="summary-label">Slots vazios</span>
            <strong>{{ emptyCount }}</strong>
          </div>
          <div class="summary-card">
            <span class="summary-label">Meta</span>
            <strong>{{ minimumEggs }}</strong>
          </div>
          <div class="summary-card">
            <span class="summary-label">Faltantes</span>
            <strong>{{ missingEggs }}</strong>
          </div>
        </div>

        <div class="insights">
          <p><strong>Ultima captura:</strong> {{ lastCaptureLabel }}</p>
          <p><strong>Tensor de entrada:</strong> {{ tensorInputLabel }}</p>
        </div>

        <div class="detections">
          <h3>Deteccoes</h3>
          <ul v-if="detections.length">
            <li v-for="detection in detections" :key="detection.id">
              <span>{{ detection.label }}</span>
              <span>{{ formatConfidence(detection.confidence) }}</span>
              <span>
                x: {{ Math.round(detection.box.x) }},
                y: {{ Math.round(detection.box.y) }},
                w: {{ Math.round(detection.box.width) }},
                h: {{ Math.round(detection.box.height) }}
              </span>
            </li>
          </ul>
          <p v-else>Nenhuma deteccao exibida ainda.</p>
        </div>
      </div>
    </div>
  </section>
</template>

<script>
import * as tf from '@tensorflow/tfjs'

const MINIMUM_EGGS = 30
const DEFAULT_YOLO_CONFIG = {
  modelType: 'graph',
  modelUrl: '/models/egg-yolo/model.json',
  metadataUrl: '/models/egg-yolo/metadata.json',
  labels: ['Vazio', 'Ovo'],
  inputSize: 640,
  scoreThreshold: 0.35,
  iouThreshold: 0.45,
  maxDetections: 40,
  boxFormat: 'center'
}

export default {
  mounted () {
    if (process.client) {
      this.initializeYolo()
    }
  },
  data () {
    return {
      cameraActive: false,
      cameraLoading: false,
      hasCapture: false,
      isAnalyzing: false,
      statusMessage: 'Pronto para iniciar a camera.',
      errorMessage: '',
      stream: null,
      detections: [],
      eggCount: 0,
      emptyCount: 0,
      trayDetected: false,
      missingEggs: MINIMUM_EGGS,
      minimumEggs: MINIMUM_EGGS,
      lastCaptureAt: null,
      tensorInputLabel: 'Nao gerado',
      yoloModel: null,
      yoloStatus: 'checking',
      yoloStatusMessage: 'Verificando se existe um modelo YOLO configurado...',
      yoloConfig: Object.assign({}, DEFAULT_YOLO_CONFIG),
      lastDetectionEngine: 'nenhum'
    }
  },
  beforeDestroy () {
    this.stopCamera()
    this.disposeYoloModel()
  },
  computed: {
    lastCaptureLabel () {
      if (!this.lastCaptureAt) {
        return 'nenhuma captura'
      }

      return this.lastCaptureAt.toLocaleTimeString('pt-BR')
    },
    detectionEngineLabel () {
      if (this.lastDetectionEngine === 'yolo') {
        return 'YOLO'
      }

      if (this.yoloStatus === 'ready') {
        return 'YOLO disponivel'
      }

      return 'Heuristica local'
    }
  },
  methods: {
    async initializeYolo () {
      try {
        await this.loadYoloMetadata()
        await this.loadYoloModel()
      } catch (error) {
        this.yoloStatus = 'unavailable'
        this.yoloStatusMessage = 'Nenhum modelo YOLO ativo. A aplicacao segue usando a heuristica local.'
      }
    },
    async loadYoloMetadata () {
      if (!process.client || !window.fetch) {
        return
      }

      try {
        const response = await fetch(this.yoloConfig.metadataUrl, {
          cache: 'no-store'
        })

        if (!response.ok) {
          return
        }

        const metadata = await response.json()

        this.yoloConfig = Object.assign({}, this.yoloConfig, metadata)
      } catch (error) {
        this.yoloConfig = Object.assign({}, this.yoloConfig)
      }
    },
    async loadYoloModel (force) {
      if (!process.client) {
        return false
      }

      if (!force && (this.yoloStatus === 'unavailable' || this.yoloStatus === 'error')) {
        return false
      }

      if (this.yoloStatus === 'loading') {
        return false
      }

      if (this.yoloModel) {
        this.yoloStatus = 'ready'
        this.yoloStatusMessage = 'Modelo YOLO carregado e pronto para inferencia.'
        return true
      }

      this.yoloStatus = 'loading'
      this.yoloStatusMessage = 'Carregando modelo YOLO...'

      try {
        let model = null

        if (this.yoloConfig.modelType === 'layers') {
          model = await tf.loadLayersModel(this.yoloConfig.modelUrl)
        } else {
          model = await tf.loadGraphModel(this.yoloConfig.modelUrl)
        }

        this.yoloModel = model
        this.yoloStatus = 'ready'
        this.yoloStatusMessage = 'Modelo YOLO carregado e pronto para inferencia.'
        return true
      } catch (error) {
        this.disposeYoloModel()
        this.yoloStatus = 'unavailable'
        this.yoloStatusMessage = 'Modelo YOLO nao encontrado em /static/models/egg-yolo. Mantendo heuristica local.'
        return false
      }
    },
    disposeYoloModel () {
      if (this.yoloModel && typeof this.yoloModel.dispose === 'function') {
        this.yoloModel.dispose()
      }

      this.yoloModel = null
    },
    async startCamera () {
      if (!process.client) {
        return
      }

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        this.errorMessage = 'Este navegador nao suporta acesso a camera.'
        return
      }

      this.errorMessage = ''
      this.cameraLoading = true
      this.statusMessage = 'Solicitando permissao de camera...'

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: 'environment',
            width: { ideal: 1280 },
            height: { ideal: 720 }
          },
          audio: false
        })

        this.stream = stream
        const video = this.$refs.video

        video.srcObject = stream

        await video.play()

        this.cameraActive = true
        this.statusMessage = 'Camera pronta. Capture a imagem para iniciar a analise.'
      } catch (error) {
        this.errorMessage = 'Nao foi possivel abrir a camera.'
        this.statusMessage = error && error.message ? error.message : 'Falha ao iniciar a camera.'
      } finally {
        this.cameraLoading = false
      }
    },
    stopCamera () {
      if (this.stream) {
        this.stream.getTracks().forEach(track => track.stop())
      }

      if (this.$refs.video) {
        this.$refs.video.srcObject = null
      }

      this.stream = null
      this.cameraActive = false
      this.cameraLoading = false

      if (!this.hasCapture) {
        this.statusMessage = 'Camera parada.'
      }
    },
    captureFrame () {
      const video = this.$refs.video
      const sourceCanvas = this.$refs.sourceCanvas
      const resultCanvas = this.$refs.resultCanvas

      if (!video || !video.videoWidth || !video.videoHeight) {
        this.errorMessage = 'A camera ainda nao entregou uma imagem valida.'
        return
      }

      const width = video.videoWidth
      const height = video.videoHeight
      const sourceContext = sourceCanvas.getContext('2d')
      const resultContext = resultCanvas.getContext('2d')

      sourceCanvas.width = width
      sourceCanvas.height = height
      resultCanvas.width = width
      resultCanvas.height = height

      sourceContext.drawImage(video, 0, 0, width, height)
      resultContext.drawImage(sourceCanvas, 0, 0, width, height)

      this.resetDetectionState()
      this.statusMessage = 'Imagem capturada. Agora voce pode rodar a identificacao.'
    },
    selectImageFile () {
      if (this.$refs.fileInput) {
        this.$refs.fileInput.click()
      }
    },
    async onFileSelected (event) {
      const file = event.target.files && event.target.files[0]

      event.target.value = ''

      if (!file) {
        return
      }

      this.errorMessage = ''
      this.statusMessage = 'Carregando imagem selecionada...'

      try {
        const bitmap = await createImageBitmap(file)
        const sourceCanvas = this.$refs.sourceCanvas
        const resultCanvas = this.$refs.resultCanvas
        const sourceContext = sourceCanvas.getContext('2d')
        const resultContext = resultCanvas.getContext('2d')

        sourceCanvas.width = bitmap.width
        sourceCanvas.height = bitmap.height
        resultCanvas.width = bitmap.width
        resultCanvas.height = bitmap.height

        sourceContext.drawImage(bitmap, 0, 0)
        resultContext.drawImage(sourceCanvas, 0, 0)
        bitmap.close()

        this.resetDetectionState()
        this.statusMessage = 'Imagem carregada. Agora voce pode rodar a identificacao.'
      } catch (error) {
        this.errorMessage = 'Nao foi possivel carregar a imagem selecionada.'
        this.statusMessage = error && error.message ? error.message : 'Erro ao carregar imagem.'
      }
    },
    resetDetectionState () {
      this.hasCapture = true
      this.lastCaptureAt = new Date()
      this.detections = []
      this.eggCount = 0
      this.emptyCount = 0
      this.trayDetected = false
      this.missingEggs = this.minimumEggs
      this.tensorInputLabel = 'Nao gerado'
      this.errorMessage = ''
    },
    async analyzeCapture () {
      if (!this.hasCapture) {
        this.captureFrame()
      }

      if (!this.hasCapture) {
        return
      }

      this.isAnalyzing = true
      this.errorMessage = ''
      this.statusMessage = 'Gerando tensor e analisando a imagem...'

      let inputTensor = null

      try {
        const sourceCanvas = this.$refs.sourceCanvas
        const modelInput = this.buildInputTensor(sourceCanvas)

        inputTensor = modelInput.tensor
        this.tensorInputLabel = this.describeTensor(inputTensor)

        const detectionResult = await this.detectWithAvailableEngine(
          sourceCanvas,
          inputTensor,
          modelInput.meta
        )
        const detections = detectionResult.detections

        this.detections = detections
        this.eggCount = detections.filter(detection => detection.label === 'Ovo').length
        this.emptyCount = detections.filter(detection => detection.label === 'Vazio').length

        if (detectionResult.engine === 'yolo') {
          // O modelo YOLO detecta slots vazios diretamente, entao a contagem
          // de faltantes vem da propria deteccao, nao de "30 - contados".
          this.trayDetected = (this.eggCount + this.emptyCount) > 0
          this.missingEggs = this.emptyCount
        } else {
          this.trayDetected = detections.some(detection => detection.label === 'Bandeja')
          this.missingEggs = Math.max(this.minimumEggs - this.eggCount, 0)
        }

        this.lastDetectionEngine = detectionResult.engine

        this.drawDetections(detections)

        if (!detections.length) {
          this.statusMessage = detectionResult.engine === 'yolo'
            ? 'O modelo YOLO nao encontrou objetos na imagem.'
            : 'Nenhum objeto foi encontrado com a heuristica atual.'
        } else {
          this.statusMessage = detectionResult.engine === 'yolo'
            ? 'Analise YOLO concluida. Resultado atualizado na tela.'
            : 'Analise concluida. Resultado atualizado na tela.'
        }
      } catch (error) {
        this.errorMessage = 'Falha ao processar a imagem no navegador.'
        this.statusMessage = error && error.message ? error.message : 'Erro durante a analise.'
      } finally {
        if (inputTensor && typeof inputTensor.dispose === 'function') {
          inputTensor.dispose()
        }

        this.isAnalyzing = false
      }
    },
    buildInputTensor (canvas) {
      const preparedCanvas = this.buildLetterboxCanvas(canvas, this.yoloConfig.inputSize)

      return {
        tensor: tf.tidy(() => {
          const pixels = tf.browser.fromPixels(preparedCanvas.canvas)
          return pixels.expandDims(0).toFloat().div(tf.scalar(255))
        }),
        meta: preparedCanvas.meta
      }
    },
    describeTensor (tensor) {
      if (!tensor || !tensor.shape || !tensor.shape.length) {
        return 'Nao disponivel'
      }

      return tensor.shape.join(' x ')
    },
    buildLetterboxCanvas (sourceCanvas, inputSize) {
      const size = Number(inputSize) || 640
      const scale = Math.min(size / sourceCanvas.width, size / sourceCanvas.height)
      const drawWidth = Math.max(1, Math.round(sourceCanvas.width * scale))
      const drawHeight = Math.max(1, Math.round(sourceCanvas.height * scale))
      const padX = Math.floor((size - drawWidth) / 2)
      const padY = Math.floor((size - drawHeight) / 2)
      const canvas = document.createElement('canvas')
      const context = canvas.getContext('2d')

      canvas.width = size
      canvas.height = size
      context.fillStyle = '#000000'
      context.fillRect(0, 0, size, size)
      context.drawImage(sourceCanvas, padX, padY, drawWidth, drawHeight)

      return {
        canvas,
        meta: {
          inputSize: size,
          originalWidth: sourceCanvas.width,
          originalHeight: sourceCanvas.height,
          scale,
          padX,
          padY
        }
      }
    },
    async detectWithAvailableEngine (sourceCanvas, inputTensor, preprocessMeta) {
      const yoloReady = await this.loadYoloModel(false)

      if (yoloReady) {
        try {
          return {
            detections: await this.runYoloDetection(inputTensor, preprocessMeta),
            engine: 'yolo'
          }
        } catch (error) {
          this.yoloStatus = 'error'
          this.yoloStatusMessage = 'Falha ao executar o YOLO. Voltando para a heuristica local.'
        }
      }

      return {
        detections: this.detectObjects(this.buildProcessingFrame(sourceCanvas)),
        engine: 'heuristic'
      }
    },
    async runYoloDetection (inputTensor, preprocessMeta) {
      if (!this.yoloModel) {
        return []
      }

      const rawPrediction = await this.executeYoloModel(inputTensor)
      const detections = this.decodeYoloPrediction(rawPrediction, preprocessMeta)

      this.disposePrediction(rawPrediction)

      return this.applyNonMaxSuppression(detections)
        .slice(0, this.yoloConfig.maxDetections)
        .map((detection, index) => {
          return Object.assign({}, detection, {
            id: detection.label + '-yolo-' + index
          })
        })
    },
    async executeYoloModel (inputTensor) {
      if (this.yoloModel.executeAsync) {
        return this.yoloModel.executeAsync(inputTensor)
      }

      if (this.yoloModel.predict) {
        return this.yoloModel.predict(inputTensor)
      }

      if (this.yoloModel.execute) {
        return this.yoloModel.execute(inputTensor)
      }

      throw new Error('O modelo YOLO carregado nao suporta inferencia neste formato.')
    },
    decodeYoloPrediction (prediction, preprocessMeta) {
      if (Array.isArray(prediction) && prediction.length >= 3) {
        return this.decodeSeparatedPrediction(prediction, preprocessMeta)
      }

      return this.decodeCombinedPrediction(prediction, preprocessMeta)
    },
    decodeSeparatedPrediction (prediction, preprocessMeta) {
      const boxes = this.tensorToRows(prediction[0])
      const scores = this.tensorToRows(prediction[1])
      const classes = this.tensorToRows(prediction[2])
      const detections = []

      boxes.forEach((boxRow, index) => {
        const scoreRow = scores[index] || scores[0] || []
        const classRow = classes[index] || classes[0] || []
        const confidence = Array.isArray(scoreRow) ? Number(scoreRow[0]) : Number(scoreRow)
        const classId = Array.isArray(classRow) && classRow.length > 1
          ? this.getBestClass(classRow.map(Number)).classId
          : (Array.isArray(classRow) ? Math.round(Number(classRow[0] || 0)) : Math.round(Number(classRow || 0)))

        if (confidence < this.yoloConfig.scoreThreshold) {
          return
        }

        detections.push({
          label: this.resolveLabel(classId),
          confidence,
          box: this.mapBoxToOriginal(boxRow, preprocessMeta)
        })
      })

      return detections.filter(this.isSupportedDetection)
    },
    decodeCombinedPrediction (prediction, preprocessMeta) {
      const rows = this.tensorToRows(prediction)
      const detections = []

      rows.forEach(row => {
        if (!row || row.length < 6) {
          return
        }

        const vector = this.parseYoloVector(row)

        if (!vector || vector.confidence < this.yoloConfig.scoreThreshold) {
          return
        }

        detections.push({
          label: this.resolveLabel(vector.classId),
          confidence: vector.confidence,
          box: this.mapBoxToOriginal(vector.box, preprocessMeta)
        })
      })

      return detections.filter(this.isSupportedDetection)
    },
    parseYoloVector (row) {
      const labelsCount = this.yoloConfig.labels.length
      const coords = row.slice(0, 4)
      const tail = row.slice(4)

      if (
        tail.length === 2 &&
        tail[0] >= 0 &&
        tail[0] <= 1 &&
        Math.abs(Math.round(tail[1]) - tail[1]) < 0.001
      ) {
        return {
          box: coords,
          confidence: Number(tail[0]),
          classId: Math.round(Number(tail[1]))
        }
      }

      if (tail.length === labelsCount + 1) {
        const objectness = Number(tail[0])
        const classScores = tail.slice(1).map(Number)
        const best = this.getBestClass(classScores)

        return {
          box: coords,
          confidence: objectness * best.score,
          classId: best.classId
        }
      }

      const classScores = tail.map(Number)
      const best = this.getBestClass(classScores)

      return {
        box: coords,
        confidence: best.score,
        classId: best.classId
      }
    },
    getBestClass (classScores) {
      return classScores.reduce((best, score, classId) => {
        if (score > best.score) {
          return {
            classId,
            score
          }
        }

        return best
      }, {
        classId: 0,
        score: 0
      })
    },
    tensorToRows (tensor) {
      if (!tensor || !tensor.shape || !tensor.shape.length) {
        return []
      }

      const shape = tensor.shape.slice()
      const values = Array.prototype.slice.call(tensor.dataSync())
      let rows = 0
      let cols = 0

      if (shape.length === 3 && shape[0] === 1) {
        rows = shape[1]
        cols = shape[2]
      } else if (shape.length === 2) {
        rows = shape[0]
        cols = shape[1]
      } else if (shape.length === 1) {
        return [values]
      } else {
        return []
      }

      const looksTransposed = rows <= 128 && cols > rows

      if (looksTransposed) {
        return this.transposeRows(values, rows, cols)
      }

      return this.chunkRows(values, cols)
    },
    chunkRows (values, cols) {
      const rows = []

      for (let index = 0; index < values.length; index += cols) {
        rows.push(values.slice(index, index + cols))
      }

      return rows
    },
    transposeRows (values, rows, cols) {
      const transposed = []

      for (let col = 0; col < cols; col++) {
        const rowValues = []

        for (let row = 0; row < rows; row++) {
          rowValues.push(values[row * cols + col])
        }

        transposed.push(rowValues)
      }

      return transposed
    },
    mapBoxToOriginal (box, preprocessMeta) {
      const coords = box.map(Number)
      const inputSize = preprocessMeta.inputSize
      const normalized = this.isNormalizedBox(coords)
      let x = 0
      let y = 0
      let width = 0
      let height = 0

      if (this.yoloConfig.boxFormat === 'corners') {
        const x1 = normalized ? coords[0] * inputSize : coords[0]
        const y1 = normalized ? coords[1] * inputSize : coords[1]
        const x2 = normalized ? coords[2] * inputSize : coords[2]
        const y2 = normalized ? coords[3] * inputSize : coords[3]

        x = x1
        y = y1
        width = x2 - x1
        height = y2 - y1
      } else {
        const centerX = normalized ? coords[0] * inputSize : coords[0]
        const centerY = normalized ? coords[1] * inputSize : coords[1]
        const boxWidth = normalized ? coords[2] * inputSize : coords[2]
        const boxHeight = normalized ? coords[3] * inputSize : coords[3]

        x = centerX - (boxWidth / 2)
        y = centerY - (boxHeight / 2)
        width = boxWidth
        height = boxHeight
      }

      const unpaddedX = (x - preprocessMeta.padX) / preprocessMeta.scale
      const unpaddedY = (y - preprocessMeta.padY) / preprocessMeta.scale
      const originalWidth = width / preprocessMeta.scale
      const originalHeight = height / preprocessMeta.scale

      return this.clampBox({
        x: unpaddedX,
        y: unpaddedY,
        width: originalWidth,
        height: originalHeight
      }, preprocessMeta.originalWidth, preprocessMeta.originalHeight)
    },
    isNormalizedBox (coords) {
      return coords.every(value => Math.abs(value) <= 1.5)
    },
    clampBox (box, maxWidth, maxHeight) {
      const x = Math.max(0, Math.min(box.x, maxWidth))
      const y = Math.max(0, Math.min(box.y, maxHeight))
      const width = Math.max(0, Math.min(box.width, maxWidth - x))
      const height = Math.max(0, Math.min(box.height, maxHeight - y))

      return {
        x,
        y,
        width,
        height
      }
    },
    resolveLabel (classId) {
      return this.yoloConfig.labels[classId] || ('Classe ' + classId)
    },
    isSupportedDetection (detection) {
      const knownLabels = this.yoloConfig.labels.concat(['Bandeja'])

      return detection &&
        knownLabels.indexOf(detection.label) !== -1 &&
        detection.box.width > 0 &&
        detection.box.height > 0
    },
    applyNonMaxSuppression (detections) {
      const threshold = Number(this.yoloConfig.iouThreshold) || 0.45
      const ordered = detections.slice().sort((left, right) => right.confidence - left.confidence)
      const accepted = []

      ordered.forEach(candidate => {
        const overlaps = accepted.some(existing => {
          return existing.label === candidate.label &&
            this.calculateIoU(existing.box, candidate.box) > threshold
        })

        if (!overlaps) {
          accepted.push(candidate)
        }
      })

      return accepted
    },
    calculateIoU (left, right) {
      const x1 = Math.max(left.x, right.x)
      const y1 = Math.max(left.y, right.y)
      const x2 = Math.min(left.x + left.width, right.x + right.width)
      const y2 = Math.min(left.y + left.height, right.y + right.height)
      const intersectionWidth = Math.max(0, x2 - x1)
      const intersectionHeight = Math.max(0, y2 - y1)
      const intersection = intersectionWidth * intersectionHeight
      const leftArea = left.width * left.height
      const rightArea = right.width * right.height
      const union = leftArea + rightArea - intersection

      if (!union) {
        return 0
      }

      return intersection / union
    },
    disposePrediction (prediction) {
      if (!prediction) {
        return
      }

      if (Array.isArray(prediction)) {
        prediction.forEach(item => {
          if (item && typeof item.dispose === 'function') {
            item.dispose()
          }
        })

        return
      }

      if (typeof prediction.dispose === 'function') {
        prediction.dispose()
      }
    },
    buildProcessingFrame (sourceCanvas) {
      const maxWidth = 320
      const scale = sourceCanvas.width > maxWidth ? maxWidth / sourceCanvas.width : 1
      const width = Math.max(1, Math.round(sourceCanvas.width * scale))
      const height = Math.max(1, Math.round(sourceCanvas.height * scale))
      const processingCanvas = document.createElement('canvas')
      const context = processingCanvas.getContext('2d')

      processingCanvas.width = width
      processingCanvas.height = height
      context.drawImage(sourceCanvas, 0, 0, width, height)

      return {
        imageData: context.getImageData(0, 0, width, height),
        width,
        height,
        scaleX: sourceCanvas.width / width,
        scaleY: sourceCanvas.height / height
      }
    },
    detectObjects (frame) {
      const eggDetections = this.detectEggs(frame)

      if (!eggDetections.length) {
        return []
      }

      const trayDetection = this.estimateTray(frame, eggDetections)

      return [trayDetection].concat(eggDetections).map((detection, index) => {
        return {
          id: detection.label + '-' + index,
          label: detection.label,
          confidence: detection.confidence,
          box: detection.box
        }
      })
    },
    detectEggs (frame) {
      const data = frame.imageData.data
      const totalPixels = frame.width * frame.height
      const brightness = new Uint8Array(totalPixels)
      let brightnessSum = 0

      for (let index = 0; index < totalPixels; index++) {
        const offset = index * 4
        const value = Math.round((data[offset] * 3 + data[offset + 1] * 4 + data[offset + 2]) / 8)

        brightness[index] = value
        brightnessSum += value
      }

      const averageBrightness = brightnessSum / totalPixels
      const threshold = Math.max(155, Math.min(240, Math.round(averageBrightness + 28)))
      const visited = new Uint8Array(totalPixels)
      const detections = []
      const minArea = Math.max(18, Math.round(totalPixels * 0.00018))
      const maxArea = Math.round(totalPixels * 0.08)

      for (let y = 1; y < frame.height - 1; y++) {
        for (let x = 1; x < frame.width - 1; x++) {
          const startIndex = y * frame.width + x

          if (visited[startIndex] || brightness[startIndex] < threshold) {
            continue
          }

          const queue = [x, y]
          let pointer = 0
          let area = 0
          let minX = x
          let maxX = x
          let minY = y
          let maxY = y

          visited[startIndex] = 1

          while (pointer < queue.length) {
            const currentX = queue[pointer++]
            const currentY = queue[pointer++]
            const currentIndex = currentY * frame.width + currentX

            if (brightness[currentIndex] < threshold) {
              continue
            }

            area++

            if (currentX < minX) minX = currentX
            if (currentX > maxX) maxX = currentX
            if (currentY < minY) minY = currentY
            if (currentY > maxY) maxY = currentY

            const neighbors = [
              [currentX + 1, currentY],
              [currentX - 1, currentY],
              [currentX, currentY + 1],
              [currentX, currentY - 1]
            ]

            neighbors.forEach(([nextX, nextY]) => {
              if (nextX <= 0 || nextY <= 0 || nextX >= frame.width - 1 || nextY >= frame.height - 1) {
                return
              }

              const nextIndex = nextY * frame.width + nextX

              if (!visited[nextIndex] && brightness[nextIndex] >= threshold) {
                visited[nextIndex] = 1
                queue.push(nextX, nextY)
              }
            })
          }

          if (area < minArea || area > maxArea) {
            continue
          }

          const boxWidth = maxX - minX + 1
          const boxHeight = maxY - minY + 1
          const aspectRatio = boxWidth / boxHeight
          const fillRatio = area / (boxWidth * boxHeight)

          if (aspectRatio < 0.45 || aspectRatio > 1.8) {
            continue
          }

          if (fillRatio < 0.38 || fillRatio > 0.92) {
            continue
          }

          detections.push({
            label: 'Ovo',
            confidence: this.calculateEggConfidence(aspectRatio, fillRatio),
            box: {
              x: minX * frame.scaleX,
              y: minY * frame.scaleY,
              width: boxWidth * frame.scaleX,
              height: boxHeight * frame.scaleY
            }
          })
        }
      }

      return detections.sort((left, right) => {
        if (left.box.y === right.box.y) {
          return left.box.x - right.box.x
        }

        return left.box.y - right.box.y
      })
    },
    calculateEggConfidence (aspectRatio, fillRatio) {
      const aspectScore = 1 - Math.min(Math.abs(1 - aspectRatio), 1)
      const fillScore = Math.min(fillRatio, 1)
      const confidence = 0.45 + aspectScore * 0.25 + fillScore * 0.3

      return Math.max(0.45, Math.min(0.96, confidence))
    },
    estimateTray (frame, eggDetections) {
      const bounds = eggDetections.reduce((accumulator, detection) => {
        const x2 = detection.box.x + detection.box.width
        const y2 = detection.box.y + detection.box.height

        return {
          minX: Math.min(accumulator.minX, detection.box.x),
          minY: Math.min(accumulator.minY, detection.box.y),
          maxX: Math.max(accumulator.maxX, x2),
          maxY: Math.max(accumulator.maxY, y2)
        }
      }, {
        minX: Infinity,
        minY: Infinity,
        maxX: 0,
        maxY: 0
      })

      const paddingX = Math.max(frame.scaleX * 18, (bounds.maxX - bounds.minX) * 0.12)
      const paddingY = Math.max(frame.scaleY * 18, (bounds.maxY - bounds.minY) * 0.18)
      const sourceCanvas = this.$refs.sourceCanvas

      const x = Math.max(0, bounds.minX - paddingX)
      const y = Math.max(0, bounds.minY - paddingY)
      const width = Math.min(sourceCanvas.width - x, bounds.maxX - bounds.minX + paddingX * 2)
      const height = Math.min(sourceCanvas.height - y, bounds.maxY - bounds.minY + paddingY * 2)

      return {
        label: 'Bandeja',
        confidence: 0.58,
        box: {
          x,
          y,
          width,
          height
        }
      }
    },
    drawDetections (detections) {
      const sourceCanvas = this.$refs.sourceCanvas
      const resultCanvas = this.$refs.resultCanvas
      const context = resultCanvas.getContext('2d')

      resultCanvas.width = sourceCanvas.width
      resultCanvas.height = sourceCanvas.height
      context.drawImage(sourceCanvas, 0, 0)

      detections.forEach(detection => {
        const color = this.colorForLabel(detection.label)

        context.lineWidth = detection.label === 'Bandeja' ? 4 : 3
        context.strokeStyle = color
        context.fillStyle = color
        context.font = 'bold 14px sans-serif'
        context.strokeRect(
          detection.box.x,
          detection.box.y,
          detection.box.width,
          detection.box.height
        )

        const label = detection.label + ' ' + this.formatConfidence(detection.confidence)
        const textWidth = context.measureText(label).width
        const textY = Math.max(18, detection.box.y - 10)

        context.fillRect(detection.box.x, textY - 18, textWidth + 16, 24)
        context.fillStyle = '#ffffff'
        context.fillText(label, detection.box.x + 8, textY)
      })
    },
    formatConfidence (confidence) {
      return Math.round(confidence * 100) + '%'
    },
    colorForLabel (label) {
      if (label === 'Bandeja') {
        return '#4f46e5'
      }

      if (label === 'Vazio') {
        return '#dc2626'
      }

      return '#16a34a'
    }
  }
}
</script>

<style scoped>
.inspection-page {
  min-height: 100vh;
  padding: 40px 24px 56px;
  background: linear-gradient(180deg, #eff6ff 0%, #f8fafc 100%);
  color: #0f172a;
}

.hero {
  max-width: 960px;
  margin: 0 auto 28px;
}

.eyebrow {
  margin: 0 0 10px;
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: #4f46e5;
}

.hero h1 {
  margin: 0;
  font-size: 42px;
  line-height: 1.1;
}

.description,
.notice {
  max-width: 780px;
  margin: 16px 0 0;
  font-size: 17px;
  line-height: 1.6;
}

.notice {
  padding: 14px 18px;
  border-radius: 16px;
  background: rgba(79, 70, 229, 0.08);
  color: #312e81;
}

.model-banner {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 16px;
  margin-top: 16px;
  padding: 16px 18px;
  border-radius: 18px;
  background: #ffffff;
  box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
}

.model-title,
.model-text {
  margin: 0;
}

.model-title {
  font-weight: 700;
}

.model-text {
  margin-top: 6px;
  color: #475569;
}

.workspace {
  max-width: 1280px;
  margin: 0 auto;
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 24px;
}

.panel {
  padding: 24px;
  border-radius: 24px;
  background: #ffffff;
  box-shadow: 0 18px 45px rgba(15, 23, 42, 0.08);
}

.panel-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 18px;
}

.panel-header h2,
.detections h3 {
  margin: 0;
}

.chip {
  padding: 8px 12px;
  border-radius: 999px;
  background: #e2e8f0;
  font-size: 12px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #475569;
}

.chip.active {
  background: #dcfce7;
  color: #166534;
}

.video-shell,
.canvas-shell {
  position: relative;
  overflow: hidden;
  min-height: 320px;
  border-radius: 22px;
  background: #0f172a;
}

.video,
.result-canvas {
  display: block;
  width: 100%;
  height: auto;
}

.video-placeholder,
.canvas-placeholder {
  position: absolute;
  inset: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 24px;
  color: #cbd5e1;
  text-align: center;
}

.hidden-canvas,
.hidden-input {
  display: none;
}

.actions {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  margin-top: 18px;
}

button {
  border: 0;
  border-radius: 14px;
  padding: 14px 18px;
  font-size: 14px;
  font-weight: 700;
  cursor: pointer;
  transition: transform 0.2s ease, opacity 0.2s ease;
}

button:hover:not(:disabled) {
  transform: translateY(-1px);
}

button:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.primary {
  background: #4f46e5;
  color: #ffffff;
}

.secondary {
  background: #e0f2fe;
  color: #075985;
}

.ghost {
  background: #e2e8f0;
  color: #334155;
}

.status,
.error,
.insights p,
.detections p {
  margin: 16px 0 0;
  line-height: 1.5;
}

.error {
  color: #b91c1c;
}

.summary-grid {
  margin-top: 18px;
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
}

.summary-card {
  padding: 16px;
  border-radius: 18px;
  background: #f8fafc;
  border: 1px solid #e2e8f0;
}

.summary-label {
  display: block;
  margin-bottom: 8px;
  color: #475569;
}

.detections ul {
  margin: 14px 0 0;
  padding: 0;
  list-style: none;
}

.detections li {
  display: grid;
  grid-template-columns: 110px 80px 1fr;
  gap: 12px;
  padding: 12px 0;
  border-bottom: 1px solid #e2e8f0;
  font-size: 14px;
}

@media (max-width: 980px) {
  .workspace {
    grid-template-columns: 1fr;
  }

  .hero h1 {
    font-size: 32px;
  }
}

@media (max-width: 640px) {
  .inspection-page {
    padding-left: 16px;
    padding-right: 16px;
  }

  .model-banner {
    flex-direction: column;
    align-items: stretch;
  }

  .summary-grid {
    grid-template-columns: 1fr;
  }

  .detections li {
    grid-template-columns: 1fr;
  }
}
</style>

package com.example.deteksiuang

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.util.Log
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import org.tensorflow.lite.Interpreter
import java.io.ByteArrayOutputStream
import java.io.FileInputStream
import java.nio.channels.FileChannel
import java.util.*
import kotlin.collections.HashMap

class MainActivity : AppCompatActivity(), TextToSpeech.OnInitListener {

    private lateinit var previewView: PreviewView
    private lateinit var tvStatus: TextView
    private lateinit var tvDetectionInfo: TextView

    private var tflite: Interpreter? = null
    private var textToSpeech: TextToSpeech? = null

    private val detectedMoney = mutableSetOf<String>()
    private val detectionCounter = HashMap<String, Int>()
    private val detectionStartTime = HashMap<String, Long>()
    private val confirmedDetections = mutableSetOf<String>()

    private val REQUIRED_DETECTIONS = 10
    private val CONFIRMATION_TIME = 1000L

    private val nominalDict = mapOf(
        "0" to "seribu",
        "1" to "sepuluh ribu",
        "2" to "seratus ribu",
        "3" to "dua ribu",
        "4" to "dua puluh ribu",
        "5" to "lima ribu",
        "6" to "lima puluh ribu"
    )

    private val classNames = listOf(
        "0", "1", "2", "3", "4", "5", "6"
    )

    companion object {
        private const val TAG = "MoneyDetector"
        private const val REQUEST_CODE_PERMISSIONS = 10
        private val REQUIRED_PERMISSIONS = arrayOf(Manifest.permission.CAMERA)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.previewView)
        tvStatus = findViewById(R.id.tvStatus)
        tvDetectionInfo = findViewById(R.id.tvDetectionInfo)

        textToSpeech = TextToSpeech(this, this)
        loadModel()

        if (allPermissionsGranted()) {
            startCamera()
        } else {
            ActivityCompat.requestPermissions(
                this, REQUIRED_PERMISSIONS, REQUEST_CODE_PERMISSIONS
            )
        }
    }

    private fun loadModel() {
        try {
            val assetFileDescriptor = assets.openFd("best_float32.tflite")
            val inputStream = FileInputStream(assetFileDescriptor.fileDescriptor)
            val fileChannel = inputStream.channel
            val modelBuffer = fileChannel.map(
                FileChannel.MapMode.READ_ONLY,
                assetFileDescriptor.startOffset,
                assetFileDescriptor.declaredLength
            )
            tflite = Interpreter(modelBuffer)
            Log.d(TAG, "TFLite Model loaded successfully")
        } catch (e: Exception) {
            Log.e(TAG, "Error loading model: ${e.message}")
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(previewView.surfaceProvider)
            }

            val imageAnalyzer = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also {
                    it.setAnalyzer(ContextCompat.getMainExecutor(this)) { imageProxy ->
                        processImage(imageProxy)
                    }
                }

            val cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA
            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(this, cameraSelector, preview, imageAnalyzer)
            } catch (e: Exception) {
                Log.e(TAG, "Camera binding failed", e)
            }
        }, ContextCompat.getMainExecutor(this))
    }


    @androidx.annotation.OptIn(ExperimentalGetImage::class)
    private fun processImage(imageProxy: ImageProxy) {
        if (tflite != null) {
            try {
                val bitmap = imageProxyToBitmap(imageProxy)
                val modelInputSize = 640
                val resizedBitmap =
                    Bitmap.createScaledBitmap(bitmap, modelInputSize, modelInputSize, true)

                // 1. Gunakan buffer yang sudah ada atau alokasikan ulang jika perlu
                val inputBuffer =
                    java.nio.ByteBuffer.allocateDirect(1 * 3 * modelInputSize * modelInputSize * 4)
                inputBuffer.order(java.nio.ByteOrder.nativeOrder())
                inputBuffer.rewind()

                // 2. OPTIMASI: Ambil semua pixel sekaligus (Hapus loop Y dan X yang lambat)
                val intValues = IntArray(modelInputSize * modelInputSize)
                resizedBitmap.getPixels(
                    intValues,
                    0,
                    modelInputSize,
                    0,
                    0,
                    modelInputSize,
                    modelInputSize
                )

                // 3. Loop satu dimensi jauh lebih cepat daripada loop bersarang (nested loop)
                for (pixelValue in intValues) {
                    inputBuffer.putFloat(((pixelValue shr 16) and 0xFF) / 255f) // R
                    inputBuffer.putFloat(((pixelValue shr 8) and 0xFF) / 255f)  // G
                    inputBuffer.putFloat((pixelValue and 0xFF) / 255f)         // B
                }

                val output = Array(1) { Array(11) { FloatArray(8400) } }
                tflite?.run(inputBuffer, output)

                processDetections(output[0])

                // 4. WAJIB: Bersihkan memori agar tidak menumpuk (Memory Leak)
                resizedBitmap.recycle()
                bitmap.recycle()

            } catch (e: Exception) {
                Log.e(TAG, "Error processing image: ${e.message}")
            }
        }
        imageProxy.close()
    }

    private fun imageProxyToBitmap(imageProxy: ImageProxy): Bitmap {
        val yBuffer = imageProxy.planes[0].buffer
        val uBuffer = imageProxy.planes[1].buffer
        val vBuffer = imageProxy.planes[2].buffer

        val ySize = yBuffer.remaining()
        val uSize = uBuffer.remaining()
        val vSize = vBuffer.remaining()

        val nv21 = ByteArray(ySize + uSize + vSize)
        yBuffer.get(nv21, 0, ySize)
        vBuffer.get(nv21, ySize, vSize)
        uBuffer.get(nv21, ySize + vSize, uSize)

        val yuvImage = YuvImage(nv21, ImageFormat.NV21, imageProxy.width, imageProxy.height, null)
        val out = ByteArrayOutputStream()
        yuvImage.compressToJpeg(Rect(0, 0, imageProxy.width, imageProxy.height), 100, out)
        return BitmapFactory.decodeByteArray(out.toByteArray(), 0, out.size())
    }

    private fun processDetections(output: Array<FloatArray>) {
        val currentFrameMoney = mutableSetOf<String>()
        val confidenceThreshold = 0.6f

        try {
            // DISESUAIKAN: Loop hingga 8400 kotak deteksi
            for (i in 0 until 8400) {
                var maxClassScore = 0f
                var maxClassIndex = -1

                for (c in 0 until 7) {
                    val score = output[c + 4][i]
                    if (score > maxClassScore) {
                        maxClassScore = score
                        maxClassIndex = c
                    }
                }

                if (maxClassScore > confidenceThreshold) {
                    val label = classNames[maxClassIndex]
                    currentFrameMoney.add(label)

                    if (label !in detectedMoney) {
                        if (label !in detectionStartTime) {
                            detectionStartTime[label] = System.currentTimeMillis()
                        }
                        detectionCounter[label] = (detectionCounter[label] ?: 0) + 1
                        val duration = System.currentTimeMillis() - detectionStartTime[label]!!

                        if (detectionCounter[label]!! >= REQUIRED_DETECTIONS &&
                            duration >= CONFIRMATION_TIME &&
                            label !in confirmedDetections
                        ) {
                            confirmedDetections.add(label)
                            announceDetection(label)
                            detectedMoney.add(label)
                            detectionCounter[label] = 0
                            detectionStartTime.remove(label)
                        }
                    }
                }
            }

            detectionCounter.keys.retainAll { it in currentFrameMoney }
            detectionStartTime.keys.retainAll { it in currentFrameMoney }
            confirmedDetections.retainAll { it in currentFrameMoney }
            detectedMoney.retainAll { it in currentFrameMoney }

        } catch (e: Exception) {
            Log.e(TAG, "Error parsing detections: ${e.message}")
        }
    }

    private fun announceDetection(label: String) {
        val nominal = nominalDict[label] ?: label
        val text = "Uang $nominal rupiah"
        runOnUiThread {
            tvStatus.text = "Terdeteksi!"
            tvDetectionInfo.text = text
        }
        speak(text)
    }

    private fun speak(text: String) {
        textToSpeech?.speak(text, TextToSpeech.QUEUE_FLUSH, null, null)
    }

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            textToSpeech?.setLanguage(Locale("id", "ID"))
        }
    }

    private fun allPermissionsGranted() = REQUIRED_PERMISSIONS.all {
        ContextCompat.checkSelfPermission(baseContext, it) == PackageManager.PERMISSION_GRANTED
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQUEST_CODE_PERMISSIONS && allPermissionsGranted()) startCamera()
    }

    override fun onDestroy() {
        super.onDestroy()
        tflite?.close()
        textToSpeech?.shutdown()
    }
}
package com.skepvr.shapeshot

import android.annotation.SuppressLint
import android.app.DownloadManager
import android.content.ActivityNotFoundException
import android.content.Intent
import android.graphics.Color
import android.net.Uri
import android.os.Bundle
import android.os.Environment
import android.view.ViewGroup
import android.webkit.CookieManager
import android.webkit.JavascriptInterface
import android.webkit.URLUtil
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.FrameLayout
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.OnBackPressedCallback
import androidx.activity.SystemBarStyle
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.FileProvider
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import com.google.mlkit.vision.barcode.common.Barcode
import com.google.mlkit.vision.codescanner.GmsBarcodeScannerOptions
import com.google.mlkit.vision.codescanner.GmsBarcodeScanning
import java.io.File

/**
 * Shapeshot for Android: a remote control for Shapeshot running on your PC.
 * The phone shows the PC's mobile page (/m) in a WebView, and adds the native
 * bits a web page can't do well: QR pairing, camera, and saving downloads.
 */
class MainActivity : ComponentActivity() {

    private lateinit var web: WebView
    private var fileCallback: ValueCallback<Array<Uri>>? = null
    private var photoUri: Uri? = null
    private val prefs by lazy { getSharedPreferences("shapeshot", MODE_PRIVATE) }

    private val pickImage =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { res ->
            deliver(WebChromeClient.FileChooserParams.parseResult(res.resultCode, res.data))
        }

    private val takePhoto =
        registerForActivityResult(ActivityResultContracts.TakePicture()) { ok ->
            val uri = photoUri
            deliver(if (ok && uri != null) arrayOf(uri) else null)
        }

    private fun deliver(result: Array<Uri>?) {
        fileCallback?.onReceiveValue(result)
        fileCallback = null
    }

    @SuppressLint("SetJavaScriptEnabled", "JavascriptInterface")
    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(Color.TRANSPARENT),
        )
        super.onCreate(savedInstanceState)

        val bg = Color.parseColor("#0D0F13")
        val root = FrameLayout(this)
        root.setBackgroundColor(bg)
        web = WebView(this)
        web.setBackgroundColor(bg)
        root.addView(
            web,
            FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT),
        )
        setContentView(root)

        // Keep content out from under the status bar, nav bar and keyboard.
        ViewCompat.setOnApplyWindowInsetsListener(root) { v, insets ->
            val b = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.ime())
            v.setPadding(b.left, b.top, b.right, b.bottom)
            WindowInsetsCompat.CONSUMED
        }

        web.settings.javaScriptEnabled = true
        web.settings.domStorageEnabled = true
        web.settings.userAgentString = web.settings.userAgentString + " ShapeshotApp/1.0"
        CookieManager.getInstance().setAcceptCookie(true)

        web.addJavascriptInterface(Bridge(), "ShapeshotApp")
        web.webViewClient = Client()
        web.webChromeClient = Chrome()
        web.setDownloadListener { url, userAgent, disposition, mime, _ ->
            download(url, userAgent, disposition, mime)
        }

        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (web.canGoBack()) web.goBack() else finish()
            }
        })

        openSaved()
    }

    // ------------------------------------------------------------ pairing
    private fun openSaved() {
        val server = prefs.getString("server", null)
        val key = prefs.getString("key", null)
        if (server.isNullOrBlank() || key.isNullOrBlank()) {
            showSetup(null)
        } else {
            web.loadUrl("$server/pair?key=${Uri.encode(key)}")
        }
    }

    private fun showSetup(error: String?) {
        val saved = prefs.getString("server", "") ?: ""
        val hash = "error=" + Uri.encode(error ?: "") + "&saved=" + Uri.encode(saved) +
            "&t=" + System.currentTimeMillis()
        web.loadUrl("file:///android_asset/setup.html#$hash")
    }

    private fun connectTo(address: String, key: String) {
        var s = address.trim().trimEnd('/')
        val k = key.trim()
        if (s.isEmpty() || k.isEmpty()) {
            showSetup("Enter your PC's address and the pairing key.")
            return
        }
        if (!s.startsWith("http://") && !s.startsWith("https://")) s = "http://$s"
        val u = Uri.parse(s)
        val host = u.host
        if (host.isNullOrBlank()) {
            showSetup("That address doesn't look right. Example: 100.101.102.103:7861")
            return
        }
        val port = if (u.port == -1) 7861 else u.port
        val server = "${u.scheme}://$host:$port"
        prefs.edit().putString("server", server).putString("key", k).apply()
        web.loadUrl("$server/pair?key=${Uri.encode(k)}")
    }

    /** Accepts the PC's QR link: http://<ip>:7861/pair?key=XXXXX-... */
    private fun handlePairLink(raw: String): Boolean {
        return try {
            val uri = Uri.parse(raw.trim())
            val key = uri.getQueryParameter("key") ?: return false
            val host = uri.host ?: return false
            if (uri.scheme != "http" && uri.scheme != "https") return false
            val port = if (uri.port == -1) 7861 else uri.port
            connectTo("${uri.scheme}://$host:$port", key)
            true
        } catch (e: Exception) {
            false
        }
    }

    private fun scanQr() {
        val options = GmsBarcodeScannerOptions.Builder()
            .setBarcodeFormats(Barcode.FORMAT_QR_CODE)
            .build()
        GmsBarcodeScanning.getClient(this, options)
            .startScan()
            .addOnSuccessListener { code ->
                if (!handlePairLink(code.rawValue ?: "")) {
                    showSetup("That QR code isn't a Shapeshot pairing code. Click Phone in Shapeshot on your PC.")
                }
            }
            .addOnFailureListener { e ->
                showSetup("Couldn't open the QR scanner (${e.message}). Type the address and key instead.")
            }
    }

    private fun onSetupPage(): Boolean = web.url?.startsWith("file:///android_asset/") == true

    // ---------------------------------------------------------- downloads
    private fun download(url: String, userAgent: String?, disposition: String?, mime: String?) {
        try {
            val name = URLUtil.guessFileName(url, disposition, mime)
            val req = DownloadManager.Request(Uri.parse(url))
                .addRequestHeader("Cookie", CookieManager.getInstance().getCookie(url) ?: "")
                .setTitle(name)
                .setDescription("Shapeshot model")
                .setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED)
                .setDestinationInExternalPublicDir(Environment.DIRECTORY_DOWNLOADS, "Shapeshot/$name")
            if (!userAgent.isNullOrBlank()) req.addRequestHeader("User-Agent", userAgent)
            if (!mime.isNullOrBlank()) req.setMimeType(mime)
            (getSystemService(DOWNLOAD_SERVICE) as DownloadManager).enqueue(req)
            Toast.makeText(this, "Saving $name to Downloads/Shapeshot", Toast.LENGTH_SHORT).show()
        } catch (e: Exception) {
            Toast.makeText(this, "Download failed: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    private fun portOf(u: Uri): Int = when {
        u.port != -1 -> u.port
        u.scheme == "https" -> 443
        else -> 80
    }

    // ---------------------------------------------------------- web view
    inner class Client : WebViewClient() {
        override fun shouldOverrideUrlLoading(view: WebView?, request: WebResourceRequest?): Boolean {
            val url = request?.url ?: return false
            if (url.scheme == "shapeshot") {
                showSetup(null)
                return true
            }
            if (url.scheme == "file") return false
            val server = prefs.getString("server", null)?.let { Uri.parse(it) }
            if (server != null && url.host == server.host && portOf(url) == portOf(server)) return false
            // Anything else (help links etc.) opens in the normal browser.
            try {
                startActivity(Intent(Intent.ACTION_VIEW, url))
            } catch (e: ActivityNotFoundException) {
                // nothing can open it
            }
            return true
        }

        override fun onReceivedError(view: WebView?, request: WebResourceRequest?, error: WebResourceError?) {
            val req = request ?: return
            if (req.isForMainFrame && req.url.scheme != "file") {
                showSetup(
                    "Can't reach your PC (${error?.description}). Check it's on and " +
                        "Shapeshot was started with start-with-phone.bat. Away from home? Turn Tailscale on.",
                )
            }
        }
    }

    inner class Chrome : WebChromeClient() {
        override fun onShowFileChooser(
            webView: WebView?,
            filePathCallback: ValueCallback<Array<Uri>>?,
            fileChooserParams: WebChromeClient.FileChooserParams?,
        ): Boolean {
            fileCallback?.onReceiveValue(null)
            fileCallback = filePathCallback
            try {
                if (fileChooserParams?.isCaptureEnabled == true) {
                    val dir = File(cacheDir, "photos")
                    dir.mkdirs()
                    val file = File(dir, "photo_${System.currentTimeMillis()}.jpg")
                    val uri = FileProvider.getUriForFile(this@MainActivity, "$packageName.files", file)
                    photoUri = uri
                    takePhoto.launch(uri)
                } else {
                    val intent = fileChooserParams?.createIntent()
                        ?: Intent(Intent.ACTION_GET_CONTENT).setType("image/*")
                    pickImage.launch(intent)
                }
            } catch (e: Exception) {
                deliver(null)
                Toast.makeText(this@MainActivity, "Couldn't open the camera/gallery: ${e.message}", Toast.LENGTH_LONG).show()
            }
            return true
        }
    }

    /** Only the built-in setup page may call these. */
    inner class Bridge {
        @JavascriptInterface
        fun scan() {
            runOnUiThread { if (onSetupPage()) scanQr() }
        }

        @JavascriptInterface
        fun connect(address: String, key: String) {
            runOnUiThread { if (onSetupPage()) connectTo(address, key) }
        }

        @JavascriptInterface
        fun retry() {
            runOnUiThread { if (onSetupPage()) openSaved() }
        }

        @JavascriptInterface
        fun forget() {
            runOnUiThread {
                if (onSetupPage()) {
                    prefs.edit().clear().apply()
                    CookieManager.getInstance().removeAllCookies(null)
                    showSetup(null)
                }
            }
        }
    }
}

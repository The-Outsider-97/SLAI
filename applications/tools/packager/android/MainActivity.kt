package __ID__

import android.app.Activity
import android.content.Intent
import android.content.res.Configuration
import android.graphics.Color
import android.os.Bundle
import android.view.View
import android.webkit.CookieManager
import android.webkit.WebView
import android.widget.Toast
import androidx.activity.enableEdgeToEdge
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import java.net.HttpURLConnection
import java.net.URL
import kotlin.concurrent.thread

class MainActivity : TauriActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        keepClearOfSystemBars()
    }

    override fun onWebViewCreate(webView: WebView) {
        super.onWebViewCreate(webView)
        // The application's exports are ordinary downloads of its own service. A web view
        // cannot save a download by itself, so each one is fetched here, with the session cookie, and Android's own "save as" screen asks where
        // to put it. Nothing is written without the person choosing the place.
        webView.setDownloadListener { url, _, contentDisposition, mimeType, _ -> saveDownload(url, contentDisposition, mimeType) }
        EngineHost.attach(this, webView)
    }

    /** Keep the page out from under the status bar, the navigation bar, the camera cut-out and the keyboard. */
    private fun keepClearOfSystemBars() {
        val content = findViewById<View>(android.R.id.content)
        val night = (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES
        content.setBackgroundColor(Color.parseColor(if (night) "__DARK__" else "__LIGHT__"))
        ViewCompat.setOnApplyWindowInsetsListener(content) { view, insets ->
            val space = insets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout() or WindowInsetsCompat.Type.ime())
            view.setPadding(space.left, space.top, space.right, space.bottom)
            WindowInsetsCompat.CONSUMED
        }
    }

    /** Only the application's own service (this phone, 127.0.0.1) is ever downloaded from. */
    private fun saveDownload(url: String, contentDisposition: String?, mimeType: String?) {
        if (!url.startsWith("http://127.0.0.1:")) return
        val name = fileName(url, contentDisposition)
        thread {
            val bytes = runCatching {
                val connection = URL(url).openConnection() as HttpURLConnection
                connection.setRequestProperty("Cookie", CookieManager.getInstance().getCookie(url) ?: "")
                connection.connectTimeout = 10_000
                connection.readTimeout = 60_000
                try {
                    check(connection.responseCode == 200) { "status ${connection.responseCode}" }
                    connection.inputStream.use { it.readBytes() }
                } finally {
                    connection.disconnect()
                }
            }.getOrNull()
            runOnUiThread {
                if (bytes == null) {
                    Toast.makeText(this, "Could not download $name", Toast.LENGTH_LONG).show()
                } else {
                    val intent = Intent(Intent.ACTION_CREATE_DOCUMENT)
                        .addCategory(Intent.CATEGORY_OPENABLE)
                        .setType((mimeType ?: "").substringBefore(';').ifBlank { "application/octet-stream" })
                        .putExtra(Intent.EXTRA_TITLE, name)
                    launchActivityForResult(intent) { result ->
                        val target = result?.data?.data
                        if (result?.resultCode == Activity.RESULT_OK && target != null) write(target, name, bytes)
                    }
                }
            }
        }
    }

    private fun write(target: android.net.Uri, name: String, bytes: ByteArray) {
        thread {
            val saved = runCatching { contentResolver.openOutputStream(target)!!.use { it.write(bytes) } }.isSuccess
            runOnUiThread {
                Toast.makeText(this, if (saved) "Saved $name" else "Could not save $name", Toast.LENGTH_LONG).show()
            }
        }
    }

    /** The file name the service gave (``Content-Disposition``), else the last part of the address; never a path. */
    private fun fileName(url: String, contentDisposition: String?): String {
        val header = contentDisposition ?: ""
        val full = Regex("filename\\*=UTF-8''([^;\\s]+)").find(header)?.groupValues?.get(1)          // the exact name; the plain one has "_" for accents
        val plain = Regex("filename=\"([^\"]+)\"").find(header)?.groupValues?.get(1)
        val raw = full?.let { android.net.Uri.decode(it) } ?: plain ?: android.net.Uri.decode(url.substringBefore('?').substringAfterLast('/'))
        val clean = raw.substringAfterLast('/').substringAfterLast('\\').trim()
        return clean.ifBlank { "__TITLE__ export" }
    }
}

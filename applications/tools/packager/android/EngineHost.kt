package __ID__

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.webkit.WebView
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import java.io.File
import java.security.SecureRandom
import java.util.zip.ZipInputStream
import kotlin.concurrent.thread

/**
 * Runs The application's Python service inside this app (Chaquopy) and shows it in the Tauri web view.
 *
 * The service listens on 127.0.0.1 only, with a random access token that exists only in this process. The window first shows Tauri's
 * start-up page; when the service is ready its address is loaded into the same web view.
 */
object EngineHost {
    private const val TAG = "__SLUG__Engine"
    private const val PORT = __PORT__                  // keeps the web view's storage address stable between runs; any free port if taken
    private const val START_TIMEOUT_MS = 180_000L   // the first start unpacks the files

    @Volatile private var url: String? = null
    @Volatile private var failure: String? = null
    private var started = false

    fun attach(context: Context, web: WebView) {
        if (!started) {
            started = true
            val app = context.applicationContext
            thread(name = "__SLUG__-engine", isDaemon = true) { start(app) }
        }
        showWhenReady(web, System.currentTimeMillis())
    }

    private fun start(context: Context) {
        try {
            val root = unpack(context)
            val data = File(context.filesDir, "__SLUG__-data")
            val token = ByteArray(32).also { SecureRandom().nextBytes(it) }.joinToString("") { "%02x".format(it) }
            if (!Python.isStarted()) Python.start(AndroidPlatform(context))
            url = Python.getInstance().getModule("slai_boot")
                .callAttr("start", root.absolutePath, data.absolutePath, token, PORT).toString()
            Log.i(TAG, "service ready")
        } catch (e: Throwable) {
            Log.e(TAG, "service failed", e)
            failure = e.message ?: e.javaClass.simpleName
        }
    }

    /** The application reads its files from disk, so they are unpacked from the APK; again only when the app's files changed. */
    private fun unpack(context: Context): File {
        val stamp = context.assets.open("app.version").bufferedReader().use { it.readText().trim() }
        val root = File(context.filesDir, "__SLUG__-app")
        val marker = File(root, ".version")
        if (marker.isFile && marker.readText() == stamp) return root
        root.deleteRecursively()
        root.mkdirs()
        val inside = root.canonicalPath + File.separator
        ZipInputStream(context.assets.open("app.zip").buffered()).use { zip ->
            while (true) {
                val entry = zip.nextEntry ?: break
                val target = File(root, entry.name)
                check(target.canonicalPath.startsWith(inside)) { "unexpected file in the app: ${entry.name}" }
                target.parentFile?.mkdirs()
                if (!entry.isDirectory) target.outputStream().use { zip.copyTo(it) }
            }
        }
        marker.writeText(stamp)                     // written last: an interrupted unpack is done again
        return root
    }

    /** Wait for both the service and the start-up page, so the page's own first load cannot replace the application afterwards. */
    private fun showWhenReady(web: WebView, since: Long) {
        val handler = Handler(Looper.getMainLooper())
        handler.postDelayed(object : Runnable {
            override fun run() {
                val loaded = web.url != null && web.progress == 100
                val address = url
                val message = failure
                if (loaded && address != null) {
                    web.loadUrl(address)
                    forgetStartPage(web, handler, System.currentTimeMillis())
                    return
                }
                if (loaded && message != null) {
                    val text = org.json.JSONObject.quote("__TITLE__ could not start: $message")
                    web.evaluateJavascript("window.appFailed && window.appFailed($text)", null)
                    return
                }
                if (System.currentTimeMillis() - since < START_TIMEOUT_MS) handler.postDelayed(this, 150)
            }
        }, 150)
    }

    /** The Back button must leave the app, not return to the start-up page. */
    private fun forgetStartPage(web: WebView, handler: Handler, since: Long) {
        handler.postDelayed(object : Runnable {
            override fun run() {
                if (web.url?.startsWith("http://127.0.0.1:") == true && web.progress == 100) {
                    web.clearHistory()
                    return
                }
                if (System.currentTimeMillis() - since < START_TIMEOUT_MS) handler.postDelayed(this, 200)
            }
        }, 200)
    }
}
